"""Orchestrator: PLAN (structured output) + loop tool-calling (create_agent). TIDAK menulis jawaban -> chat §5-§8.

"""
from __future__ import annotations

import json
import time
from typing import Any, Callable, Literal

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel

from app.agent.tools.data_agent import run_data_agent
from app.agent.tools.search_docs_tool import search_docs
from app.agent.tools.sql_agent import run_sql_agent
from app.index import qdrant_index as qi
from app.llm.chat_llm import LLMRateLimitError, describe_error, get_tool_llm, invoke_structured, rate_limit_guard
from app.prompts.orchestrator_prompt import LOOP_PROMPT, MISSING_SOURCES_NUDGE, PLAN_PROMPT
from app.utils.chunker import ntok
from app.utils.logger import get_logger
from app.utils.token_usage import track_agent

log = get_logger("orchestrator")

MAX_ORCH_STEPS = 8
INVENTORY_MAX_TOKENS = 6000
INVENTORY_KIND_QUOTA = 5
LOOP_MAX_ROWS = 10          # baris hasil tool yang dikirim kembali ke LLM loop (Answer Agent tetap menerima lengkap)
LOOP_PASSAGE_CHARS = 600    # panjang teks passage dokumen yang dikirim kembali ke LLM loop
_INVENTORY_KINDS = ("sql_table", "file_dataset", "document", "glossary")
_RECURSION_LIMIT = MAX_ORCH_STEPS * 2 + 12

EventCallback = Callable[[dict[str, Any]], None]


# ---- inventaris sumber (§5.1-§5.2) ----

class Inventory(BaseModel):
    sql_tables: list[dict[str, Any]] = []
    file_datasets: list[dict[str, Any]] = []
    documents: list[dict[str, Any]] = []
    glossary: list[dict[str, Any]] = []


def _assemble(by_kind: dict[str, list[dict[str, Any]]]) -> Inventory:
    return Inventory(sql_tables=by_kind.get("sql_table", []), file_datasets=by_kind.get("file_dataset", []),
                     documents=by_kind.get("document", []), glossary=by_kind.get("glossary", []))


def load_inventory() -> Inventory:
    """Semua kartu sumber + glossary (di-cache oleh UI dengan TTL 60 detik)."""
    return _assemble({k: [h.payload for h in qi.scroll_kind(k)] for k in _INVENTORY_KINDS})


def format_inventory(inv: Inventory) -> str:
    data: list[str] = []
    for p in sorted(inv.sql_tables, key=lambda x: (x["source_name"], x["table_name"])):
        cols = ", ".join(c["name"] for c in p["columns"] if not c.get("sensitive"))
        data.append(f"[tabel SQL] {p['source_name']}.{p['table_name']}\n  Deskripsi: {p['description']}\n  Kolom: {cols}")
    for p in sorted(inv.file_datasets, key=lambda x: x["dataset_name"]):
        cols = ", ".join(c["name"] for c in p["columns"] if not c.get("sensitive"))
        data.append(f"[dataset CSV/Excel] {p['dataset_name']}\n  Deskripsi: {p['description']}\n  Kolom: {cols}")
    docs = [f"[document] {p['doc_title']} ({p['doc_category']}, {p['division']})\n  Deskripsi: {p['description']}"
            for p in sorted(inv.documents, key=lambda x: x["doc_title"].lower())]
    gloss = [f"- {g['term']}: {g['definition']}" for g in sorted(inv.glossary, key=lambda x: x["term"].lower())]
    none = "(tidak ada)"
    return ("DATA TERSEDIA\n" + ("\n".join(data) or none) + "\n\nDOKUMEN TERSEDIA\n" + ("\n".join(docs) or none)
            + "\n\nGLOSSARY\n" + ("\n".join(gloss) or none))


def select_inventory(inv: Inventory, topic: str) -> Inventory:
    """Jika inventaris > INVENTORY_MAX_TOKENS: vector search dengan topic, kuota per jenis (skor antar jenis tidak dibandingkan)."""
    if ntok(format_inventory(inv)) <= INVENTORY_MAX_TOKENS:
        return inv
    groups = qi.search_grouped(topic, "kind", group_size=INVENTORY_KIND_QUOTA, limit=len(_INVENTORY_KINDS),
                               flt=qi.build_filter(must_any={"kind": list(_INVENTORY_KINDS)}))
    log.info("Inventaris besar; dipilih lewat vector search (kuota %d per jenis)", INVENTORY_KIND_QUOTA)
    return _assemble({k: [h.payload for h in hits] for k, hits in groups.items()})


def source_catalog(inv: Inventory) -> dict[str, str]:
    """Nama sumber persis seperti di inventaris -> kind katalog (sql_table | file_dataset)."""
    cat = {f"{p['source_name']}.{p['table_name']}": "sql_table" for p in inv.sql_tables}
    cat.update({p["dataset_name"]: "file_dataset" for p in inv.file_datasets})
    return cat


def glossary_text(inv: Inventory) -> str:
    return "\n".join(f"- {g['term']}: {g['definition']}" for g in inv.glossary)


# ---- PLAN ----

class Plan(BaseModel):
    needs_data: bool
    needs_docs: bool
    data_sources: list[str] = []
    doc_candidates: list[str] = []
    order: Literal["sequential", "parallel"] = "sequential"
    steps: list[str]
    reason: str = ""        # model sering melewatkannya; tidak boleh menggagalkan plan


class OrchestratorResult(BaseModel):
    plan: Plan
    results: list[dict[str, Any]]
    status: Literal["done", "step_limit"]


# ---- loop ----

def compact_for_loop(res: dict[str, Any]) -> dict[str, Any]:
    """Versi ringkas hasil tool untuk dikembalikan ke LLM loop (konteks loop dikirim ulang di tiap putaran).

    Hasil lengkap tetap di ctx.results untuk Answer Agent; yang dipotong: kode, baris > LOOP_MAX_ROWS, teks passage.
    """
    def cap(t: Any) -> Any:
        if isinstance(t, dict) and isinstance(t.get("rows"), list) and len(t["rows"]) > LOOP_MAX_ROWS:
            return {**t, "rows": t["rows"][:LOOP_MAX_ROWS],
                    "summary": f"Menampilkan {LOOP_MAX_ROWS} dari {t.get('row_count', len(t['rows']))} baris."}
        return t

    out = cap({k: v for k, v in res.items() if k not in ("code", "executed_at")})
    if isinstance(out.get("result"), dict):
        out["result"] = cap(out["result"])
    if out.get("passages"):
        out["passages"] = [{**p, "text": p["text"][:LOOP_PASSAGE_CHARS] + ("…" if len(p["text"]) > LOOP_PASSAGE_CHARS else "")}
                           for p in out["passages"]]
    return out


class _Ctx:
    def __init__(self, glossary: str, on_event: EventCallback | None, catalog: dict[str, str] | None = None) -> None:
        self.glossary = glossary
        self.catalog = catalog or {}
        self.on_event = on_event
        self.step_count = 0
        self.limit_hit = False
        self.rate_limited = False
        self.results: list[dict[str, Any]] = []

    def emit(self, **event: Any) -> None:
        if self.on_event:
            try:
                self.on_event(event)
            except Exception:       # callback UI tidak boleh menggagalkan agent
                log.warning("on_event callback gagal")

    def call(self, name: str, label: str, fn: Callable[[str], dict[str, Any]]) -> str:
        if self.step_count >= MAX_ORCH_STEPS:
            self.limit_hit = True
            return (f"BATAS LANGKAH TERCAPAI ({MAX_ORCH_STEPS} panggilan tool). Jangan panggil tool lagi; "
                    "balas 'selesai'.")
        self.step_count += 1
        step_id = f"step_{self.step_count}"
        self.emit(event="tool_start", step_id=step_id, tool=name, label=label)
        log.info("Tool mulai: %s %s | %r", step_id, name, label[:200])
        started = time.perf_counter()
        try:
            res = fn(step_id)
        except LLMRateLimitError:
            self.rate_limited = True        # alur dihentikan oleh run_orchestrator (tanpa Answer Agent)
            raise
        except Exception as e:
            log.warning("Tool %s gagal: %s", name, type(e).__name__, exc_info=True)
            res = {"step_id": step_id, "type": {"query_data": "data", "search_docs": "doc"}[name],
                   "status": "error", "error": f"{name} gagal ({type(e).__name__})"}
        self.results.append(res)
        log.info("Tool selesai: %s %s status=%s (%.1f detik)", step_id, name,
                 res.get("status") or ("found" if res.get("found") else "tidak ditemukan"), time.perf_counter() - started)
        self.emit(event="tool_end", step_id=step_id, tool=name, label=label, result=res)
        return json.dumps(compact_for_loop(res), ensure_ascii=False, default=str)


def route_query(sources: list[str], catalog: dict[str, str]) -> tuple[str | None, list[str], str | None]:
    """Arahkan berdasarkan kind di katalog. Return (kind, nama_sumber, error)."""
    names = [x.strip() for x in sources if x and x.strip()]
    if not names:
        return None, [], "sources kosong. Isi dengan nama persis dari item [tabel SQL] atau [dataset CSV/Excel]."
    kinds: dict[str, str] = {}
    resolved: list[str] = []
    unknown: list[str] = []
    for n in names:
        key = n if n in catalog else n.removeprefix("uploads.")     # toleransi awalan "uploads."
        if key in catalog:
            kinds[key] = catalog[key]
            resolved.append(key)
        else:
            unknown.append(n)
    if unknown:
        return None, [], ("Sumber tidak ada di katalog: " + ", ".join(unknown)
                          + ". Pakai nama persis dari item [tabel SQL] atau [dataset CSV/Excel].")
    if len(set(kinds.values())) > 1:
        sql = [k for k, v in kinds.items() if v == "sql_table"]
        files = [k for k, v in kinds.items() if v == "file_dataset"]
        return None, [], ("sources mencampur tabel SQL dan dataset CSV/Excel. Pisahkan menjadi dua panggilan query_data: "
                          f"satu untuk tabel SQL ({', '.join(sql)}) dan satu untuk dataset ({', '.join(files)}).")
    return next(iter(kinds.values())), resolved, None


def _build_tools(ctx: _Ctx) -> list[Any]:
    @tool
    def query_data(task: str, sources: list[str]) -> str:
        """Ambil / hitung data dari tabel SQL atau dataset CSV/Excel. task: instruksi spesifik dalam bahasa alami.
        sources: nama persis dari item [tabel SQL] (source.table) atau [dataset CSV/Excel]; satu panggilan hanya
        boleh satu jenis sumber."""
        kind, names, error = route_query(sources, ctx.catalog)
        if error:      # kesalahan pemanggilan: dikembalikan ke LLM tanpa memakai langkah
            log.info("query_data ditolak: %s", error)
            return json.dumps({"status": "error", "error": error}, ensure_ascii=False)
        if kind == "sql_table":
            return ctx.call("query_data", task, lambda sid: run_sql_agent(task, names, sid, ctx.glossary))
        return ctx.call("query_data", task, lambda sid: run_data_agent(task, names, sid, ctx.glossary))

    @tool("search_docs")
    def search_docs_tool(query: str, doc_ids: list[str] | None = None, division: str | None = None,
                         doc_category: str | None = None) -> str:
        """Cari di dokumen. query: kalimat pencarian yang dibentuk dari temuan. doc_ids (opsional): judul dokumen persis dari DOKUMEN TERSEDIA."""
        return ctx.call("search_docs", query, lambda sid: search_docs(query, sid, doc_ids, division, doc_category))

    return [query_data, search_docs_tool]


def missing_sources(plan: Plan, results: list[dict[str, Any]]) -> list[str]:
    """Sumber data di PLAN yang belum pernah dipanggil dengan status ok."""
    done: set[str] = set()
    for r in results:
        if r.get("status") != "ok":
            continue
        if r.get("type") == "sql":
            done |= {f"{r.get('source')}.{t}" for t in r.get("tables", [])}
        elif r.get("type") == "data":
            done |= set(r.get("datasets", []))
    wanted = dict.fromkeys(s.strip().removeprefix("uploads.") for s in plan.data_sources)
    return [s for s in wanted if s not in done]


def make_plan(topic: str, today: str, inventory_text: str, history_block: str) -> Plan:
    return invoke_structured(PLAN_PROMPT, {"today": today, "inventory": inventory_text,
                                           "history": history_block, "topic": topic}, Plan, effort="medium")


def run_orchestrator(topic: str, today: str, inventory: Inventory, history_block: str = "",
                     on_event: EventCallback | None = None) -> OrchestratorResult:
    """history_block: kosong jika connected = false. Plan gagal -> StructuredOutputError (pemanggil menampilkan pesan)."""
    inv = select_inventory(inventory, topic)
    inv_text = format_inventory(inv)
    plan = make_plan(topic, today, inv_text, history_block)
    log.info("Plan: %s", plan.model_dump_json())
    if on_event:
        on_event({"event": "plan", "plan": plan.model_dump()})

    ctx = _Ctx(glossary_text(inv), on_event, source_catalog(inv))
    agent = create_agent(get_tool_llm("medium"), _build_tools(ctx))
    messages = LOOP_PROMPT.format_messages(today=today, inventory=inv_text, history=history_block, topic=topic,
                                           plan=plan.model_dump_json(indent=2))
    status: Literal["done", "step_limit"] = "done"
    try:
        with track_agent("orchestrator_loop"), rate_limit_guard():
            out = agent.invoke({"messages": messages}, config={"recursion_limit": _RECURSION_LIMIT})
            missing = missing_sources(plan, ctx.results)
            if missing and ctx.step_count < MAX_ORCH_STEPS:     # satu dorongan per pertanyaan
                log.info("Orchestrator 'selesai' tetapi sumber rencana belum dipanggil: %s; mengirim dorongan", missing)
                nudge = HumanMessage(MISSING_SOURCES_NUDGE.format(sources=", ".join(missing)))
                agent.invoke({"messages": [*out["messages"], nudge]}, config={"recursion_limit": _RECURSION_LIMIT})
    except GraphRecursionError:
        status = "step_limit"
        log.warning("Orchestrator mencapai batas rekursi")
    except LLMRateLimitError:
        raise
    except Exception as e:
        if not ctx.results:
            raise
        status = "step_limit"       # jawab dengan hasil yang sudah terkumpul
        log.warning("Loop orchestrator berhenti karena error (%s); memakai hasil yang ada", describe_error(e))
    if ctx.rate_limited:
        raise LLMRateLimitError("Batas pemakaian model tercapai")
    if ctx.limit_hit:
        status = "step_limit"
    return OrchestratorResult(plan=plan, results=ctx.results, status=status)
