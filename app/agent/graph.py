"""Alur utama chat (LangGraph StateGraph): Classifier -> (hardcode | Summarizer | Orchestrator -> Answer Agent) -> chat §3.

`run_chat` mengembalikan satu `turn` (struktur chat §12). Daftar sumber dibangun APP dari `evidence` + `tool_results`
saat ditampilkan (`build_sources`), sehingga presigned URL selalu segar dan tidak disimpan permanen.
"""
from __future__ import annotations

import time
from functools import lru_cache
from typing import Any, Callable, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from app.agent.tools.answer_agent import AnswerOutput, make_answer_summary, write_answer
from app.agent.tools.classifier_agent import (Classification, classify, format_history, last_carry_over,
                                              today_str, usable_turns)
from app.agent.tools.history_summarizer_agent import summarize_history
from app.agent.tools.orchestrator_agent import Inventory, run_orchestrator
from app.index import qdrant_index as qi
from app.infra import sqlite_infra as sq
from app.infra.minio_infra import presigned_get_url
from app.llm.chat_llm import RATE_LIMIT_TEXT, LLMRateLimitError, StructuredOutputError
from app.utils.logger import get_logger
from app.utils.replies import REPLIES
from app.utils.token_usage import track_question

log = get_logger("graph")

STREAM_ANSWER = False   # streaming jawaban dimatikan: panggilan streaming ke endpoint NVIDIA kadang menggantung / lambat

PLAN_ERROR_TEXT = "Maaf, terjadi kesalahan saat menyusun rencana. Silakan ulangi pertanyaan Anda."
SUMMARY_ERROR_TEXT = "Maaf, terjadi kesalahan saat merangkum percakapan. Silakan coba lagi."
RAW_FALLBACK_TEXT = "Jawaban tidak dapat disusun. Berikut hasil mentah dari sumber yang diperiksa."
_MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

EventCallback = Callable[[dict[str, Any]], None]


class ChatState(TypedDict, total=False):
    user_message: str
    turns: list[dict[str, Any]]
    inventory: Inventory
    classification: Classification
    topic: str
    plan: dict[str, Any]
    results: list[dict[str, Any]]
    loop_status: str
    error_text: str
    turn: dict[str, Any]


def _emit(config: RunnableConfig, **event: Any) -> None:
    cb: EventCallback | None = (config.get("configurable") or {}).get("on_event")
    if cb:
        try:
            cb(event)
        except Exception:
            log.warning("on_event callback gagal")


def _answer_dict(text: str, insights: list[str] | None = None, evidence: list[dict] | None = None,
                 limitations: str | None = None, **extra: Any) -> dict[str, Any]:
    return {"answer": text, "insights": insights or [], "evidence": evidence or [], "limitations": limitations, **extra}


def _turn(state: ChatState, **fields: Any) -> dict[str, Any]:
    c: Classification = state["classification"]
    base = {
        "user_message": state["user_message"], "category": c.category, "greeting_type": c.greeting_type,
        "connected": c.connected, "type": c.type, "reply_key": None, "topic": None, "carry_over": c.carry_over,
        "plan": None, "tool_results": None, "answer": None, "pending": None, "answer_summary": None,
    }
    base.update(fields)
    return base


# ---- node ----

def node_classify(state: ChatState, config: RunnableConfig) -> ChatState:
    c = classify(state["user_message"], state["turns"])
    log.info("Classifier: category=%s type=%s connected=%s topic=%r", c.category, c.type, c.connected, c.topic)
    _emit(config, event="classified", category=c.category, type=c.type)
    return {"classification": c}


def _route(state: ChatState) -> str:
    c = state["classification"]
    if c.category == "greeting":
        return "greeting"
    if c.category == "history_summary":
        return "history_summary"
    if c.type == "decline":
        return "decline"
    if c.type == "needs_clarification":
        return "clarify"
    return "orchestrate"


def node_greeting(state: ChatState) -> ChatState:
    return {"turn": _turn(state, reply_key=state["classification"].reply_key)}


def node_decline(state: ChatState) -> ChatState:
    return {"turn": _turn(state, reply_key="DECLINE")}


def node_clarify(state: ChatState) -> ChatState:
    q = state["classification"].clarification_question or ""
    return {"turn": _turn(state, answer=_answer_dict(q), answer_summary=q,
                          pending={"type": "clarification", "text": q, "action": None,
                                   "original_question": state["user_message"]})}


def node_history_summary(state: ChatState, config: RunnableConfig) -> ChatState:
    if not usable_turns(state["turns"]):
        return {"turn": _turn(state, reply_key="NO_HISTORY")}
    _emit(config, event="summarizing")
    try:
        text = summarize_history(state["user_message"], state["turns"])
    except LLMRateLimitError:
        raise
    except Exception as e:
        log.warning("History Summarizer gagal: %s", type(e).__name__, exc_info=True)
        return {"turn": _turn(state, answer=_answer_dict(SUMMARY_ERROR_TEXT))}
    return {"turn": _turn(state, answer=_answer_dict(text), answer_summary=text[:1200])}


def node_orchestrate(state: ChatState, config: RunnableConfig) -> ChatState:
    c = state["classification"]
    topic = c.topic or state["user_message"]
    history = ""
    if c.connected:
        h = format_history(state["turns"])
        carry = c.carry_over or last_carry_over(state["turns"])
        history = (f"RIWAYAT SINGKAT:\n{h}\nCARRY_OVER (filter aktif): {carry}\n\n") if h else ""
    cb = (config.get("configurable") or {}).get("on_event")
    try:
        res = run_orchestrator(topic, today_str(), state["inventory"], history, cb)
    except LLMRateLimitError:
        raise                       # run_chat menghentikan alur dan menampilkan pesan batas pemakaian
    except StructuredOutputError:
        log.warning("Orchestrator: plan gagal dibuat (structured output)", exc_info=True)
        return {"topic": topic, "error_text": PLAN_ERROR_TEXT,
                "turn": _turn(state, topic=topic, answer=_answer_dict(PLAN_ERROR_TEXT))}
    except Exception as e:
        log.warning("Orchestrator gagal: %s", type(e).__name__, exc_info=True)
        return {"topic": topic, "error_text": PLAN_ERROR_TEXT,
                "turn": _turn(state, topic=topic, answer=_answer_dict(PLAN_ERROR_TEXT))}
    log.info("Orchestrator selesai: status=%s, %d tool", res.status, len(res.results))
    return {"topic": topic, "plan": res.plan.model_dump(), "results": res.results, "loop_status": res.status}


def _after_orchestrate(state: ChatState) -> str:
    return "end" if state.get("error_text") else "answer"


def _raw_evidence(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ev: list[dict[str, Any]] = []
    for r in results:
        if r.get("type") in ("sql", "data") and r.get("status") in ("ok", "empty"):
            ev.append({"type": r["type"], "step_id": r["step_id"], "passage_id": None, "description": r["step_id"]})
        for p in r.get("passages", []) if r.get("type") == "doc" else []:
            ev.append({"type": "doc", "step_id": None, "passage_id": p["passage_id"], "description": p["doc_title"]})
    return ev


def node_answer(state: ChatState, config: RunnableConfig) -> ChatState:
    _emit(config, event="answering")
    topic, plan, results = state["topic"], state["plan"], state["results"]
    answer = write_answer(topic, plan, results, state["loop_status"], today_str(),
                          on_text=(lambda t: _emit(config, event="answer_delta", text=t)) if STREAM_ANSWER else None)
    log.info("Answer Agent: %s", "gagal -> raw fallback" if answer is None else f"{len(answer.evidence)} evidence")
    if answer is None:   # Answer Agent gagal -> tampilkan hasil tool apa adanya
        a = _answer_dict(RAW_FALLBACK_TEXT, evidence=_raw_evidence(results), raw_fallback=True)
        return {"turn": _turn(state, topic=topic, plan=plan, tool_results=results, answer=a,
                              answer_summary=RAW_FALLBACK_TEXT)}
    a = _answer_dict(answer.answer, answer.insights, [e.model_dump() for e in answer.evidence], answer.limitations,
                    calculations=[c.model_dump() for c in answer.calculations])
    return {"turn": _turn(state, topic=topic, plan=plan, tool_results=results, answer=a,
                          pending=answer.pending.model_dump() if answer.pending else None,
                          answer_summary=make_answer_summary(answer))}


@lru_cache(maxsize=1)
def _graph():
    g = StateGraph(ChatState)
    g.add_node("classify", node_classify)
    g.add_node("greeting", node_greeting)
    g.add_node("decline", node_decline)
    g.add_node("clarify", node_clarify)
    g.add_node("history_summary", node_history_summary)
    g.add_node("orchestrate", node_orchestrate)
    g.add_node("answer", node_answer)
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", _route, {k: k for k in
                            ("greeting", "history_summary", "decline", "clarify", "orchestrate")})
    g.add_conditional_edges("orchestrate", _after_orchestrate, {"answer": "answer", "end": END})
    for n in ("greeting", "decline", "clarify", "history_summary", "answer"):
        g.add_edge(n, END)
    return g.compile()


def run_chat(user_message: str, turns: list[dict[str, Any]], inventory: Inventory,
             on_event: EventCallback | None = None) -> dict[str, Any]:
    """Return `turn` (chat §12). Pemanggil menambahkannya ke `st.session_state["turns"]`."""
    started = time.perf_counter()
    log.info("Chat mulai: %r (riwayat %d turn)", user_message[:200], len(turns))
    with track_question():
        try:
            out = _graph().invoke({"user_message": user_message, "turns": turns, "inventory": inventory},
                                  config={"configurable": {"on_event": on_event}})
        except LLMRateLimitError:       # alur dihentikan; Answer Agent tidak dipanggil
            log.warning("Alur dihentikan: batas pemakaian model (429) setelah retry")
            log.info("Chat selesai dalam %.1f detik", time.perf_counter() - started)
            return {"user_message": user_message, "category": None, "greeting_type": None, "connected": False,
                    "type": None, "reply_key": None, "topic": None, "carry_over": None, "plan": None,
                    "tool_results": None, "answer": _answer_dict(RATE_LIMIT_TEXT), "pending": None,
                    "answer_summary": None}
    log.info("Chat selesai dalam %.1f detik", time.perf_counter() - started)
    return out["turn"]


def turn_text(turn: dict[str, Any]) -> str:
    """Teks balasan yang ditampilkan untuk sebuah turn."""
    if turn.get("reply_key"):
        return REPLIES[turn["reply_key"]]
    return (turn.get("answer") or {}).get("answer", "")


# =====================================================================================
# Daftar sumber (chat §10) — dibangun app dari evidence, bukan oleh LLM
# =====================================================================================

class DocSource(BaseModel):
    doc_title: str
    sections: list[str]
    pages: str | None = None
    ocr: bool = False
    file_type: str
    url: str | None = None


class SqlSource(BaseModel):
    step_id: str
    source: str
    tables: list[str]
    description: str | None = None
    executed_at: str | None = None
    sql: str
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool


class DatasetFile(BaseModel):
    name: str
    uploaded_at: str | None = None
    url: str | None = None


class DatasetInfo(BaseModel):
    name: str
    description: str | None = None
    files: list[DatasetFile]


class DataSource(BaseModel):
    step_id: str
    datasets: list[DatasetInfo]
    executed_at: str | None = None
    code: str
    result: Any


class Sources(BaseModel):
    docs: list[DocSource] = []
    sql: list[SqlSource] = []
    data: list[DataSource] = []


def format_wib(iso: str | None) -> str | None:
    """'2026-12-08T10:15:22+07:00' -> '8 Des 2026, 10:15 WIB'."""
    if not iso:
        return None
    try:
        from datetime import datetime
        d = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        return f"{d.day} {_MONTHS[d.month - 1]} {d.year}, {d:%H:%M} WIB"
    except ValueError:
        return iso


def _split_path(path: str) -> tuple[str, str]:
    bucket, _, key = path.partition("/")
    return bucket, key


def build_sources(turn: dict[str, Any]) -> Sources:
    """Hanya sumber yang tercantum di `evidence` yang ditampilkan. Presigned URL dibuat ulang setiap dipanggil."""
    answer = turn.get("answer") or {}
    results = {r["step_id"]: r for r in (turn.get("tool_results") or [])}
    evidence = answer.get("evidence") or []
    out = Sources()

    # dokumen: passage dari dokumen yang sama digabung jadi satu baris
    passages = {p["passage_id"]: p for r in results.values() if r.get("type") == "doc" for p in r.get("passages", [])}
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for e in evidence:
        if e["type"] == "doc" and e.get("passage_id") in passages:
            p = passages[e["passage_id"]]
            by_doc.setdefault(p["doc_id"], []).append(p)
    for doc_id, ps in by_doc.items():
        card = qi.get_hit(qi.document_id(doc_id))
        sections = list(dict.fromkeys(" > ".join(p["section_path"][1:] or p["section_path"]) for p in ps))
        pages = [x for p in ps for x in (p.get("pages") or [])]
        page_label = None
        if pages:
            lo, hi = min(pages), max(pages)
            page_label = f"hal. {lo}" if lo == hi else f"hal. {lo}–{hi}"
        url = None
        if card is not None:
            bucket, key = _split_path(card.payload["minio_path"])
            url = presigned_get_url(bucket, key)
            if url and ps[0]["file_type"] == "pdf" and pages:
                url += f"#page={min(pages)}"
        out.docs.append(DocSource(doc_title=ps[0]["doc_title"], sections=sections, pages=page_label,
                                  ocr=any(p.get("ocr") for p in ps), file_type=ps[0]["file_type"], url=url))

    seen: set[str] = set()
    for e in evidence:
        sid = e.get("step_id")
        if e["type"] not in ("sql", "data") or sid in seen or sid not in results:
            continue
        seen.add(sid)
        r = results[sid]
        if e["type"] == "sql" and r.get("type") == "sql":
            src = sq.get_source_by_name(r.get("source", ""))
            cards = {h.payload["table_name"]: h.payload for h in qi.scroll_kind("sql_table", source_id=src.id)} if src else {}
            desc = " · ".join(cards[t]["description"] for t in r.get("tables", []) if t in cards) or None
            out.sql.append(SqlSource(step_id=sid, source=r.get("source", ""), tables=r.get("tables", []),
                                     description=desc, executed_at=format_wib(r.get("executed_at")),
                                     sql=r.get("sql", ""), columns=r.get("columns", []), rows=r.get("rows", []),
                                     row_count=r.get("row_count", 0), truncated=bool(r.get("truncated"))))
        elif e["type"] == "data" and r.get("type") == "data":
            cards = {h.payload["dataset_name"]: h.payload for h in qi.scroll_kind("file_dataset")}
            infos = []
            for name in r.get("datasets", []):
                c = cards.get(name)
                files = []
                if c:
                    for f in c["files"]:
                        bucket, key = _split_path(f["raw"])
                        files.append(DatasetFile(name=key.rsplit("/", 1)[-1], url=presigned_get_url(bucket, key),
                                                 uploaded_at=format_wib(f.get("uploaded_at"))))
                infos.append(DatasetInfo(name=name, description=c["description"] if c else None, files=files))
            out.data.append(DataSource(step_id=sid, datasets=infos, executed_at=format_wib(r.get("executed_at")),
                                       code=r.get("code", ""), result=r.get("result")))
    return out
