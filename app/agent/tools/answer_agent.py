"""Answer Agent: menyusun jawaban akhir dari hasil yang dikumpulkan orchestrator (1 panggilan LLM, tanpa tool) -> chat §9."""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Literal

from pydantic import BaseModel

from app.index import qdrant_index as qi
from app.infra import sqlite_infra as sq
from app.llm.chat_llm import StructuredOutputError, invoke_structured
from app.prompts.answer_prompt import ANSWER_PROMPT
from app.utils.chunker import ntok
from app.utils.logger import get_logger
from app.utils.number_check import (NEUTRAL_CONSTANTS, eval_expression, extract_numbers, matches,
                                     result_numbers)

log = get_logger("answer_agent")

ANSWER_SUMMARY_MAX_TOKENS = 300
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


class EvidenceItem(BaseModel):
    type: Literal["sql", "data", "doc"]
    step_id: str | None = None        # sql / data
    passage_id: str | None = None     # doc
    description: str


class PendingItem(BaseModel):
    type: Literal["offer", "clarification"]
    text: str
    action: str | None = None               # offer: pertanyaan lengkap yang dijalankan jika disetujui
    original_question: str | None = None    # clarification


class Calculation(BaseModel):
    label: str
    expression: str                       # hanya angka dari hasil tool dan operator + - * / ( )
    result: float | str | None = None     # diganti dengan hasil hitungan app


class AnswerOutput(BaseModel):
    answer: str
    insights: list[str] = []
    calculations: list[Calculation] = []
    evidence: list[EvidenceItem] = []
    limitations: str | None = None
    pending: PendingItem | None = None


def _valid_ids(results: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    steps = {r["step_id"] for r in results if r.get("type") in ("sql", "data") and r.get("status") in ("ok", "empty")}
    passages = {p["passage_id"] for r in results if r.get("type") == "doc" for p in r.get("passages", [])}
    return steps, passages


def _date_ranges(card: dict[str, Any]) -> list[str]:
    return [f"{c['name']} {c['range'][0]} s/d {c['range'][1]}" for c in card.get("columns", [])
            if c.get("range") and _DATE_RE.match(str(c["range"][0]))]


def format_coverage(results: list[dict[str, Any]]) -> str:
    """Rentang tanggal tiap sumber yang dipakai (dari kartu sumber), agar Answer Agent tahu tanggal data terakhir."""
    lines: list[str] = []
    try:
        for r in results:
            if r.get("type") == "sql" and r.get("status") in ("ok", "empty"):
                src = sq.get_source_by_name(r.get("source", ""))
                cards = {h.payload["table_name"]: h.payload for h in qi.scroll_kind("sql_table", source_id=src.id)} if src else {}
                for t in r.get("tables", []):
                    if t in cards:
                        lines.append(f"- {r['source']}.{t}: " + ("; ".join(_date_ranges(cards[t])) or "tanpa kolom tanggal"))
            elif r.get("type") == "data" and r.get("status") in ("ok", "empty"):
                cards = {h.payload["dataset_name"]: h.payload for h in qi.scroll_kind("file_dataset")}
                for name in r.get("datasets", []):
                    if name in cards:
                        lines.append(f"- {name}: " + ("; ".join(_date_ranges(cards[name])) or "tanpa kolom tanggal"))
    except Exception:       # cakupan hanya konteks tambahan; jangan menggagalkan jawaban
        log.warning("Cakupan data gagal dibuat", exc_info=True)
    return "\n".join(dict.fromkeys(lines)) or "(tidak tersedia)"


def clean_text(text: str | None) -> str | None:
    """Rapikan keluaran model: pemisah ribuan spasi sempit/NBSP -> titik, spasi sempit lain -> spasi, hubung non-ASCII -> '-'."""
    if not text:
        return text
    text = re.sub(r"(?<=\d)[  ](?=\d{3}(?!\d))", ".", text)
    text = re.sub(r"(?<=\d)[  ]%", "%", text)
    return text.replace("‑", "-").replace("‐", "-").replace(" ", " ").replace(" ", " ")


UNVERIFIED_WARNING ="Beberapa angka tidak dapat diverifikasi dari data."


def verify_numbers(out: AnswerOutput, topic: str, results: list[dict[str, Any]]) -> list[str]:
    """Hitung ulang `calculations` oleh app, lalu telusuri setiap angka di answer/insights.

    Mengganti `calculations` dengan yang terverifikasi (result = hasil hitungan app). Return daftar masalah (kosong = lolos).
    """
    problems: list[str] = []
    base = result_numbers(results)
    base += [v for _, v, _u in extract_numbers(topic)]          # angka dari pertanyaan (mis. "3 bulan terakhir")
    verified: list[Calculation] = []
    for c in out.calculations:
        try:
            value, literals = eval_expression(c.expression)
        except ValueError as e:
            problems.append(f"perhitungan '{c.label}' ({c.expression}) tidak valid: {e}")
            continue
        unknown = [x for x in literals if x not in NEUTRAL_CONSTANTS and not matches(x, 0.0, base)]
        if unknown:
            problems.append(f"perhitungan '{c.label}' memakai angka yang tidak ada di hasil tool: "
                            + ", ".join(f"{x:g}" for x in unknown))
            continue
        verified.append(Calculation(label=c.label, expression=c.expression, result=value))
    out.calculations = verified

    sources = base + [c.result for c in verified if isinstance(c.result, float)]
    for text in [out.answer, *out.insights]:
        for raw, val, unit in extract_numbers(text):
            if not matches(val, unit, sources):
                problems.append(f"angka '{raw}' tidak dapat ditelusuri ke hasil tool atau calculations")
    return list(dict.fromkeys(problems))


class AnswerStream:
    """Ambil isi field string `answer` (key pertama) dari JSON yang masih mengalir; panggil on_text(teks sejauh ini)."""
    _START = re.compile(r'"answer"\s*:\s*"')

    def __init__(self, on_text: Callable[[str], None]):
        self.on_text, self.buf, self.last = on_text, "", ""

    def __call__(self, delta: str | None) -> None:
        if delta is None:       # percobaan baru
            self.buf, self.last = "", ""
            return
        self.buf += delta
        m = self._START.search(self.buf)
        if not m:
            return
        body, out, i = self.buf[m.end():], [], 0
        while i < len(body) and body[i] != '"':
            if body[i] != "\\":
                out.append(body[i])
                i += 1
            elif i + 1 >= len(body) or (body[i + 1] == "u" and i + 6 > len(body)):
                break           # escape belum lengkap
            elif body[i + 1] == "u":
                out.append(chr(int(body[i + 2:i + 6], 16)))
                i += 6
            else:
                out.append({"n": "\n", "t": "\t"}.get(body[i + 1], body[i + 1]))
                i += 2
        text = "".join(out)
        if text != self.last:
            self.last = text
            self.on_text(text)


def write_answer(topic: str, plan: dict[str, Any], results: list[dict[str, Any]], status: str,
                 today: str, on_text: Callable[[str], None] | None = None) -> AnswerOutput | None:
    """Gagal setelah retry -> None (pemanggil menampilkan hasil tool apa adanya).

    on_text (opsional): menerima teks `answer` yang sedang ditulis (streaming); jawaban akhir tetap setelah verifikasi.

    Angka diverifikasi app; jika ada yang tidak bisa ditelusuri, Answer Agent diulang SEKALI dengan daftar masalahnya,
    dan jika masih gagal jawaban tetap ditampilkan dengan peringatan di `limitations`.
    """
    variables = {
        "today": today, "topic": topic, "status": status, "coverage": format_coverage(results), "corrections": "",
        "plan": json.dumps(plan, ensure_ascii=False, indent=2),
        "results": json.dumps(results, ensure_ascii=False, default=str) if results else "(tidak ada hasil tool)",
    }
    stream = AnswerStream(on_text) if on_text else None
    try:
        out = invoke_structured(ANSWER_PROMPT, variables, AnswerOutput, effort="low", on_delta=stream)
        problems = verify_numbers(out, topic, results)
        if problems:
            log.warning("Angka jawaban tidak terverifikasi (%d): %s; mengulang Answer Agent", len(problems), problems)
            variables["corrections"] = (
                "KOREKSI: jawaban sebelumnya memuat masalah angka berikut. Susun ulang jawaban; setiap angka turunan wajib "
                "ditulis di calculations dengan angka dari HASIL TOOL saja.\n- " + "\n- ".join(problems))
            retry = invoke_structured(ANSWER_PROMPT, variables, AnswerOutput, effort="low", on_delta=stream)
            problems = verify_numbers(retry, topic, results)
            out = retry
    except StructuredOutputError:
        log.warning("Answer Agent gagal")
        return None
    if problems:
        log.warning("Angka jawaban tetap tidak terverifikasi: %s", problems)
        out.limitations = UNVERIFIED_WARNING + (f" {out.limitations}" if out.limitations else "")
    out.answer, out.limitations = clean_text(out.answer), clean_text(out.limitations)
    out.insights = [clean_text(i) for i in out.insights]
    if out.pending and out.pending.text and not out.answer.rstrip().endswith("?"):
        out.answer = f"{out.answer.rstrip()}\n\n{clean_text(out.pending.text)}"      # pertanyaan lanjutan selalu di akhir jawaban
    steps, passages = _valid_ids(results)     # evidence hanya boleh merujuk ID yang ada
    out.evidence = [e for e in out.evidence
                    if (e.type in ("sql", "data") and e.step_id in steps) or (e.type == "doc" and e.passage_id in passages)]
    return out


def make_answer_summary(answer: AnswerOutput, max_tokens: int = ANSWER_SUMMARY_MAX_TOKENS) -> str:
    """Dari answer + insights, dipotong sampai max_tokens (tanpa LLM tambahan)."""
    text = " ".join([answer.answer.strip(), *[i.strip() for i in answer.insights]])
    if ntok(text) <= max_tokens:
        return text
    words, out = text.split(), []
    for w in words:
        out.append(w)
        if ntok(" ".join(out)) > max_tokens - 1:
            out.pop()
            break
    return " ".join(out) + "…"
