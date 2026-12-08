"""Answer Agent: menyusun jawaban akhir dari hasil yang dikumpulkan orchestrator (1 panggilan LLM, tanpa tool) -> chat §9."""
from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel

from app.llm.chat_llm import StructuredOutputError, invoke_structured
from app.prompts.answer_prompt import ANSWER_PROMPT
from app.utils.chunker import ntok
from app.utils.logger import get_logger

log = get_logger("answer_agent")

ANSWER_SUMMARY_MAX_TOKENS = 300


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


class AnswerOutput(BaseModel):
    answer: str
    insights: list[str] = []
    evidence: list[EvidenceItem] = []
    limitations: str | None = None
    pending: PendingItem | None = None


def _valid_ids(results: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    steps = {r["step_id"] for r in results if r.get("type") in ("sql", "data") and r.get("status") in ("ok", "empty")}
    passages = {p["passage_id"] for r in results if r.get("type") == "doc" for p in r.get("passages", [])}
    return steps, passages


def write_answer(topic: str, plan: dict[str, Any], results: list[dict[str, Any]], status: str,
                 today: str) -> AnswerOutput | None:
    """Gagal setelah retry -> None (pemanggil menampilkan hasil tool apa adanya)."""
    variables = {
        "today": today, "topic": topic, "status": status,
        "plan": json.dumps(plan, ensure_ascii=False, indent=2),
        "results": json.dumps(results, ensure_ascii=False, default=str) if results else "(tidak ada hasil tool)",
    }
    try:
        out = invoke_structured(ANSWER_PROMPT, variables, AnswerOutput)
    except StructuredOutputError:
        log.warning("Answer Agent gagal")
        return None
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
