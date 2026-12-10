"""Classifier: kategori + validasi history + create topic (1 panggilan LLM, structured output) -> chat §4."""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel

from app.config.properties_setup import get_settings
from app.llm.chat_llm import StructuredOutputError, invoke_structured
from app.prompts.classifier_prompt import CLASSIFIER_PROMPT
from app.utils.logger import get_logger
from app.utils.replies import reply_key_for_greeting

log = get_logger("classifier")

HISTORY_TURNS = 3
ANSWER_SUMMARY_MAX_TOKENS = 300
NEEDS_CLARIFICATION_DEFAULT = "Maaf, maksudnya setuju untuk apa? Silakan tuliskan pertanyaannya."
_DAYS = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

Category = Literal["greeting", "history_summary", "intent"]
GreetingType = Literal["salam_pagi", "salam_siang", "salam_sore", "salam_malam", "salam_umum", "terima_kasih", "perpisahan"]
IntentType = Literal["new", "follow_up", "confirm", "clarify_answer", "decline", "needs_clarification"]


class CarryItem(BaseModel):
    key: str
    value: str | None = None


class ClassifierOutput(BaseModel):
    """Output mentah LLM. `carry_over` berupa daftar key-value (skema JSON bebas-kunci tidak andal di structured output)."""
    category: Category
    greeting_type: GreetingType | None = None
    connected: bool | None = None
    type: IntentType | None = None
    topic: str | None = None
    carry_over: list[CarryItem] = []
    clarification_question: str | None = None


class Classification(BaseModel):
    """Hasil akhir setelah normalisasi; field persis seperti §4.4 (+ `reply_key`, `fallback`)."""
    category: Category
    greeting_type: str | None = None
    connected: bool | None = None
    type: str | None = None
    topic: str | None = None
    carry_over: dict[str, str | None] = {}
    clarification_question: str | None = None
    reply_key: str | None = None          # kunci balasan hardcode (greeting / decline)
    fallback: bool = False                # True jika Classifier gagal -> intent/new


# ---- util waktu & history ----

def now_jakarta() -> datetime:
    return datetime.now(get_settings().timezone)


def today_str() -> str:
    d = now_jakarta()
    return f"{d:%Y-%m-%d} ({_DAYS[d.weekday()]})"


def usable_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Turn yang ikut sebagai history: intent bertopik; bukan sapaan, penolakan, atau pertanyaan klarifikasi."""
    return [t for t in turns if t.get("category") == "intent" and t.get("topic")
            and t.get("type") not in ("decline", "needs_clarification")]


def format_history(turns: list[dict[str, Any]], n: int = HISTORY_TURNS) -> str:
    recent = usable_turns(turns)[-n:]
    if not recent:
        return ""
    lines = []
    for i, t in enumerate(recent, start=1):
        lines.append(f"{i}. Pengguna: {t['user_message']}\n   Topic: {t['topic']}\n   Ringkasan jawaban: {t.get('answer_summary') or '-'}")
    return "\n".join(lines)


def last_carry_over(turns: list[dict[str, Any]]) -> dict[str, str | None]:
    return dict(turns[-1].get("carry_over") or {}) if turns else {}


def last_pending(turns: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pending hanya berlaku untuk satu pesan berikutnya -> hanya dari turn terakhir."""
    return turns[-1].get("pending") if turns else None


# ---- klasifikasi ----

def _fallback(user_message: str) -> Classification:
    return Classification(category="intent", connected=False, type="new", topic=user_message, fallback=True)


def classify(user_message: str, turns: list[dict[str, Any]]) -> Classification:
    pending = last_pending(turns)
    prev_carry = last_carry_over(turns)
    variables = {
        "today": today_str(),
        "history": format_history(turns) or "(kosong)",
        "carry_over": json.dumps(prev_carry, ensure_ascii=False) if prev_carry else "(kosong)",
        "pending": json.dumps(pending, ensure_ascii=False) if pending else "(tidak ada)",
        "user_message": user_message,
    }
    try:
        out = invoke_structured(CLASSIFIER_PROMPT, variables, ClassifierOutput, effort="low")
    except StructuredOutputError:
        log.warning("Classifier gagal; fallback ke intent/new")
        return _fallback(user_message)
    return _normalize(out, user_message, turns, pending, prev_carry)


def _normalize(out: ClassifierOutput, user_message: str, turns: list[dict[str, Any]],
               pending: dict[str, Any] | None, prev_carry: dict[str, str | None]) -> Classification:
    model_carry = {c.key: c.value for c in out.carry_over if c.key}

    if out.category == "greeting":
        return Classification(category="greeting", greeting_type=out.greeting_type or "salam_umum",
                              reply_key=reply_key_for_greeting(out.greeting_type), carry_over=prev_carry)
    if out.category == "history_summary":
        return Classification(category="history_summary", carry_over=prev_carry)

    typ = out.type or "new"
    has_history = bool(usable_turns(turns))
    if typ == "follow_up" and not has_history:
        typ = "new"
    needs_pending = {"confirm": "offer", "clarify_answer": "clarification"}
    if typ in needs_pending and not (pending and pending.get("type") == needs_pending[typ]):
        typ = "needs_clarification"
        out = out.model_copy(update={"clarification_question": out.clarification_question or NEEDS_CLARIFICATION_DEFAULT})

    if typ == "decline":
        return Classification(category="intent", type="decline", connected=True, reply_key="DECLINE",
                              carry_over=prev_carry)
    if typ == "needs_clarification":
        return Classification(category="intent", type=typ, connected=bool(out.connected), carry_over=prev_carry,
                              clarification_question=(out.clarification_question or NEEDS_CLARIFICATION_DEFAULT).strip())

    topic = (out.topic or "").strip() or user_message
    if typ == "new":       # tidak mewarisi carry_over lama
        return Classification(category="intent", type="new", connected=False, topic=topic, carry_over=model_carry)
    return Classification(category="intent", type=typ, connected=True, topic=topic,
                          carry_over={**prev_carry, **model_carry})
