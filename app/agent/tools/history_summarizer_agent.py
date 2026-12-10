"""History Summarizer: menjawab permintaan ringkasan percakapan dari history (tanpa tool, tanpa retrieval) -> chat §4.7."""
from __future__ import annotations

from typing import Any

from langchain_core.output_parsers import StrOutputParser

from app.agent.tools.classifier_agent import usable_turns
from app.llm.chat_llm import get_chat_llm, rate_limit_guard
from app.utils.token_usage import track_agent
from app.prompts.history_summarizer_prompt import HISTORY_SUMMARIZER_PROMPT
from app.utils.chunker import ntok
from app.utils.logger import get_logger

log = get_logger("history_summarizer")

SUMMARY_MAX_TOKENS = 4000


def build_summary_history(turns: list[dict[str, Any]]) -> str:
    """topic & answer_summary semua turn (kecuali sapaan & penolakan), terbaru dulu, sampai SUMMARY_MAX_TOKENS."""
    lines: list[str] = []
    total = 0
    for t in reversed(usable_turns(turns)):
        block = f"- Topic: {t['topic']}\n  Ringkasan jawaban: {t.get('answer_summary') or '-'}"
        n = ntok(block)
        if total + n > SUMMARY_MAX_TOKENS:
            break
        lines.append(block)
        total += n
    return "\n".join(lines)


def summarize_history(user_message: str, turns: list[dict[str, Any]]) -> str:
    """Return teks ringkasan. Gagal -> exception (pemanggil menampilkan pesan error singkat; user dapat mengulang)."""
    chain = HISTORY_SUMMARIZER_PROMPT | get_chat_llm("low") | StrOutputParser()
    with track_agent("history_summarizer"), rate_limit_guard():
        return chain.invoke({"history": build_summary_history(turns), "user_message": user_message}).strip()
