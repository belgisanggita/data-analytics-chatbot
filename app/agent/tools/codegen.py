"""Generate-lalu-eksekusi untuk SQL Agent dan Data Agent (tanpa tool calling).

LLM menulis SATU blok kode markdown; app memvalidasi dan mengeksekusinya. Jika validasi/eksekusi gagal, pesan error
dikirim kembali ke LLM untuk versi perbaikan (maksimal AGENT_MAX_RETRY kali). Sukses -> langsung dikembalikan,
tanpa panggilan LLM tambahan.
"""
from __future__ import annotations

import re
from typing import Any, Callable

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.llm.chat_llm import get_chat_llm, rate_limit_guard
from app.utils.logger import get_logger
from app.utils.token_usage import track_agent

log = get_logger("codegen")

AGENT_MAX_RETRY = 2
_BLOCK = re.compile(r"```[A-Za-z0-9_+-]*[ \t]*\r?\n(.*?)```", re.DOTALL)


class CodeBlockParser(BaseOutputParser[str]):
    """Ambil isi blok kode markdown pertama; tidak ada blok -> OutputParserException (membawa teks aslinya)."""

    def parse(self, text: str) -> str:
        m = _BLOCK.search(text)
        if not m or not m.group(1).strip():
            raise OutputParserException("Balasan tidak memuat blok kode.", llm_output=text)
        return m.group(1).strip()


def generate_and_execute(prompt: ChatPromptTemplate, variables: dict[str, Any], language: str,
                         execute: Callable[[str], tuple[bool, Any]], agent_name: str,
                         max_retry: int = AGENT_MAX_RETRY) -> tuple[str | None, Any, str | None]:
    """`prompt` wajib punya MessagesPlaceholder("feedback"). `execute(code)` -> (True, hasil) atau (False, pesan error).

    Return (kode, hasil, None) jika berhasil; (None, None, error_terakhir) jika semua percobaan gagal.
    Error 429 -> LLMRateLimitError; error LLM lain dilempar ke pemanggil.
    """
    chain = prompt | get_chat_llm("low") | CodeBlockParser()
    feedback: list[Any] = []
    last_error: str | None = None
    for attempt in range(1, max_retry + 2):
        try:
            with track_agent(agent_name), rate_limit_guard():
                code = chain.invoke({**variables, "feedback": feedback})
        except OutputParserException as e:
            last_error = f"Balasan tidak memuat blok kode. Tulis SATU blok kode ```{language}."
            reply = e.llm_output or "(kosong)"
        else:
            ok, value = execute(code)
            if ok:
                return code, value, None
            last_error, reply = str(value), f"```{language}\n{code}\n```"
        log.info("%s percobaan %d/%d gagal: %s", agent_name, attempt, max_retry + 1, last_error[:300])
        feedback += [AIMessage(content=reply),
                     HumanMessage(content=f"ERROR: {last_error}\nPerbaiki, lalu balas dengan SATU blok kode ```{language}.")]
    return None, None, last_error
