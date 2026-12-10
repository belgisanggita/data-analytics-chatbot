"""Pencatatan pemakaian token per panggilan LLM, per agent, dan total per pertanyaan.

Handler dipasang pada ChatOpenAI (app/llm/chat_llm.py). Nama agent dan akumulator per pertanyaan dibawa lewat
ContextVar, sehingga ikut ke thread yang dipakai LangChain/LangGraph.
"""
from __future__ import annotations

import threading
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from app.utils.logger import get_logger

log = get_logger("tokens")

_agent: ContextVar[str] = ContextVar("token_agent", default="unknown")
_question: ContextVar["QuestionUsage | None"] = ContextVar("token_question", default=None)


class QuestionUsage:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def add(self, row: dict[str, Any]) -> None:
        with self._lock:
            self.calls.append(row)

    def summary(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = defaultdict(lambda: {"calls": 0, "prompt": 0, "completion": 0,
                                                              "reasoning": 0, "total": 0})
        for c in self.calls:
            for key in (c["agent"], "TOTAL"):
                s = out[key]
                s["calls"] += 1
                s["prompt"] += c["prompt"]
                s["completion"] += c["completion"]
                s["reasoning"] += c["reasoning"]
                s["total"] += c["total"]
        return dict(out)


@contextmanager
def track_agent(name: str) -> Iterator[None]:
    token = _agent.set(name)
    try:
        yield
    finally:
        _agent.reset(token)


@contextmanager
def track_question() -> Iterator[QuestionUsage]:
    usage = QuestionUsage()
    token = _question.set(usage)
    try:
        yield usage
    finally:
        _question.reset(token)
        s = usage.summary()
        for agent, v in sorted(s.items(), key=lambda kv: (kv[0] == "TOTAL", kv[0])):
            log.info("Token pertanyaan | %s | calls=%d prompt=%d completion=%d reasoning=%d total=%d",
                     agent, v["calls"], v["prompt"], v["completion"], v["reasoning"], v["total"])


def _extract(response: LLMResult) -> tuple[int, int, int, int]:
    prompt = completion = reasoning = total = 0
    for gens in response.generations:
        for g in gens:
            msg = getattr(g, "message", None)
            um = getattr(msg, "usage_metadata", None)
            if um:
                prompt += um.get("input_tokens", 0)
                completion += um.get("output_tokens", 0)
                total += um.get("total_tokens", 0)
                reasoning += (um.get("output_token_details") or {}).get("reasoning", 0)
    if not total:   # fallback: llm_output dari provider
        u = (response.llm_output or {}).get("token_usage") or {}
        prompt, completion = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        total = u.get("total_tokens", prompt + completion)
        reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    return prompt, completion, reasoning, total


class TokenUsageHandler(BaseCallbackHandler):
    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        try:
            prompt, completion, reasoning, total = _extract(response)
            agent = _agent.get()
            log.info("Token | %s | prompt=%d completion=%d reasoning=%d total=%d",
                     agent, prompt, completion, reasoning, total)
            q = _question.get()
            if q is not None:
                q.add({"agent": agent, "prompt": prompt, "completion": completion,
                       "reasoning": reasoning, "total": total})
        except Exception:   # pencatatan tidak boleh menggagalkan panggilan LLM
            log.warning("Pencatatan token gagal", exc_info=True)
