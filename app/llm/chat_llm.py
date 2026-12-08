"""Factory ChatOpenAI (endpoint Groq kompatibel OpenAI) + helper structured output."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, TypeVar

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.config.properties_setup import get_settings
from app.utils.logger import get_logger

log = get_logger("llm")

T = TypeVar("T", bound=BaseModel)

STRUCTURED_MAX_ATTEMPTS = 2  # percobaan awal + retry 1x


class StructuredOutputError(RuntimeError):
    """Structured output gagal / tidak valid setelah retry; perilaku error ditentukan pemanggil."""


def _build_llm(**kwargs: Any) -> ChatOpenAI:
    s = get_settings()
    return ChatOpenAI(model=s.GROQ_MODEL, base_url=s.GROQ_BASE_URL, api_key=s.GROQ_API_KEY,
                      temperature=0, **kwargs)


@lru_cache(maxsize=1)
def get_chat_llm() -> ChatOpenAI:
    """LLM untuk panggilan tanpa tool (structured output / teks biasa)."""
    return _build_llm()


@lru_cache(maxsize=1)
def get_tool_llm() -> ChatOpenAI:
    """LLM untuk agent dengan tool (create_agent). GPT-OSS di Groq tidak mendukung parallel tool calls."""
    # ChatOpenAI tidak punya field parallel_tool_calls; dikirim lewat model_kwargs ke body request.
    return _build_llm(model_kwargs={"parallel_tool_calls": False})


def invoke_structured(prompt: ChatPromptTemplate, variables: dict[str, Any], schema: type[T]) -> T:
    """Panggil LLM dengan structured output (method="json_schema"), tanpa tool.

    Gagal atau tidak valid -> retry 1x -> StructuredOutputError.
    """
    chain = prompt | get_chat_llm().with_structured_output(schema, method="json_schema")
    last_error: Exception | None = None
    for attempt in range(1, STRUCTURED_MAX_ATTEMPTS + 1):
        try:
            result = chain.invoke(variables)
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except Exception as e:  # jangan log isi prompt / respons
            last_error = e
            log.warning("Structured output %s gagal (percobaan %d/%d): %s",
                        schema.__name__, attempt, STRUCTURED_MAX_ATTEMPTS, type(e).__name__)
    raise StructuredOutputError(f"Structured output {schema.__name__} gagal") from last_error
