"""Factory ChatOpenAI (endpoint MODEL kompatibel OpenAI) + helper structured output."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Callable, Iterator, TypeVar

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.config.properties_setup import get_settings
from app.utils.logger import get_logger
from app.utils.token_usage import TokenUsageHandler, track_agent

log = get_logger("llm")

T = TypeVar("T", bound=BaseModel)

STRUCTURED_MAX_ATTEMPTS = 2  # percobaan awal + retry 1x
# Retry 429 oleh SDK openai: menunggu sesuai header retry-after (jika <= 60 detik), selain itu backoff bertahap.
LLM_MAX_RETRIES = 3
LLM_TIMEOUT = 60    # detik; tanpa ini request yang menggantung bisa menunggu 10 menit (default SDK) sebelum di-retry
RATE_LIMIT_TEXT = "Batas pemakaian model sedang tercapai. Silakan coba lagi dalam beberapa saat."


class StructuredOutputError(RuntimeError):
    """Structured output gagal / tidak valid setelah retry; perilaku error ditentukan pemanggil."""


class LLMRateLimitError(RuntimeError):
    """MODEL mengembalikan 429 dan tetap gagal setelah LLM_MAX_RETRIES; alur dihentikan (tanpa Answer Agent)."""


def is_rate_limit(e: BaseException | None) -> bool:
    seen: set[int] = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if getattr(e, "status_code", None) == 429 or type(e).__name__.endswith("RateLimitError"):
            return True
        e = e.__cause__ or e.__context__
    return False


def describe_error(e: BaseException) -> str:
    """Ringkas error LLM untuk log: jenis, status HTTP, kode error MODEL, dan 500 karakter pesan."""
    body = getattr(e, "body", None)
    err = body.get("error") if isinstance(body, dict) and isinstance(body.get("error"), dict) else {}
    code = getattr(e, "code", None) or err.get("code")
    return (f"{type(e).__name__} status={getattr(e, 'status_code', None)} code={code} "
            f"type={err.get('type')} msg={str(e)[:500]!r}")


@contextmanager
def rate_limit_guard() -> Iterator[None]:
    """Ubah error 429 dari panggilan LLM menjadi LLMRateLimitError (dan catat di log)."""
    try:
        yield
    except LLMRateLimitError:
        raise
    except Exception as e:
        if is_rate_limit(e):
            log.warning("MODEL 429 (batas pemakaian) tetap gagal setelah %d retry: %s", LLM_MAX_RETRIES, str(e)[:300])
            raise LLMRateLimitError("Batas pemakaian model tercapai") from e
        raise


def _build_llm(effort: str | None = None, **kwargs: Any) -> ChatOpenAI:
    s = get_settings()
    if effort:
        kwargs["reasoning_effort"] = effort
    return ChatOpenAI(model=s.MODEL_MODEL, base_url=s.MODEL_BASE_URL, api_key=s.MODEL_API_KEY,
                      temperature=0, max_retries=LLM_MAX_RETRIES, timeout=LLM_TIMEOUT, callbacks=[TokenUsageHandler()], **kwargs)


@lru_cache(maxsize=4)
def get_chat_llm(effort: str | None = None) -> ChatOpenAI:
    """LLM untuk panggilan tanpa tool (structured output / teks biasa). effort: reasoning_effort (low/medium/high)."""
    return _build_llm(effort)


@lru_cache(maxsize=4)
def get_tool_llm(effort: str | None = None) -> ChatOpenAI:
    """LLM untuk agent dengan tool (create_agent). GPT-OSS di MODEL tidak mendukung parallel tool calls."""
    # ChatOpenAI tidak punya field parallel_tool_calls; dikirim lewat model_kwargs ke body request.
    return _build_llm(effort, model_kwargs={"parallel_tool_calls": False})


def _stream_parsed(chain: Any, variables: dict[str, Any], on_delta: Callable[[str | None], None]) -> Any:
    """Stream chain (include_raw=True): teruskan potongan JSON mentah ke on_delta, kembalikan objek hasil parse."""
    on_delta(None)      # awal percobaan baru: pemanggil mengosongkan buffer
    parsed = None
    for chunk in chain.stream(variables):
        raw = chunk.get("raw")
        if raw is not None and isinstance(raw.content, str) and raw.content:
            on_delta(raw.content)
        if chunk.get("parsing_error"):
            raise chunk["parsing_error"]
        if chunk.get("parsed") is not None:
            parsed = chunk["parsed"]
    if parsed is None:
        raise ValueError("Structured output kosong")
    return parsed


def invoke_structured(prompt: ChatPromptTemplate, variables: dict[str, Any], schema: type[T],
                      effort: str | None = None, on_delta: Callable[[str | None], None] | None = None) -> T:
    """Panggil LLM dengan structured output (method="json_schema"), tanpa tool.

    Gagal atau tidak valid -> retry 1x -> StructuredOutputError. Error 429 -> LLMRateLimitError (tanpa retry tambahan).
    on_delta (opsional): streaming; dipanggil dengan potongan JSON mentah, dan None di awal tiap percobaan.
    """
    chain = prompt | get_chat_llm(effort).with_structured_output(schema, method="json_schema",
                                                                  include_raw=on_delta is not None)
    last_error: Exception | None = None
    for attempt in range(1, STRUCTURED_MAX_ATTEMPTS + 1):
        try:
            with track_agent(schema.__name__), rate_limit_guard():
                result = _stream_parsed(chain, variables, on_delta) if on_delta else chain.invoke(variables)
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except LLMRateLimitError:
            raise
        except Exception as e:  # jangan log isi prompt / respons
            last_error = e
            log.warning("Structured output %s gagal (percobaan %d/%d): %s",
                        schema.__name__, attempt, STRUCTURED_MAX_ATTEMPTS, describe_error(e))
    raise StructuredOutputError(f"Structured output {schema.__name__} gagal") from last_error
