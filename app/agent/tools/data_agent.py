"""Data Agent + tool run_python (pandas pada dataset CSV/Excel, di sandbox subprocess) -> chat §7.3.

App yang menyiapkan data (unduh Parquet dari MinIO, cache ETag) dan menjalankan kode di sandbox; LLM hanya menulis
bagian analisis. JANGAN memakai PythonAstREPLTool / create_pandas_dataframe_agent.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError

from app.agent.tools.classifier_agent import now_jakarta, today_str
from app.index import qdrant_index as qi
from app.llm.chat_llm import get_tool_llm
from app.prompts.data_prompt import DATA_PROMPT
from app.utils.logger import get_logger
from app.utils.sandbox import RESULT_MAX_ROWS, download_dataset_parts, run_code

log = get_logger("data_agent")

AGENT_MAX_RETRY = 2
_MAX_TOOL_CALLS = 6
_RECURSION_LIMIT = 30
_LLM_RESULT_CHARS = 4000


def format_dataset_card(p: dict[str, Any]) -> str:
    lines = [f"Dataset {p['dataset_name']} — {p['description']}", f"{p['row_count']} baris. Kolom (di `dfs['{p['dataset_name']}']`):"]
    for c in p["columns"]:
        parts = [f"- {c['name']} ({c['type']})"]
        if c.get("description"):
            parts.append(f": {c['description']}")
        extra = []
        if c.get("values"):
            extra.append("nilai: " + ", ".join(f"{k} ({v})" for k, v in c["values"].items()))
        if c.get("range"):
            extra.append(f"rentang {c['range'][0]} s/d {c['range'][1]}")
        if c.get("stats"):
            extra.append(", ".join(f"{k} {v:g}" for k, v in c["stats"].items()))
        if c.get("sensitive"):
            extra.append("SENSITIF (jangan ditampilkan)")
        lines.append("".join(parts) + (" | " + " | ".join(extra) if extra else ""))
    if p.get("sample_rows"):
        lines.append("Contoh baris: " + json.dumps(p["sample_rows"], ensure_ascii=False, default=str))
    return "\n".join(lines)


class _State:
    def __init__(self) -> None:
        self.failures = 0
        self.calls = 0
        self.success: dict[str, Any] | None = None
        self.last_error: str | None = None


def _make_run_python(files: dict[str, list[Path]], state: _State):
    def _fail(msg: str) -> str:
        state.failures += 1
        state.last_error = msg
        if state.failures > AGENT_MAX_RETRY:
            return f"GAGAL: {msg}\nBatas percobaan tercapai. Hentikan dan balas 'selesai'."
        return f"ERROR: {msg}\nPerbaiki kode lalu panggil run_python lagi."

    @tool
    def run_python(code: str) -> str:
        """Jalankan kode pandas/numpy pada `dfs` (dict nama dataset -> DataFrame). Kode WAJIB mengisi variabel `result`."""
        state.calls += 1
        if state.calls > _MAX_TOOL_CALLS or state.failures > AGENT_MAX_RETRY:
            return "Batas pemanggilan tercapai. Hentikan dan balas 'selesai'."
        log.info("Kode Data Agent dijalankan:\n%s", code[:2000])
        res = run_code(code, files)
        log.info("Kode Data Agent %s", "berhasil" if res.ok else f"gagal: {(res.error or '')[:300]}")
        if not res.ok:
            return _fail(res.error or "Eksekusi gagal")
        state.success = {"code": code, "result": res.result}
        return json.dumps(res.result, ensure_ascii=False, default=str)[:_LLM_RESULT_CHARS]

    return run_python


def _error(step_id: str, datasets: list[str], msg: str) -> dict[str, Any]:
    return {"step_id": step_id, "type": "data", "status": "error", "datasets": datasets, "error": msg,
            "executed_at": now_jakarta().isoformat(timespec="seconds")}


def _is_empty(result: Any) -> bool:
    if result is None or result == [] or result == {}:
        return True
    if isinstance(result, dict) and "rows" in result and result.get("row_count", len(result["rows"])) == 0:
        return True
    return False


def run_data_agent(task: str, datasets: list[str], step_id: str, glossary_text: str = "") -> dict[str, Any]:
    cards = {h.payload["dataset_name"]: h.payload for h in qi.scroll_kind("file_dataset")}
    missing = [d for d in datasets if d not in cards]
    if not datasets or missing:
        return _error(step_id, datasets, "Dataset tidak ada di katalog: " + ", ".join(missing or ["(kosong)"]))

    try:
        files = {name: download_dataset_parts(cards[name]) for name in datasets}
    except Exception as e:
        log.warning("Dataset tidak dapat diunduh: %s", type(e).__name__)
        return _error(step_id, datasets, "dataset tidak dapat diakses")

    state = _State()
    agent = create_agent(get_tool_llm(), [_make_run_python(files, state)])
    messages = DATA_PROMPT.format_messages(
        today=today_str(), cards="\n\n".join(format_dataset_card(cards[d]) for d in datasets),
        glossary=glossary_text or "(tidak ada)", task=task)
    try:
        agent.invoke({"messages": messages}, config={"recursion_limit": _RECURSION_LIMIT})
    except GraphRecursionError:
        log.warning("Data Agent mencapai batas rekursi")
    except Exception as e:
        log.warning("Data Agent gagal: %s", type(e).__name__)
        if state.success is None:
            return _error(step_id, datasets, f"Data Agent gagal ({type(e).__name__})")

    if state.success is None:
        return _error(step_id, datasets, state.last_error or "Tidak ada kode yang berhasil dijalankan.")
    result = state.success["result"]
    truncated = isinstance(result, dict) and "rows" in result and result.get("row_count", 0) > RESULT_MAX_ROWS
    return {"step_id": step_id, "type": "data", "status": "empty" if _is_empty(result) else "ok",
            "datasets": datasets, "code": state.success["code"], "result": result, "truncated": truncated,
            "executed_at": now_jakarta().isoformat(timespec="seconds")}
