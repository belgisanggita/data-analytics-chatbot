"""Data Agent (generate-lalu-eksekusi; pandas pada dataset CSV/Excel, di sandbox subprocess) -> chat §7.3.

LLM menulis SATU blok ```python; app menyiapkan data (unduh Parquet dari MinIO, cache ETag), cek statis, dan menjalankan
kode di sandbox. Error -> pesan dikirim ke LLM untuk perbaikan (maks. AGENT_MAX_RETRY). JANGAN memakai
PythonAstREPLTool / create_pandas_dataframe_agent.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.agent.tools.classifier_agent import now_jakarta, today_str
from app.agent.tools.codegen import generate_and_execute
from app.index import qdrant_index as qi
from app.llm.chat_llm import LLMRateLimitError, describe_error
from app.prompts.data_prompt import DATA_PROMPT
from app.utils.logger import get_logger
from app.utils.sandbox import RESULT_MAX_ROWS, download_dataset_parts, run_code

log = get_logger("data_agent")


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


def _make_execute(files: dict[str, list[Path]]):
    def execute(code: str) -> tuple[bool, Any]:
        log.info("Kode Data Agent dijalankan:\n%s", code[:2000])
        res = run_code(code, files)
        log.info("Kode Data Agent %s", "berhasil" if res.ok else f"gagal: {(res.error or '')[:300]}")
        if not res.ok:
            return False, res.error or "Eksekusi gagal"
        return True, res.result

    return execute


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
    datasets = [d.strip().removeprefix("uploads.") for d in datasets]   # inventaris menulis "uploads.<nama>"
    missing = [d for d in datasets if d not in cards]
    if not datasets or missing:
        return _error(step_id, datasets, "Dataset tidak ada di katalog: " + ", ".join(missing or ["(kosong)"]))

    try:
        files = {name: download_dataset_parts(cards[name]) for name in datasets}
    except Exception as e:
        log.warning("Dataset tidak dapat diunduh: %s", type(e).__name__)
        return _error(step_id, datasets, "dataset tidak dapat diakses")

    variables = {"today": today_str(), "cards": "\n\n".join(format_dataset_card(cards[n]) for n in datasets),
                 "glossary": glossary_text or "(tidak ada)", "task": task}
    try:
        code, result, last_error = generate_and_execute(DATA_PROMPT, variables, "python", _make_execute(files),
                                                        "data_agent")
    except LLMRateLimitError:
        raise
    except Exception as e:
        log.warning("Data Agent gagal: %s", describe_error(e))
        return _error(step_id, datasets, f"Data Agent gagal ({type(e).__name__})")

    if code is None:
        return _error(step_id, datasets, last_error or "Tidak ada kode yang berhasil dijalankan.")
    truncated = isinstance(result, dict) and "rows" in result and result.get("row_count", 0) > RESULT_MAX_ROWS
    return {"step_id": step_id, "type": "data", "status": "empty" if _is_empty(result) else "ok",
            "datasets": datasets, "code": code, "result": result, "truncated": truncated,
            "executed_at": now_jakarta().isoformat(timespec="seconds")}
