"""SQL Agent (generate-lalu-eksekusi) -> chat §7.2.

LLM menulis SATU query dalam blok ```sql; app memvalidasi (sqlglot) lalu mengeksekusinya di MySQL (read-only,
MAX_EXECUTION_TIME 15 detik). Error/validasi gagal -> pesan dikirim ke LLM untuk perbaikan (maks. AGENT_MAX_RETRY).
Hasil dibangun APP dari eksekusi yang berhasil, bukan dari teks LLM.
"""
from __future__ import annotations

import json
from typing import Any

from app.agent.tools.classifier_agent import now_jakarta, today_str
from app.agent.tools.codegen import generate_and_execute
from app.index import qdrant_index as qi
from app.infra import sqlite_infra as sq
from app.infra.mysql_infra import get_sql_database
from app.llm.chat_llm import LLMRateLimitError, describe_error
from app.prompts.sql_prompt import SQL_PROMPT
from app.utils.logger import get_logger
from app.utils.profiler import to_jsonable
from app.utils.sql_validator import SQL_MAX_ROWS, validate_sql

log = get_logger("sql_agent")

SQL_ROWS_TO_LLM = 50     # baris yang dikembalikan ke orchestrator


# ---- kartu -> teks prompt ----

def format_sql_card(p: dict[str, Any]) -> str:
    lines = [f"Tabel {p['source_name']}.{p['table_name']} — {p['description']}"]
    meta = []
    if p.get("row_count") is not None:
        meta.append(f"perkiraan {p['row_count']} baris")
    if p.get("primary_key"):
        meta.append("PK: " + ", ".join(p["primary_key"]))
    if p.get("foreign_keys"):
        meta.append("FK: " + ", ".join(f"{f['column']} -> {f['ref']}" for f in p["foreign_keys"]))
    if meta:
        lines.append("; ".join(meta))
    lines.append("Kolom:")
    for c in p["columns"]:
        parts = [f"- {c['name']} {c['type']}"]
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


# ---- eksekusi ----

def _make_execute(db: Any, table_names: list[str], database: str | None):
    def execute(query: str) -> tuple[bool, Any]:
        v = validate_sql(query, table_names, database)
        if not v.ok:
            log.info("SQL ditolak validator: %s | %s", v.error, query[:500])
            return False, f"Query ditolak: {v.error}"
        log.info("SQL dijalankan: %s", v.sql)
        try:
            rows = db._execute(v.sql, fetch="all")
        except Exception as e:
            log.warning("SQL gagal dieksekusi: %s", type(e).__name__, exc_info=True)
            return False, f"Eksekusi gagal: {str(e)[:300]}"
        rows = list(rows)[:SQL_MAX_ROWS]
        log.info("SQL selesai: %d baris", len(rows))
        columns = list(rows[0].keys()) if rows else []
        matrix = [[to_jsonable(r[c]) for c in columns] for r in rows]
        return True, {"sql": v.sql, "columns": columns, "rows": matrix[:SQL_ROWS_TO_LLM],
                      "row_count": len(rows), "truncated": len(rows) > SQL_ROWS_TO_LLM}

    return execute


# ---- entry point ----

def _error(step_id: str, source: str, tables: list[str], msg: str) -> dict[str, Any]:
    return {"step_id": step_id, "type": "sql", "status": "error", "source": source, "tables": tables,
            "error": msg, "executed_at": now_jakarta().isoformat(timespec="seconds")}


def run_sql_agent(task: str, tables: list[str], step_id: str, glossary_text: str = "") -> dict[str, Any]:
    """`tables`: daftar "source.table". Return dict hasil (status ok | empty | error)."""
    parsed = [t.strip().split(".", 1) for t in tables if "." in t]
    if not parsed or len(parsed) != len(tables):
        return _error(step_id, "", [], "Format tables harus 'source.table'.")
    source_names = {s for s, _ in parsed}
    if len(source_names) != 1:
        return _error(step_id, ",".join(sorted(source_names)), [], "Satu panggilan hanya boleh memakai satu source.")
    source_name = parsed[0][0]
    table_names = [t for _, t in parsed]
    source = sq.get_source_by_name(source_name)
    if source_name == "uploads":
        return _error(step_id, source_name, table_names,
                      "'uploads.*' adalah dataset file (CSV/Excel), bukan tabel SQL. Gunakan data_agent.")
    if source is None or source.type != "mysql":
        return _error(step_id, source_name, table_names, f"Source '{source_name}' tidak ditemukan.")

    cards = {h.payload["table_name"]: h.payload for h in qi.scroll_kind("sql_table", source_id=source.id)}
    missing = [t for t in table_names if t not in cards]
    if missing:
        return _error(step_id, source_name, table_names, "Tabel tidak ada di katalog: " + ", ".join(missing))

    db = None
    try:
        try:
            db = get_sql_database(source.id, include_tables=table_names)
        except Exception as e:
            log.warning("SQL source %s tidak dapat diakses: %s", source_name, type(e).__name__)
            return _error(step_id, source_name, table_names, f"sumber {source_name} tidak dapat diakses")
        database = getattr(db._engine.url, "database", None)
        variables = {"dialect": "mysql", "today": today_str(), "tables": ", ".join(table_names),
                     "cards": "\n\n".join(format_sql_card(cards[t]) for t in table_names),
                     "glossary": glossary_text or "(tidak ada)", "task": task}
        try:
            _, success, last_error = generate_and_execute(SQL_PROMPT, variables, "sql",
                                                          _make_execute(db, table_names, database), "sql_agent")
        except LLMRateLimitError:
            raise
        except Exception as e:
            log.warning("SQL Agent gagal: %s", describe_error(e))
            return _error(step_id, source_name, table_names, f"SQL Agent gagal ({type(e).__name__})")
    finally:
        if db is not None:
            db._engine.dispose()

    if success is None:
        return _error(step_id, source_name, table_names, last_error or "Tidak ada query yang berhasil dijalankan.")
    s = success
    result: dict[str, Any] = {
        "step_id": step_id, "type": "sql", "status": "ok" if s["row_count"] > 0 else "empty",
        "source": source_name, "tables": table_names, "sql": s["sql"], "columns": s["columns"], "rows": s["rows"],
        "row_count": s["row_count"], "truncated": s["truncated"],
        "executed_at": now_jakarta().isoformat(timespec="seconds"),
    }
    if s["truncated"]:
        result["summary"] = f"Menampilkan {len(s['rows'])} dari {s['row_count']} baris."
    return result
