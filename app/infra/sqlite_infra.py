"""SQLite: tabel sources, ingestion_runs, doc_ingestion_runs + enkripsi Fernet -> sql-csv §3.1, dokumen §4.5."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

from cryptography.fernet import Fernet
from pydantic import BaseModel

from app.config.properties_setup import get_settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
  id               TEXT PRIMARY KEY,
  name             TEXT UNIQUE NOT NULL,
  type             TEXT NOT NULL,
  enc_credential   BLOB,
  created_at       TEXT NOT NULL,
  last_ingested_at TEXT
);

CREATE TABLE IF NOT EXISTS ingestion_runs (
  id          TEXT PRIMARY KEY,
  source_id   TEXT NOT NULL REFERENCES sources(id),
  trigger     TEXT NOT NULL,
  status      TEXT NOT NULL,
  started_at  TEXT NOT NULL,
  finished_at TEXT,
  stats       TEXT,
  error       TEXT
);

CREATE TABLE IF NOT EXISTS doc_ingestion_runs (
  id           TEXT PRIMARY KEY,
  doc_id       TEXT NOT NULL,
  version      INTEGER NOT NULL,
  file_name    TEXT NOT NULL,
  trigger      TEXT NOT NULL,
  status       TEXT NOT NULL,
  started_at   TEXT NOT NULL,
  finished_at  TEXT,
  stats        TEXT,
  error        TEXT
);
"""

SOURCE_TYPES = ("mysql", "file")
RUN_TRIGGERS = ("connect", "refresh", "upload", "append")
RUN_STATUSES = ("running", "awaiting_description", "success", "partial", "failed", "cancelled")
DOC_RUN_TRIGGERS = ("upload", "update", "retry", "reembed")
DOC_RUN_STATUSES = ("running", "awaiting_description", "success", "failed", "cancelled")
_FINAL_STATUSES = ("success", "partial", "failed", "cancelled")


class MySQLCredential(BaseModel):
    host: str
    port: int = 3306
    db: str
    user: str
    password: str


class Source(BaseModel):
    id: str
    name: str
    type: str
    created_at: str
    last_ingested_at: str | None = None


def _now() -> str:
    return datetime.now(get_settings().timezone).isoformat(timespec="seconds")


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    path = get_settings().SQLITE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with _connect() as conn:
        conn.executescript(_SCHEMA)


def _fernet() -> Fernet:
    return Fernet(get_settings().FERNET_KEY.encode())


def encrypt_credential(cred: MySQLCredential) -> bytes:
    return _fernet().encrypt(cred.model_dump_json().encode())


def decrypt_credential(token: bytes) -> MySQLCredential:
    return MySQLCredential(**json.loads(_fernet().decrypt(token)))


# ---- sources ----

def _to_source(row: sqlite3.Row) -> Source:
    return Source(**{k: row[k] for k in ("id", "name", "type", "created_at", "last_ingested_at")})


def create_source(name: str, type: str, credential: MySQLCredential | None = None) -> Source:
    if type not in SOURCE_TYPES:
        raise ValueError(f"type source tidak dikenal: {type}")
    if (type == "mysql") != (credential is not None):
        raise ValueError("credential wajib untuk 'mysql' dan harus kosong untuk 'file'")
    init_db()
    source_id = str(uuid.uuid4())
    enc = encrypt_credential(credential) if credential else None
    with _connect() as conn:
        conn.execute(
            "INSERT INTO sources (id, name, type, enc_credential, created_at) VALUES (?, ?, ?, ?, ?)",
            (source_id, name, type, enc, _now()),
        )
        row = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
    return _to_source(row)


def get_source(source_id: str) -> Source | None:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
    return _to_source(row) if row else None


def get_source_by_name(name: str) -> Source | None:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM sources WHERE name = ?", (name,)).fetchone()
    return _to_source(row) if row else None


def list_sources(type: str | None = None) -> list[Source]:
    init_db()
    with _connect() as conn:
        if type:
            rows = conn.execute("SELECT * FROM sources WHERE type = ? ORDER BY created_at", (type,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM sources ORDER BY created_at").fetchall()
    return [_to_source(r) for r in rows]


def get_credential(source_id: str) -> MySQLCredential:
    """Didekripsi di memori; jangan di-log."""
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT enc_credential FROM sources WHERE id = ?", (source_id,)).fetchone()
    if row is None or row["enc_credential"] is None:
        raise KeyError("credential tidak ditemukan untuk source ini")
    return decrypt_credential(row["enc_credential"])


def touch_source_ingested(source_id: str) -> None:
    with _connect() as conn:
        conn.execute("UPDATE sources SET last_ingested_at = ? WHERE id = ?", (_now(), source_id))


def delete_source(source_id: str) -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM ingestion_runs WHERE source_id = ?", (source_id,))
        conn.execute("DELETE FROM sources WHERE id = ?", (source_id,))


# ---- ingestion_runs ----

def start_ingestion_run(source_id: str, trigger: str, status: str = "running") -> str:
    if trigger not in RUN_TRIGGERS or status not in RUN_STATUSES:
        raise ValueError("trigger/status tidak valid")
    init_db()
    run_id = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            "INSERT INTO ingestion_runs (id, source_id, trigger, status, started_at) VALUES (?, ?, ?, ?, ?)",
            (run_id, source_id, trigger, status, _now()),
        )
    return run_id


def update_ingestion_run(run_id: str, status: str, stats: dict[str, Any] | None = None,
                         error: str | None = None) -> None:
    if status not in RUN_STATUSES:
        raise ValueError(f"status tidak valid: {status}")
    finished = _now() if status in _FINAL_STATUSES else None
    with _connect() as conn:
        conn.execute(
            "UPDATE ingestion_runs SET status = ?, finished_at = ?, stats = COALESCE(?, stats), error = ? WHERE id = ?",
            (status, finished, json.dumps(stats) if stats is not None else None, error, run_id),
        )


# ---- doc_ingestion_runs ----

def start_doc_run(doc_id: str, version: int, file_name: str, trigger: str, status: str = "running") -> str:
    if trigger not in DOC_RUN_TRIGGERS or status not in DOC_RUN_STATUSES:
        raise ValueError("trigger/status tidak valid")
    init_db()
    run_id = str(uuid.uuid4())
    with _connect() as conn:
        conn.execute(
            "INSERT INTO doc_ingestion_runs (id, doc_id, version, file_name, trigger, status, started_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (run_id, doc_id, version, file_name, trigger, status, _now()),
        )
    return run_id


def update_doc_run(run_id: str, status: str, stats: dict[str, Any] | None = None,
                   error: str | None = None) -> None:
    if status not in DOC_RUN_STATUSES:
        raise ValueError(f"status tidak valid: {status}")
    finished = _now() if status in _FINAL_STATUSES else None
    with _connect() as conn:
        conn.execute(
            "UPDATE doc_ingestion_runs SET status = ?, finished_at = ?, stats = COALESCE(?, stats), error = ? WHERE id = ?",
            (status, finished, json.dumps(stats) if stats is not None else None, error, run_id),
        )
