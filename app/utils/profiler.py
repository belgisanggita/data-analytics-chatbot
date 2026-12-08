"""Profiling kolom (MySQL via query agregat, DataFrame via pandas) + helper kartu sumber.

Helper kartu (`build_card_embed_text`, `embed_hash`, `utc_now_iso`) dipakai bersama oleh sql_ingest & file_ingest
-> sql-csv §6.
"""
from __future__ import annotations

import hashlib
import re
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import pandas as pd
import sqlalchemy as sa
from pydantic import BaseModel
from sqlalchemy.engine import Engine

from app.config.properties_setup import get_settings
from app.llm.embedding import EMBEDDING_MAX_TOKENS, count_tokens
from app.utils.logger import get_logger

log = get_logger("profiler")

MAX_DISTINCT_VALUES = 50
SAMPLE_ROWS = 3
SENSITIVE_NAME_TOKENS = ("email", "phone", "nik")
SENSITIVE_NAME_SUBSTRINGS = ("card_number",)
UPLOADS_SOURCE_NAME = "uploads"


# ---- util umum ----

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def to_jsonable(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, Decimal):
        return int(v) if v == v.to_integral_value() else float(v)
    if isinstance(v, (datetime, date, pd.Timestamp)):
        if pd.isna(v):
            return None
        return v.isoformat(sep=" ") if isinstance(v, (datetime, pd.Timestamp)) else v.isoformat()
    if isinstance(v, timedelta):
        return str(v)
    if isinstance(v, bytes):
        return v.hex()
    if hasattr(v, "item"):  # numpy scalar
        v = v.item()
        if isinstance(v, float) and v != v:
            return None
        return v
    if isinstance(v, float) and v != v:
        return None
    return v


def is_sensitive_name(name: str) -> bool:
    lowered = name.lower()
    tokens = set(re.split(r"[^a-z0-9]+", lowered))
    return bool(tokens & set(SENSITIVE_NAME_TOKENS)) or any(s in lowered for s in SENSITIVE_NAME_SUBSTRINGS)


# ---- model profil ----

class ColumnProfile(BaseModel):
    name: str
    type: str
    nullable: bool | None = None
    null_ratio: float | None = None
    values: dict[str, int] | None = None
    range: list[str] | None = None
    stats: dict[str, float] | None = None
    sensitive: bool = False


class TableProfile(BaseModel):
    row_count: int | None = None
    columns: list[ColumnProfile]
    sample_rows: list[dict[str, Any]] = []
    partial: bool = False  # True jika ada query profiling yang gagal/timeout


# ---- profiling MySQL ----

def _kind_of(sql_type: Any) -> str | None:
    if isinstance(sql_type, (sa.types.DateTime, sa.types.Date)):
        return "date"
    if isinstance(sql_type, (sa.types.Numeric, sa.types.Integer, sa.types.Float)):
        return "num"
    if isinstance(sql_type, sa.types.String):  # termasuk Text & Enum
        return "str"
    return None


def profile_mysql_table(engine: Engine, table: str, columns: list[dict[str, Any]],
                        sensitive: set[str], row_count: int | None) -> TableProfile:
    """`columns`: [{"name", "type" (objek SQLAlchemy), "nullable"}]. Timeout/error per query -> field null, partial=True."""
    q = engine.dialect.identifier_preparer.quote
    t = q(table)
    partial = False
    profiles: list[ColumnProfile] = []

    with engine.connect() as conn:
        def run(sql: str):
            nonlocal partial
            try:
                return conn.execute(sa.text(sql)).fetchall()
            except Exception as e:
                partial = True
                log.warning("Query profiling gagal pada tabel %s: %s", table, type(e).__name__)
                conn.rollback()
                return None

        for col in columns:
            name, ctype = col["name"], col["type"]
            cp = ColumnProfile(name=name, type=str(ctype), nullable=col.get("nullable"),
                               sensitive=name in sensitive)
            if cp.sensitive:
                profiles.append(cp)
                continue
            c = q(name)
            rows = run(f"SELECT AVG({c} IS NULL) FROM {t}")
            if rows and rows[0][0] is not None:
                cp.null_ratio = float(rows[0][0])
            kind = _kind_of(ctype)
            if kind == "str":
                rows = run(f"SELECT {c}, COUNT(*) FROM {t} GROUP BY {c} ORDER BY 2 DESC LIMIT {MAX_DISTINCT_VALUES + 1}")
                if rows is not None and len(rows) <= MAX_DISTINCT_VALUES:
                    cp.values = {str(r[0]): int(r[1]) for r in rows if r[0] is not None}
            elif kind == "date":
                rows = run(f"SELECT MIN({c}), MAX({c}) FROM {t}")
                if rows and rows[0][0] is not None:
                    cp.range = [str(to_jsonable(rows[0][0])), str(to_jsonable(rows[0][1]))]
            elif kind == "num":
                rows = run(f"SELECT MIN({c}), MAX({c}), AVG({c}) FROM {t}")
                if rows and rows[0][0] is not None:
                    cp.stats = {k: float(v) for k, v in zip(("min", "max", "avg"), rows[0])}
            profiles.append(cp)

        sample_rows: list[dict[str, Any]] = []
        safe_cols = [c["name"] for c in columns if c["name"] not in sensitive]
        if safe_cols:
            rows = None
            try:
                result = conn.execute(sa.text(f"SELECT {', '.join(q(n) for n in safe_cols)} FROM {t} LIMIT {SAMPLE_ROWS}"))
                rows = [dict(zip(safe_cols, (to_jsonable(v) for v in r))) for r in result.fetchall()]
            except Exception as e:
                partial = True
                log.warning("Sample rows gagal (%s): %s", table, type(e).__name__)
                conn.rollback()
            sample_rows = rows or []

    return TableProfile(row_count=row_count, columns=profiles, sample_rows=sample_rows, partial=partial)


# ---- profiling DataFrame ----

def profile_dataframe(df: pd.DataFrame, types: dict[str, str], sensitive: set[str]) -> TableProfile:
    """`types`: nama kolom -> 'datetime' | 'int' | 'float' | 'string'."""
    profiles: list[ColumnProfile] = []
    for name in df.columns:
        ctype = types[name]
        s = df[name]
        cp = ColumnProfile(name=name, type=ctype, sensitive=name in sensitive)
        if not cp.sensitive:
            cp.null_ratio = float(s.isna().mean()) if len(s) else None
            nn = s.dropna()
            if len(nn):
                if ctype == "string":
                    vc = nn.astype(str).value_counts()
                    if len(vc) <= MAX_DISTINCT_VALUES:
                        cp.values = {str(k): int(v) for k, v in vc.items()}
                elif ctype == "datetime":
                    cp.range = [str(to_jsonable(nn.min())), str(to_jsonable(nn.max()))]
                else:
                    cp.stats = {"min": float(nn.min()), "max": float(nn.max()), "avg": float(nn.mean())}
        profiles.append(cp)

    safe_cols = [c for c in df.columns if c not in sensitive]
    sample = [{k: to_jsonable(v) for k, v in row.items()} for row in df[safe_cols].head(SAMPLE_ROWS).to_dict("records")]
    return TableProfile(row_count=len(df), columns=profiles, sample_rows=sample)


# ---- teks embedding kartu (sql-csv §6) ----

def _column_line(col: dict[str, Any], with_values: bool = True) -> str:
    desc = (col.get("description") or "").strip()
    line = f"- {col['name']}"
    parts = []
    if desc:
        parts.append(desc)
    values = col.get("values")
    if with_values and values and not col.get("sensitive"):
        parts.append("Nilai: " + ", ".join(values.keys()))
    if parts:
        line += ": " + ". ".join(parts)
    return line


def _fits(text: str) -> bool:
    return count_tokens(get_settings().EMBEDDING_PASSAGE_PREFIX + text) <= EMBEDDING_MAX_TOKENS


def fits_embedding(text: str) -> bool:
    """Teks (+ prefix passage) muat dalam batas token model embedding."""
    return _fits(text)


def build_card_embed_text(payload: dict[str, Any]) -> str:
    """Deskripsi paling depan; statistik & sample rows tidak di-embed.

    Jika melebihi batas token: deskripsi tidak dipotong; kolom tanpa deskripsi dibuang dari belakang, lalu nilai
    kategori dibuang, lalu kolom dibuang dari belakang. Masih melebihi -> ValueError.
    """
    if payload["kind"] == "sql_table":
        head = f"[Tabel] {payload['table_name']} (sumber: {payload.get('source_name', '')}, {payload.get('source_type', 'mysql')})"
    else:
        fmt = (payload.get("origin") or {}).get("format", "file")
        head = f"[Dataset] {payload['dataset_name']} (sumber: {payload.get('source_name') or UPLOADS_SOURCE_NAME}, {fmt})"
    desc_line = f"Deskripsi: {payload['description']}"
    cols = list(payload.get("columns", []))

    def compose(cs: list[dict[str, Any]], with_values: bool) -> str:
        lines = [head, desc_line]
        if cs:
            lines.append("Kolom:")
            lines.extend(_column_line(c, with_values) for c in cs)
        return "\n".join(lines)

    text = compose(cols, True)
    if _fits(text):
        return text
    # 1. buang kolom tanpa deskripsi dari belakang
    while not _fits(text):
        idx = next((i for i in range(len(cols) - 1, -1, -1) if not (cols[i].get("description") or "").strip()), None)
        if idx is None:
            break
        cols.pop(idx)
        text = compose(cols, True)
    if _fits(text):
        return text
    # 2. buang nilai kategori
    text = compose(cols, False)
    # 3. buang kolom dari belakang
    while not _fits(text) and cols:
        cols.pop()
        text = compose(cols, False)
    if not _fits(text):
        raise ValueError("Deskripsi terlalu panjang untuk batas token model embedding")
    return text


def embed_hash(text: str) -> str:
    return sha256_hex(text)
