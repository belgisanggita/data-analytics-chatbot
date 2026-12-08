"""Validasi SQL dengan sqlglot (dialek MySQL) sebelum eksekusi -> chat §7.2."""
from __future__ import annotations

import re

import sqlglot
from pydantic import BaseModel
from sqlglot import exp

SQL_MAX_ROWS = 1000
_FORBIDDEN_FUNCTIONS = {"LOAD_FILE", "SLEEP", "BENCHMARK"}
_FORBIDDEN_TEXT = re.compile(r"\bINTO\s+(OUTFILE|DUMPFILE)\b", re.IGNORECASE)
_SELECT_ROOTS = (exp.Select, exp.Union, exp.Subquery)


class SqlValidation(BaseModel):
    ok: bool
    sql: str | None = None     # SQL final (LIMIT ditambahkan bila perlu)
    error: str | None = None   # pesan penolakan, dikirim kembali ke LLM


def _reject(msg: str) -> SqlValidation:
    return SqlValidation(ok=False, error=msg)


def validate_sql(sql: str, allowed_tables: list[str], allowed_db: str | None = None) -> SqlValidation:
    """`allowed_tables`: nama tabel saja (tanpa nama source). Tabel di luar daftar ditolak."""
    if not sql or not sql.strip():
        return _reject("SQL kosong.")
    if _FORBIDDEN_TEXT.search(sql):
        return _reject("INTO OUTFILE / INTO DUMPFILE tidak diizinkan.")
    try:
        statements = [s for s in sqlglot.parse(sql, read="mysql") if s is not None]
    except sqlglot.errors.SqlglotError as e:
        return _reject(f"SQL tidak valid secara sintaks MySQL: {str(e)[:200]}")
    if len(statements) != 1:
        return _reject("Hanya satu statement yang diizinkan.")
    tree = statements[0]
    if not isinstance(tree, _SELECT_ROOTS):
        return _reject("Hanya SELECT (atau WITH ... SELECT) yang diizinkan.")
    if tree.find(exp.Into) is not None:
        return _reject("SELECT ... INTO tidak diizinkan.")

    for fn in tree.find_all(exp.Func):
        name = (fn.name or fn.sql_name() or "").upper()
        if name in _FORBIDDEN_FUNCTIONS:
            return _reject(f"Fungsi {name} tidak diizinkan.")

    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    allowed = {t.lower() for t in allowed_tables}
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if name in cte_names and not t.db:
            continue
        if name not in allowed:
            return _reject(f"Tabel '{t.name}' tidak diizinkan. Tabel yang boleh dipakai: {', '.join(sorted(allowed_tables))}.")
        if t.db and allowed_db and t.db.lower() != allowed_db.lower():
            return _reject(f"Database '{t.db}' tidak diizinkan.")

    if tree.args.get("limit") is None:
        tree = tree.limit(SQL_MAX_ROWS)
    return SqlValidation(ok=True, sql=tree.sql(dialect="mysql"))
