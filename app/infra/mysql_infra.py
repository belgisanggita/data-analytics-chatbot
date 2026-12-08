"""Koneksi MySQL per source dari credential terdekripsi + SQLDatabase."""
from __future__ import annotations

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import URL, Engine

from app.infra.sqlite_infra import MySQLCredential, get_credential
from app.utils.logger import get_logger

log = get_logger("mysql")

SQL_TIMEOUT_MS = 15_000        # SQL Agent: chat §7.2
PROFILING_TIMEOUT_MS = 10_000  # profiling: sql-csv §4.2 Step 5
_CONNECT_TIMEOUT_S = 10


def build_engine(cred: MySQLCredential, max_execution_ms: int = SQL_TIMEOUT_MS) -> Engine:
    """`SET SESSION MAX_EXECUTION_TIME` dipasang di setiap koneksi baru."""
    url = URL.create("mysql+pymysql", username=cred.user, password=cred.password,
                     host=cred.host, port=cred.port, database=cred.db)
    engine = create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": _CONNECT_TIMEOUT_S})

    @event.listens_for(engine, "connect")
    def _set_timeout(dbapi_conn, _record):
        cur = dbapi_conn.cursor()
        cur.execute(f"SET SESSION MAX_EXECUTION_TIME = {int(max_execution_ms)}")
        cur.close()

    return engine


def get_engine(source_id: str, max_execution_ms: int = SQL_TIMEOUT_MS) -> Engine:
    return build_engine(get_credential(source_id), max_execution_ms)


def test_connection(cred: MySQLCredential) -> None:
    """`SELECT 1`; melempar exception jika gagal."""
    engine = build_engine(cred)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    finally:
        engine.dispose()


def get_sql_database(source_id: str, include_tables: list[str] | None = None):
    """SQLDatabase (langchain-community) untuk source ini, dibatasi ke `include_tables`."""
    from langchain_community.utilities import SQLDatabase

    return SQLDatabase(get_engine(source_id), include_tables=include_tables,
                       sample_rows_in_table_info=0)
