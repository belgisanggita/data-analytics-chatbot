"""Entry Streamlit (multipage). Jalankan dari root proyek: python -m streamlit run app/ui/main.py"""
import streamlit as st

from app.config.properties_setup import ConfigError, get_settings
from app.infra import sqlite_infra as sq
from app.ingestion import document_ingest as di
from app.ingestion import file_ingest as fi
from app.ingestion import sql_ingest as si
from app.utils.logger import get_logger

log = get_logger("ui")

try:
    _settings = get_settings()
except ConfigError:
    _settings = None
_APP_NAME = _settings.APP_NAME if _settings else "Data Analytics"
_APP_VERSION = _settings.APP_VERSION if _settings else ""

st.set_page_config(page_title=_APP_NAME, page_icon="📊", layout="wide")


def cancel_pending_ingestion() -> None:
    """Review deskripsi yang ditinggalkan (user pindah halaman) -> run `cancelled`; tidak ada yang tersimpan."""
    state = st.session_state
    sql = state.pop("ds_sql", None)
    if sql and sql.get("bundle"):
        si.cancel_review(sql["bundle"])
    files = state.pop("ds_file", None)
    for b in (files or {}).get("bundles", []):
        if b.run_id not in (files or {}).get("done", {}):
            fi.cancel_upload(b)
    docs = state.pop("ds_doc", None)
    for fid, b in (docs or {}).get("bundles", {}).items():
        if fid not in (docs or {}).get("done", {}):
            di.cancel_document(b)


log.info("Halaman Home dimuat (%s %s)", _APP_NAME, _APP_VERSION)
cancel_pending_ingestion()

st.title(f"📊 {_APP_NAME}")
if _APP_VERSION:
    st.caption(f"Versi {_APP_VERSION}")
st.write("Tanyakan data transaksi dan dokumen perusahaan dalam bahasa sehari-hari.")
st.markdown("- **Chat** — tanya jawab dari database MySQL, file CSV/Excel, dan dokumen.\n"
            "- **Data Sources** — hubungkan database, unggah file & dokumen, kelola deskripsi dan glossary.")

if _settings is None:
    try:
        get_settings()
    except ConfigError as e:
        st.error(str(e))
else:
    sq.init_db()
