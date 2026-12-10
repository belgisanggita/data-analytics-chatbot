"""Halaman Chat: progres, jawaban, sumber, dan history (st.session_state) -> chat §10-§12."""
from __future__ import annotations

import threading
from typing import Any

import pandas as pd
import streamlit as st
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

from app.agent.graph import Sources, build_sources, run_chat, turn_text
from app.agent.tools.orchestrator_agent import Inventory, load_inventory
from app.config.properties_setup import ConfigError, get_settings
from app.ingestion import document_ingest as di
from app.ingestion import file_ingest as fi
from app.ingestion import sql_ingest as si
from app.utils.logger import get_logger

log = get_logger("ui.chat")

ERROR_TEXT = "Maaf, terjadi kesalahan saat memproses pertanyaan Anda. Silakan coba lagi."
INVENTORY_ERROR_TEXT = "Tidak dapat membaca katalog sumber (Qdrant tidak dapat dihubungi). Periksa layanan lalu coba lagi."

try:
    _settings = get_settings()
    _app_name, _app_version = _settings.APP_NAME, _settings.APP_VERSION
except ConfigError:
    _app_name, _app_version = "Data Analytics", ""
st.set_page_config(page_title=f"{_app_name} — Chat", page_icon="💬", layout="wide")
if _app_version:
    st.sidebar.caption(f"{_app_name} v{_app_version}")

try:
    get_settings()
except ConfigError as e:
    st.error(str(e))
    st.stop()


def _cancel_pending_ingestion() -> None:
    """Review deskripsi yang ditinggalkan (user pindah ke halaman Chat) -> run `cancelled`."""
    state = st.session_state
    sql = state.pop("ds_sql", None)
    if sql and sql.get("bundle"):
        si.cancel_review(sql["bundle"])
    files = state.pop("ds_file", None)
    for b in (files or {}).get("bundles", []):
        if b.run_id not in files["done"]:
            fi.cancel_upload(b)
    docs = state.pop("ds_doc", None)
    for fid, b in (docs or {}).get("bundles", {}).items():
        if fid not in docs["done"]:
            di.cancel_document(b)


_cancel_pending_ingestion()


@st.cache_data(ttl=60, show_spinner=False)
def _inventory() -> Inventory:
    """Inventaris sumber (kartu + glossary); cache 60 detik, dibersihkan setelah ingestion (Data Sources)."""
    return load_inventory()


# ---- tampilan ----

def _maybe_chart(columns: list[str], rows: list[list[Any]], key: str) -> None:
    """Kolom tanggal + kolom numerik -> st.line_chart otomatis (tanpa LLM)."""
    if len(rows) < 2 or not columns:
        return
    df = pd.DataFrame(rows, columns=columns)
    date_col = None
    for c in columns:
        s = df[c].dropna()
        if s.empty or not s.map(lambda v: isinstance(v, str) and any(ch in v for ch in "-/")).all():
            continue
        parsed = pd.to_datetime(df[c], errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.9:
            date_col, df[c] = c, parsed
            break
    if date_col is None:
        return
    numeric = [c for c in columns if c != date_col and pd.to_numeric(df[c], errors="coerce").notna().any()
               and not isinstance(df[c].dropna().iloc[0], str)]
    if numeric:
        st.line_chart(df.sort_values(date_col).set_index(date_col)[numeric], key=f"chart_{key}")


def _render_sources(src: Sources, key: str) -> None:
    charts: list[tuple[list, list, str]] = []
    with st.expander("Sumber"):
        _render_sources_body(src, key, charts)
    for cols, rows, k in charts:
        _maybe_chart(cols, rows, k)


def _render_sources_body(src: Sources, key: str, charts: list) -> None:
    if src.docs:
        st.markdown("**Sumber dokumen**")
        for i, d in enumerate(src.docs):
            c1, c2 = st.columns([9, 1])
            label = f"📄 {d.doc_title} — {'; '.join(d.sections)}" + (f", {d.pages}" if d.pages else "")
            c1.write(label + (" (hasil scan)" if d.ocr else ""))
            if d.url:
                c2.link_button("Buka", d.url, key=f"{key}_doc_{i}")
    if src.sql or src.data:
        st.markdown("**Sumber data**")
    for s in src.sql:
        st.write(f"🗄️ **{s.source}.{', '.join(s.tables)}**" + (f" — {s.description}" if s.description else ""))
        if s.executed_at:
            st.caption(f"Data diambil {s.executed_at}")
        st.code(s.sql, language="sql")
        st.dataframe(pd.DataFrame(s.rows, columns=s.columns), hide_index=True)
        if s.truncated:
            st.caption(f"Menampilkan {len(s.rows)} dari {s.row_count} baris.")
        charts.append((s.columns, s.rows, f"{key}_{s.step_id}"))
    for d in src.data:
        for ds in d.datasets:
            st.write(f"📊 **{ds.name}**" + (f" — {ds.description}" if ds.description else ""))
            for j, f in enumerate(ds.files):
                c1, c2 = st.columns([9, 1])
                c1.write(f"{f.name}" + (f" (diunggah {f.uploaded_at})" if f.uploaded_at else ""))
                if f.url:
                    c2.link_button("Buka", f.url, key=f"{key}_{d.step_id}_{ds.name}_{j}")
        st.code(d.code, language="python")
        r = d.result
        if isinstance(r, dict) and "columns" in r and "rows" in r:
            st.dataframe(pd.DataFrame(r["rows"], columns=r["columns"]), hide_index=True)
        else:
            st.json(r)
        if isinstance(r, dict) and "columns" in r:
            charts.append((r["columns"], r["rows"], f"{key}_{d.step_id}"))


def render_turn(turn: dict[str, Any], key: str) -> None:
    st.markdown(turn_text(turn))
    answer = turn.get("answer") or {}
    for ins in answer.get("insights", []):
        st.markdown(f"- {ins}")
    if answer.get("limitations"):
        st.caption(f"Catatan: {answer['limitations']}")
    plan = turn.get("plan")
    if plan:
        with st.expander("Langkah analisis"):
            for s in plan.get("steps", []):
                st.markdown(f"- {s}")
            st.caption(plan.get("reason", ""))
    if answer.get("evidence"):
        try:
            _render_sources(build_sources(turn), key)
        except Exception as e:
            log.warning("Gagal membangun daftar sumber: %s", type(e).__name__)
            st.caption("Daftar sumber tidak dapat ditampilkan.")
    pending = turn.get("pending")
    if pending and pending.get("text") and pending["text"] not in turn_text(turn):
        st.markdown(f"_{pending['text']}_")


def _progress_writer(status: Any, stream_box: Any):
    ctx = get_script_run_ctx()

    def on_event(e: dict[str, Any]) -> None:
        # Tool dijalankan LangGraph di thread lain; beri thread itu konteks script agar st.status bisa diperbarui.
        add_script_run_ctx(threading.current_thread(), ctx)
        ev = e.get("event")
        if ev == "classified":
            status.write("✓ Memahami pertanyaan")
        elif ev == "summarizing":
            status.write("⟳ Merangkum percakapan")
        elif ev == "plan":
            p = e["plan"]
            parts = []
            if p.get("needs_data"):
                parts.append("data (" + ", ".join(p.get("data_sources", [])) + ")")
            if p.get("needs_docs"):
                parts.append("dokumen")
            status.write("✓ Rencana: " + " → ".join(parts or ["tanpa sumber"]))
        elif ev == "tool_start":
            status.write(f"⟳ {e['label']}")
        elif ev == "tool_end":
            res = e.get("result", {})
            bad = res.get("status") in ("error",) or res.get("found") is False
            status.write(f"{'⚠' if bad else '✓'} {e['label']}" + (f" ({res.get('status', 'tidak ditemukan')})" if bad else ""))
        elif ev == "answering":
            status.write("⟳ Menyusun jawaban")
        elif ev == "answer_delta":
            stream_box.markdown(e["text"] + " ▌")
    return on_event


# ---- halaman ----

log.info("Halaman Chat dimuat")
turns: list[dict[str, Any]] = st.session_state.setdefault("turns", [])

st.title("💬 Chat")

st.markdown("""<style>
:root { --clear-bottom: 4.1rem; --clear-right: 2.3rem; --clear-size: 2.5rem; }
@media (min-width: 576px) { :root { --clear-right: 6.3rem; } }

/* beri ruang di kanan tombol kirim untuk tombol hapus */
[data-testid="stChatInputSubmitButton"] { margin-right: 3.2rem; }

.st-key-clear_chat_box { position: fixed; bottom: var(--clear-bottom); right: var(--clear-right);
                         width: var(--clear-size); z-index: 1000; }
.st-key-clear_chat_box button { width: var(--clear-size); height: var(--clear-size); min-height: var(--clear-size);
                                padding: 0; border: none; border-radius: 0.5rem;
                                background: rgba(128, 128, 128, 0.25); color: inherit;
                                display: flex; align-items: center; justify-content: center;
                                transition: background 0.15s ease, color 0.15s ease; }
.st-key-clear_chat_box button:hover:not(:disabled) { background: rgba(255, 75, 75, 0.22); color: #ff4b4b; }
.st-key-clear_chat_box button:disabled { opacity: 0.35; }
/* sembunyikan teks label, sisakan ikon */
.st-key-clear_chat_box button [data-testid="stMarkdownContainer"] { display: none; }
.st-key-clear_chat_box button [data-testid="stIconMaterial"] { font-size: 1.35rem; margin: 0; }
</style>""", unsafe_allow_html=True)
clear_slot = st.container(key="clear_chat_box")

if not turns:
    st.caption("Tanyakan data transaksi atau isi dokumen perusahaan dalam bahasa sehari-hari.")
for i, t in enumerate(turns):
    with st.chat_message("user"):
        st.write(t["user_message"])
    with st.chat_message("assistant"):
        render_turn(t, f"h{i}")

prompt = st.chat_input("Tanyakan sesuatu...")
if prompt:
    log.info("Pertanyaan diterima (%d karakter)", len(prompt))
    with st.chat_message("user"):
        st.write(prompt)
    with st.chat_message("assistant"):
        try:
            inventory = _inventory()
        except Exception as e:
            log.warning("Inventaris gagal dimuat: %s", type(e).__name__, exc_info=True)
            st.error(INVENTORY_ERROR_TEXT)
            st.stop()
        status = st.status("Memahami pertanyaan...", expanded=True)
        stream_box = st.empty()
        try:
            turn = run_chat(prompt, turns, inventory, _progress_writer(status, stream_box))
        except Exception as e:
            log.warning("Chat gagal: %s", type(e).__name__, exc_info=True)
            status.update(label="Gagal", state="error", expanded=False)
            stream_box.empty()
            st.error(ERROR_TEXT)
            st.stop()
        status.update(label="Selesai", state="complete", expanded=False)
        stream_box.empty()      # teks streaming digantikan jawaban final (sudah diverifikasi) oleh render_turn
        turns.append(turn)
        render_turn(turn, f"h{len(turns) - 1}")

with clear_slot:
    if st.button(
        "Hapus chat",
        key="clear_chat",
        icon=":material/delete:",
        help="Kosongkan riwayat percakapan",
        disabled=not turns,
    ):
        log.info("UI: percakapan dihapus (%d turn)", len(turns))
        turns.clear()
        st.rerun()