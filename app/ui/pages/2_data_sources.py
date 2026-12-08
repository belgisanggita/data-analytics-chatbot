"""Halaman Data Sources: Connect DB, Upload CSV/Excel, Upload Dokumen, daftar sumber, edit deskripsi, glossary."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.config.properties_setup import ConfigError, get_settings
from app.index import qdrant_index as qi
from app.infra import sqlite_infra as sq
from app.infra.mysql_infra import test_connection
from app.ingestion import document_ingest as di
from app.ingestion import file_ingest as fi
from app.ingestion import sql_ingest as si
from app.ingestion.description_drafter import resolve_description_source, validate_description
from app.utils.extract_pdf import OcrUnavailableError
from app.utils.logger import get_logger

log = get_logger("ui.data_sources")

DESCRIPTION_GUIDE = (
    "Panduan deskripsi: 1) Berisi apa? (satu baris mewakili apa)  2) Periode / cakupan data  "
    "3) Istilah atau kode penting  4) Contoh pertanyaan yang bisa dijawab dari data ini."
)
DOC_GUIDE = (
    "Panduan deskripsi: 1) Dokumen apa ini? (SOP, kebijakan, laporan, FAQ, ...)  2) Topik yang dibahas  "
    "3) Cakupan / periode berlaku  4) Contoh pertanyaan yang bisa dijawab dari dokumen ini."
)
ENCODINGS = ["utf-8", "utf-8-sig", "latin-1"]

try:
    _settings = get_settings()
    _app_name, _app_version = _settings.APP_NAME, _settings.APP_VERSION
except ConfigError:
    _app_name, _app_version = "Data Analytics", ""
st.set_page_config(page_title=f"{_app_name} — Data Sources", page_icon="🗄️", layout="wide")
if _app_version:
    st.sidebar.caption(f"{_app_name} v{_app_version}")
log.info("Halaman Data Sources dimuat")
st.title("🗄️ Data Sources")

try:
    get_settings()
except ConfigError as e:
    st.error(str(e))
    st.stop()


# ---- util UI ----

def _invalidate() -> None:
    """Inventaris di halaman Chat di-cache (st.cache_data); bersihkan setelah ingestion / perubahan katalog."""
    st.cache_data.clear()


def _flash(kind: str, text: str) -> None:
    """Pesan yang bertahan melewati st.rerun() (ditampilkan sekali di daftar sumber)."""
    st.session_state["ds_flash"] = (kind, text)


def _confirm_button(key: str, label: str, question: str) -> bool:
    """Tombol hapus dua langkah: tombol -> pertanyaan konfirmasi -> "Ya, hapus". True hanya saat dikonfirmasi."""
    flag = f"confirm_{key}"
    if not st.session_state.get(flag):
        if st.button(label, key=f"{key}_ask"):
            log.info("UI: klik '%s' (%s)", label, key)
            st.session_state[flag] = True
            st.rerun()
        return False
    st.warning(question)
    c1, c2 = st.columns(2)
    if c1.button("Ya, hapus", type="primary", key=f"{key}_yes"):
        log.info("UI: konfirmasi hapus (%s)", key)
        st.session_state.pop(flag, None)
        return True
    if c2.button("Batal", key=f"{key}_no"):
        log.info("UI: batal hapus (%s)", key)
        st.session_state.pop(flag, None)
        st.rerun()
    return False


def _show_error(e: Exception, prefix: str = "") -> None:
    log.warning("UI error: %s", type(e).__name__, exc_info=e)
    st.error(f"{prefix}{e}" if str(e) else f"{prefix}{type(e).__name__}")


def _reset(prefixes: tuple[str, ...]) -> None:
    for k in [k for k in st.session_state if k.startswith(prefixes)]:
        del st.session_state[k]


def _show_checks(check_or_warnings: Any) -> None:
    warnings = check_or_warnings.warnings if hasattr(check_or_warnings, "warnings") else check_or_warnings
    for w in warnings:
        st.warning(w)


def _col_desc_inputs(columns: list[str], prefix: str, initial: dict[str, str]) -> dict[str, str]:
    out = {}
    for c in columns:
        out[c] = st.text_input(c, value=initial.get(c, ""), key=f"{prefix}_{c}")
    return out


def _approve(table: str, description: str, draft_text: str | None, col_desc: dict[str, str]) -> si.ApprovedTable | None:
    check = validate_description(description, table)
    for err in check.errors:
        st.error(err)
    if not check.ok:
        return None
    _show_checks(check)
    return si.ApprovedTable(table_name=table, description=description.strip(),
                            description_source=resolve_description_source(draft_text, description),
                            column_descriptions=col_desc)


def _columns_df(profile: Any) -> pd.DataFrame:
    return pd.DataFrame([{"kolom": c.name, "tipe": c.type, "sensitif": c.sensitive,
                          "null_ratio": c.null_ratio} for c in profile.columns])


# =====================================================================================
# Connect Database (sql-csv §4)
# =====================================================================================

def _sql_flow(trigger: str) -> None:
    state = st.session_state.get("ds_sql")
    if not state or state["trigger"] != trigger:
        return
    source = sq.get_source(state["source_id"])
    st.markdown(f"#### {'Refresh metadata' if trigger == 'refresh' else 'Pilih tabel'} — `{source.name}`")

    if state["stage"] == "select":
        for w in state.get("warnings", []):
            st.warning(w)
        names = [t.name for t in state["schemas"]]
        selected = st.multiselect("Tabel yang diindeks", names, default=names, key=f"ds_sql_sel_{trigger}")
        overrides: dict[str, set[str]] = {}
        by_name = {t.name: t for t in state["schemas"]}
        for t in selected:
            old = state["existing"].get(t)
            cols = [c.name for c in by_name[t].columns]
            default = ([c["name"] for c in old.get("columns", []) if c.get("sensitive")] if old
                       else [c for c in cols if si.is_sensitive_name(c)])
            with st.expander(f"Kolom sensitif — {t}"):
                st.caption("Kolom sensitif: nilai tidak di-profiling, tidak masuk sample rows, dan tidak dikirim ke LLM.")
                overrides[t] = set(st.multiselect("Kolom sensitif", cols, default=default, key=f"ds_sens_{trigger}_{t}"))
        c1, c2 = st.columns(2)
        if c1.button("Proses (profiling + draf deskripsi)", disabled=not selected, key=f"ds_sql_go_{trigger}"):
            try:
                with st.spinner("Profiling tabel dan membuat draf deskripsi..."):
                    state["bundle"] = si.prepare_review(state["source_id"], selected, trigger, overrides)
                state["stage"] = "review"
                state["approved"] = set()
                st.rerun()
            except Exception as e:
                _show_error(e, "Gagal memproses: ")
        if c2.button("Batal", key=f"ds_sql_cancel_sel_{trigger}"):
            st.session_state.pop("ds_sql")
            st.rerun()

    elif state["stage"] == "review":
        _sql_review(state, trigger)

    elif state["stage"] == "done":
        res = state["result"]
        st.success(f"Selesai (status: {res.status}). {res.stats}")
        for t, ws in res.warnings.items():
            for w in ws:
                st.warning(f"{t}: {w}")
        for t in state.get("pending", []):
            st.info(f"`{t}` — **Butuh deskripsi** (belum dibuatkan kartu).")
        if st.button("Tutup", key=f"ds_sql_close_{trigger}"):
            st.session_state.pop("ds_sql")
            _reset(("sql_desc_", "sql_col_"))
            st.rerun()


def _sql_review(state: dict[str, Any], trigger: str) -> None:
    bundle: si.ReviewBundle = state["bundle"]
    approvals: dict[str, si.ApprovedTable] = {}
    collected: dict[str, tuple[str, str | None, dict[str, str]]] = {}

    for item in bundle.items:
        name = item.table.name
        label = "🆕 Butuh deskripsi" if item.needs_description else "✓ Deskripsi dipertahankan"
        with st.expander(f"{name} — {label}", expanded=item.needs_description):
            if item.profile.partial:
                st.warning("Sebagian profiling gagal/timeout; kolom terkait tanpa profil (status akan `partial`).")
            st.dataframe(_columns_df(item.profile), hide_index=True)
            if item.profile.sample_rows:
                st.caption("Contoh baris")
                st.dataframe(pd.DataFrame(item.profile.sample_rows), hide_index=True)
            if not item.needs_description:
                st.write(item.existing["description"])
                continue
            draft_text = item.draft.description if item.draft else None
            if item.draft is None:
                st.info("Draf LLM tidak tersedia; tulis deskripsi secara manual.")
            st.caption(DESCRIPTION_GUIDE)
            desc = st.text_area("Deskripsi", value=draft_text or "", height=160, key=f"sql_desc_{name}")
            initial = {c.name: c.description for c in item.draft.columns} if item.draft else {}
            with st.expander("Deskripsi kolom (opsional)"):
                col_desc = _col_desc_inputs([c.name for c in item.table.columns], f"sql_col_{name}", initial)
            collected[name] = (desc, draft_text, col_desc)
            if st.button("Setujui", key=f"sql_ok_{name}"):
                if _approve(name, desc, draft_text, col_desc):
                    state["approved"].add(name)
            if name in state["approved"]:
                st.success("Disetujui")

    pending = [i.table.name for i in bundle.items if i.needs_description and i.table.name not in state["approved"]]
    new_tables = [i.table.name for i in bundle.items if i.needs_description]
    if new_tables and st.button("Setujui semua", key="sql_ok_all"):
        ok = [n for n in new_tables if _approve(n, *collected[n])]
        state["approved"].update(ok)
        st.rerun()

    for n in state["approved"]:
        if n in collected:
            ap = _approve(n, *collected[n])
            if ap:
                approvals[n] = ap
    if pending:
        st.info("Butuh deskripsi (tidak akan dibuatkan kartu): " + ", ".join(f"`{p}`" for p in pending))

    c1, c2 = st.columns(2)
    if c1.button("Simpan ke katalog", type="primary", key="sql_save"):
        try:
            with st.spinner("Menyimpan kartu..."):
                state["result"] = si.finalize(bundle, approvals)
            _invalidate()
            state["pending"] = pending
            state["stage"] = "done"
            state["bundle"] = None
            st.rerun()
        except Exception as e:
            _show_error(e, "Gagal menyimpan: ")
    if c2.button("Batal", key="sql_cancel"):
        si.cancel_review(bundle)
        st.session_state.pop("ds_sql")
        _reset(("sql_desc_", "sql_col_"))
        st.rerun()


def tab_connect() -> None:
    st.subheader("Hubungkan database MySQL")
    st.caption("Hanya metadata yang diindeks; data tetap di MySQL. Gunakan akun read-only.")
    with st.form("connect_form"):
        name = st.text_input("Nama source", placeholder="core_db")
        c1, c2 = st.columns(2)
        host = c1.text_input("Host")
        port = c2.number_input("Port", min_value=1, max_value=65535, value=3306)
        db = st.text_input("Database")
        c3, c4 = st.columns(2)
        user = c3.text_input("User")
        password = c4.text_input("Password", type="password")
        b1, b2 = st.columns(2)
        test = b1.form_submit_button("Test connection")
        go = b2.form_submit_button("Hubungkan", type="primary")

    if test or go:
        if not all([name.strip(), host.strip(), db.strip(), user.strip()]):
            st.error("Nama source, host, database, dan user wajib diisi.")
        else:
            cred = sq.MySQLCredential(host=host.strip(), port=int(port), db=db.strip(), user=user.strip(), password=password)
            try:
                if test:
                    with st.spinner("Menguji koneksi..."):
                        test_connection(cred)
                    st.success("Koneksi berhasil.")
                else:
                    with st.spinner("Menghubungkan dan membaca schema..."):
                        res = si.connect_source(name.strip(), cred)
                        schemas = si.introspect(res.source.id)
                    _invalidate()
                    st.session_state["ds_sql"] = {"source_id": res.source.id, "trigger": "connect", "stage": "select",
                                                  "schemas": schemas, "existing": {}, "bundle": None,
                                                  "warnings": res.warnings}
                    st.rerun()
            except Exception as e:
                _show_error(e, "Gagal: ")
    _sql_flow("connect")


# =====================================================================================
# Upload CSV / Excel (sql-csv §5)
# =====================================================================================

def _file_review(state: dict[str, Any]) -> None:
    bundles: list[fi.UploadBundle] = state["bundles"]
    done: dict[str, Any] = state["done"]
    for i, b in enumerate(bundles):
        with st.container(border=True):
            st.markdown(f"**{b.dataset_name}** — {'dataset baru' if b.mode == 'new' else 'append ke dataset'}")
            if b.run_id in done:
                st.info("Dibatalkan.") if done[b.run_id] is None else st.success(f"Tersimpan. {done[b.run_id].stats}")
                continue
            st.dataframe(_columns_df(b.profile), hide_index=True)
            if b.profile.sample_rows:
                st.dataframe(pd.DataFrame(b.profile.sample_rows), hide_index=True)
            for w in b.id_warnings:
                st.warning(w)
            approval = None
            if b.mode == "new":
                draft_text = b.draft.description if b.draft else None
                if b.draft is None:
                    st.info("Draf LLM tidak tersedia; tulis deskripsi secara manual.")
                st.caption(DESCRIPTION_GUIDE)
                desc = st.text_area("Deskripsi", value=draft_text or "", height=150, key=f"f_desc_{i}")
                initial = {c.name: c.description for c in b.draft.columns} if b.draft else {}
                with st.expander("Deskripsi kolom (opsional)"):
                    cd = _col_desc_inputs([c.name for c in b.profile.columns], f"f_col_{i}", initial)
                ready = True
                check = validate_description(desc, b.dataset_name, b.filename)
                if st.button("Setujui & Simpan", type="primary", key=f"f_save_{i}"):
                    for err in check.errors:
                        st.error(err)
                    if check.ok:
                        _show_checks(check)
                        approval = si.ApprovedTable(table_name=b.dataset_name, description=desc.strip(),
                                                    description_source=resolve_description_source(draft_text, desc),
                                                    column_descriptions=cd)
            else:
                old = b.existing
                st.write(old["description"])
                if st.checkbox("Edit deskripsi (mis. periode data bertambah)", key=f"f_edit_{i}"):
                    desc = st.text_area("Deskripsi", value=old["description"], height=150, key=f"f_edit_desc_{i}")
                    check = validate_description(desc, b.dataset_name, b.filename)
                    if st.button("Simpan perubahan & append", type="primary", key=f"f_save_{i}"):
                        for err in check.errors:
                            st.error(err)
                        if check.ok:
                            _show_checks(check)
                            approval = si.ApprovedTable(table_name=b.dataset_name, description=desc.strip(),
                                                        description_source="manual",
                                                        column_descriptions={c["name"]: c.get("description", "")
                                                                             for c in old["columns"]})
                else:
                    if st.button("Simpan (append)", type="primary", key=f"f_save_{i}"):
                        approval = False
            if approval is not None:
                try:
                    with st.spinner("Menyimpan ke MinIO dan katalog..."):
                        done[b.run_id] = fi.commit_upload(b, approval or None)
                    _invalidate()
                    st.rerun()
                except Exception as e:
                    _show_error(e, "Gagal menyimpan (klik tombol simpan lagi untuk mencoba ulang): ")
            if st.button("Batal", key=f"f_cancel_{i}"):
                fi.cancel_upload(b)
                done[b.run_id] = None
                st.rerun()
    if st.button("Selesai / unggah file lain", key="f_reset"):
        for b in bundles:
            if b.run_id not in done:
                fi.cancel_upload(b)
        st.session_state.pop("ds_file")
        _reset(("f_desc_", "f_col_", "f_edit", "f_save_", "f_cfg_"))
        st.rerun()


def tab_file() -> None:
    st.subheader("Upload CSV / Excel")
    up = st.file_uploader("File CSV atau Excel", type=["csv", "xlsx", "xls"], key="ds_file_up")
    state = st.session_state.get("ds_file")
    if state and state.get("bundles"):
        _file_review(state)
        return
    if up is None:
        return

    data, name, fid = up.getvalue(), up.name, up.file_id
    try:
        ext = fi.validate_upload(name, data)
    except ValueError as e:
        st.error(str(e))
        return

    configs: list[tuple[str, fi.ReadConfig]] = []
    if ext == "csv":
        enc, delim = fi.detect_csv_config(data)
        c1, c2, c3 = st.columns(3)
        delimiter = c1.text_input("Delimiter", value=delim, key=f"f_cfg_delim_{fid}")
        encoding = c2.selectbox("Encoding", ENCODINGS, index=ENCODINGS.index(enc), key=f"f_cfg_enc_{fid}")
        header = int(c3.number_input("Baris header", min_value=0, value=0, key=f"f_cfg_hdr_{fid}"))
        configs.append((name.rsplit(".", 1)[0],
                        fi.ReadConfig(format="csv", delimiter=delimiter or ",", encoding=encoding, header_row=header)))
    else:
        sheets = fi.list_sheets(data)
        chosen = st.multiselect("Sheet (setiap sheet = satu dataset)", sheets, default=sheets[:1], key=f"f_cfg_sheets_{fid}")
        for sh in chosen:
            header = int(st.number_input(f"Baris header — {sh}", min_value=0, value=0, key=f"f_cfg_hdr_{fid}_{sh}"))
            configs.append((f"{name.rsplit('.', 1)[0]}_{sh}", fi.ReadConfig(format=ext, sheet=sh, header_row=header)))
    if not configs:
        return

    existing = {h.payload["dataset_name"]: h.id for h in qi.scroll_kind("file_dataset")}
    plans: list[dict[str, Any]] = []
    for idx, (default_name, cfg) in enumerate(configs):
        with st.container(border=True):
            label = cfg.sheet or name
            st.markdown(f"**{label}**")
            try:
                raw = fi.read_raw(data, cfg, nrows=fi.PREVIEW_ROWS)
            except Exception as e:
                _show_error(e, "Tidak bisa membaca dengan konfigurasi ini: ")
                return
            st.dataframe(raw, hide_index=True)
            mode = st.radio("Mode", ["Dataset baru", "Append"], horizontal=True, key=f"f_cfg_mode_{fid}_{idx}")
            plan: dict[str, Any] = {"cfg": cfg}
            if mode == "Dataset baru":
                plan["mode"] = "new"
                plan["name"] = st.text_input("Nama dataset", value=fi.slugify(default_name), key=f"f_cfg_name_{fid}_{idx}")
            elif existing:
                plan["mode"] = "append"
                target = st.selectbox("Dataset tujuan", sorted(existing), key=f"f_cfg_target_{fid}_{idx}")
                plan["append_to"] = existing[target]
            else:
                st.warning("Belum ada dataset untuk di-append.")
                return
            cols = fi.normalize_column_names(list(raw.columns))
            plan["sensitive"] = set(st.multiselect(
                "Kolom sensitif", cols, default=[c for c in cols if fi.is_sensitive_name(c)],
                key=f"f_cfg_sens_{fid}_{idx}"))
            plans.append(plan)

    if st.button("Proses (normalisasi + profiling + draf deskripsi)", type="primary", key=f"f_go_{fid}"):
        bundles: list[fi.UploadBundle] = []
        ok = True
        with st.spinner("Memproses file..."):
            for p in plans:
                try:
                    bundles.append(fi.prepare_upload(
                        data, name, p["cfg"], p["mode"], dataset_name=p.get("name"), append_to=p.get("append_to"),
                        sensitive_override=p["sensitive"]))
                except fi.SchemaMismatchError as e:
                    ok = False
                    st.error("Schema file tidak cocok dengan dataset:")
                    st.code("\n".join(e.diff.lines()))
                except Exception as e:
                    ok = False
                    _show_error(e, f"{p['cfg'].sheet or name}: ")
        if ok and bundles:
            st.session_state["ds_file"] = {"bundles": bundles, "done": {}}
            st.rerun()
        for b in bundles:       # sebagian gagal: jangan biarkan run menggantung
            fi.cancel_upload(b)


# =====================================================================================
# Upload Dokumen (dokumen §5-§6)
# =====================================================================================

def _doc_review(fid: str, b: di.DocumentBundle, state: dict[str, Any]) -> None:
    with st.container(border=True):
        st.markdown(f"**{b.doc_title}** — {b.file_name} (v{b.version}{', update' if b.existing else ''})")
        if fid in state["done"]:
            st.success(f"Tersimpan. {state['done'][fid].stats}")
            return
        st.write(f"Kategori: {b.doc_category} · Divisi: {b.division}")
        st.write(f"Halaman: {b.page_count if b.page_count is not None else '-'} · Halaman OCR: "
                 f"{b.ocr_pages or '-'} · Tabel: {b.table_count} · Section: {b.section_count}")
        for m in b.messages:
            st.info(m)
        if b.headings:
            with st.expander(f"Heading ({len(b.headings)})"):
                st.write("\n".join(f"- {h}" for h in b.headings))
        st.caption(DOC_GUIDE)
        suggestion = b.draft.description if b.draft else None
        initial = b.existing["description"] if b.existing else (suggestion or "")
        if b.draft is None:
            st.info("Draf LLM tidak tersedia; tulis deskripsi secara manual.")
        elif b.existing:
            st.info("Saran dari LLM untuk versi baru:")
            st.write(suggestion)
        desc = st.text_area("Deskripsi", value=initial, height=170, key=f"d_desc_{fid}")
        check = validate_description(desc, b.doc_title, b.file_name)
        c1, c2 = st.columns(2)
        if c1.button("Simpan & Index", type="primary", key=f"d_save_{fid}"):
            for err in check.errors:
                st.error(err)
            if check.ok:
                _show_checks(check)
                source = resolve_description_source(initial if b.existing else suggestion, desc)
                try:
                    with st.spinner("Menyimpan, chunking, embedding, dan indexing..."):
                        state["done"][fid] = di.index_document(b, desc, source)
                    _invalidate()
                    st.rerun()
                except OcrUnavailableError as e:
                    st.error(str(e))
                except Exception as e:
                    _show_error(e, "Gagal (klik Simpan & Index lagi untuk mencoba ulang): ")
        if c2.button("Batal", key=f"d_cancel_{fid}"):
            di.cancel_document(b)
            state["bundles"].pop(fid)
            st.rerun()


def tab_document() -> None:
    st.subheader("Upload Dokumen (PDF, DOCX, TXT)")
    state = st.session_state.setdefault("ds_doc", {"bundles": {}, "done": {}, "titles": {}})
    files = st.file_uploader("Dokumen", type=["pdf", "docx", "txt"], accept_multiple_files=True, key="ds_doc_up")
    for up in files or []:
        fid = up.file_id
        if fid in state["bundles"]:
            _doc_review(fid, state["bundles"][fid], state)
            continue
        data = up.getvalue()
        with st.container(border=True):
            st.markdown(f"**{up.name}**")
            try:
                if fid not in state["titles"]:
                    state["titles"][fid] = di.default_doc_title(up.name, data)
            except ValueError as e:
                st.error(str(e))
                continue
            title = st.text_input("Judul dokumen", value=state["titles"][fid], key=f"d_title_{fid}")
            c1, c2 = st.columns(2)
            division = c1.text_input("Divisi", key=f"d_div_{fid}")
            category = c2.selectbox("Kategori", di.DOC_CATEGORIES, key=f"d_cat_{fid}")
            conflict = state.get(f"conflict_{fid}")
            update_choice = None
            if conflict:
                st.warning(f"Dokumen dengan nama file & divisi yang sama sudah ada: {conflict['doc_title']} "
                           f"(v{conflict['version']}).")
                update_choice = st.radio("Pilih", ["Update versi", "Dokumen baru"], horizontal=True, key=f"d_upd_{fid}")
            if st.button("Proses", type="primary", key=f"d_go_{fid}"):
                if not division.strip():
                    st.error("Divisi wajib diisi.")
                    continue
                try:
                    with st.spinner("Ekstraksi, cleaning, dan draf deskripsi..."):
                        state["bundles"][fid] = di.process_document(
                            data, up.name, division, category, title,
                            update_existing=None if update_choice is None else update_choice == "Update versi")
                    state.pop(f"conflict_{fid}", None)
                    st.rerun()
                except di.NameConflictError as e:
                    state[f"conflict_{fid}"] = e.existing
                    st.rerun()
                except di.DuplicateDocumentError as e:
                    st.error(str(e))
                except OcrUnavailableError as e:
                    st.error(str(e))
                except Exception as e:
                    _show_error(e, "Gagal memproses: ")


# =====================================================================================
# Daftar Sumber, edit deskripsi, hapus (sql-csv §8, dokumen §7-§8)
# =====================================================================================

def _suggest_cb(key: str, text: str) -> None:
    st.session_state[key] = text


def _edit_card(hit: qi.Hit) -> None:
    p = hit.payload
    name = p.get("table_name") or p["dataset_name"]
    dkey = f"e_desc_{hit.id}"
    desc = st.text_area("Deskripsi", value=p["description"], height=150, key=dkey)
    with st.expander("Deskripsi kolom"):
        cd = _col_desc_inputs([c["name"] for c in p["columns"]], f"e_col_{hit.id}",
                              {c["name"]: c.get("description", "") for c in p["columns"]})
    c1, c2 = st.columns(2)
    if c1.button("Simpan deskripsi", key=f"e_save_{hit.id}"):
        try:
            check = si.edit_card_description(hit.id, desc, cd)
            _invalidate()
            _show_checks(check)
            st.success("Tersimpan; kartu di-embed ulang.")
        except Exception as e:
            _show_error(e)
    if c2.button("Buat ulang draf (LLM)", key=f"e_redraft_{hit.id}"):
        with st.spinner("Membuat draf..."):
            draft = si.redraft_card(hit.id)
        if draft is None:
            st.warning("Draf LLM gagal.")
        else:
            st.info("Saran draf (harus disetujui lewat Simpan):")
            st.write(draft.description)
            st.button("Pakai saran", key=f"e_use_{hit.id}", on_click=_suggest_cb, args=(dkey, draft.description))


def _sources_section() -> None:
    flash = st.session_state.pop("ds_flash", None)
    if flash:
        getattr(st, flash[0])(flash[1])
    st.markdown("### Database MySQL")
    _sql_flow("refresh")
    for src in sq.list_sources("mysql"):
        cards = sorted(qi.scroll_kind("sql_table", source_id=src.id), key=lambda h: h.payload["table_name"])
        with st.expander(f"{src.name} — {len(cards)} tabel (refresh terakhir: {src.last_ingested_at or '-'})"):
            if st.button("Refresh metadata", key=f"refresh_{src.id}"):
                try:
                    with st.spinner("Membaca schema..."):
                        schemas = si.introspect(src.id)
                    st.session_state["ds_sql"] = {"source_id": src.id, "trigger": "refresh", "stage": "select",
                                                  "schemas": schemas, "existing": si.existing_cards(src.id),
                                                  "bundle": None}
                    st.rerun()
                except Exception as e:
                    _show_error(e, "Gagal membaca schema: ")
            for h in cards:
                p = h.payload
                with st.expander(f"{p['table_name']} · {p.get('row_count', '?')} baris · deskripsi: {p['description_source']}"):
                    _edit_card(h)
    if not sq.list_sources("mysql"):
        st.caption("Belum ada database yang terhubung.")

    st.markdown("### Dataset (CSV / Excel)")
    datasets = sorted(qi.scroll_kind("file_dataset"), key=lambda h: h.payload["dataset_name"])
    if not datasets:
        st.caption("Belum ada dataset.")
    for h in datasets:
        p = h.payload
        with st.expander(f"{p['dataset_name']} · {p['row_count']} baris · {len(p['files'])} file"):
            _edit_card(h)
            st.markdown("**File**")
            for f in p["files"]:
                c1, c2 = st.columns([4, 1])
                c1.write(f"{f['raw'].rsplit('/', 1)[-1]} — {f['rows']} baris, diunggah {f['uploaded_at']}")
                if c2.button("Hapus file", key=f"delf_{h.id}_{f['raw']}"):
                    try:
                        fi.delete_file(h.id, f["raw"])
                        _invalidate()
                        st.rerun()
                    except Exception as e:
                        _show_error(e)
            if _confirm_button(f"deld_{h.id}", "Hapus dataset",
                               f"Hapus dataset '{p['dataset_name']}' beserta semua filenya? Tindakan ini tidak bisa dibatalkan."):
                try:
                    fi.delete_dataset(h.id)
                    _invalidate()
                    _flash("success", f"Dataset '{p['dataset_name']}' dihapus.")
                    st.rerun()
                except Exception as e:
                    _show_error(e, "Gagal menghapus dataset: ")

    st.markdown("### Dokumen")
    docs = sorted(qi.scroll_kind("document"), key=lambda h: h.payload["doc_title"].lower())
    if not docs:
        st.caption("Belum ada dokumen.")
    for h in docs:
        p = h.payload
        with st.expander(f"{p['doc_title']} · {p['doc_category']} · {p['division']} · v{p['version']}"):
            st.write(f"File: {p['file_name']} · Halaman: {p.get('page_count') or '-'} · Chunk: {p['chunk_count']} · "
                     f"OCR: {p.get('ocr_pages') or '-'}")
            dkey = f"de_desc_{p['doc_id']}"
            c1, c2 = st.columns(2)
            title = c1.text_input("Judul", value=p["doc_title"], key=f"de_title_{p['doc_id']}")
            division = c2.text_input("Divisi", value=p["division"], key=f"de_div_{p['doc_id']}")
            cats = list(di.DOC_CATEGORIES)
            category = st.selectbox("Kategori", cats, index=cats.index(p["doc_category"]) if p["doc_category"] in cats else 0,
                                    key=f"de_cat_{p['doc_id']}")
            desc = st.text_area("Deskripsi", value=p["description"], height=150, key=dkey)
            b1, b2 = st.columns(2)
            if b1.button("Simpan perubahan", key=f"de_save_{p['doc_id']}"):
                try:
                    with st.spinner("Menyimpan dan embed ulang..."):
                        warnings = di.edit_document_metadata(
                            p["doc_id"],
                            description=desc if desc.strip() != p["description"].strip() else None,
                            doc_category=category if category != p["doc_category"] else None,
                            division=division if division.strip() != p["division"] else None,
                            doc_title=title if title.strip() != p["doc_title"] else None)
                    _invalidate()
                    _show_checks(warnings)
                    st.success("Tersimpan.")
                except Exception as e:
                    _show_error(e)
            if b2.button("Buat ulang draf (LLM)", key=f"de_redraft_{p['doc_id']}"):
                try:
                    with st.spinner("Membuat draf..."):
                        draft = di.redraft_document(p["doc_id"])
                    if draft is None:
                        st.warning("Draf LLM gagal.")
                    else:
                        st.info("Saran draf (harus disetujui lewat Simpan perubahan):")
                        st.write(draft.description)
                        st.button("Pakai saran", key=f"de_use_{p['doc_id']}", on_click=_suggest_cb,
                                  args=(dkey, draft.description))
                except Exception as e:
                    _show_error(e)
            if _confirm_button(f"dedd_{p['doc_id']}", "Hapus dokumen",
                               f"Hapus dokumen '{p['doc_title']}' (semua versi, chunk, dan file asli)? Tindakan ini tidak bisa dibatalkan."):
                try:
                    di.delete_document(p["doc_id"])
                    _invalidate()
                    _flash("success", f"Dokumen '{p['doc_title']}' dihapus.")
                    st.rerun()
                except Exception as e:
                    _show_error(e, "Gagal menghapus dokumen: ")


# =====================================================================================
# Glossary (sql-csv §7)
# =====================================================================================

def tab_glossary() -> None:
    st.subheader("Glossary")
    st.caption("Istilah bisnis; definisi wajib diisi.")
    with st.form("glossary_form", clear_on_submit=True):
        term = st.text_input("Istilah")
        definition = st.text_area("Definisi")
        related = st.text_input("Terkait (opsional, pisahkan dengan koma)", placeholder="core_db.transactions.status")
        if st.form_submit_button("Simpan istilah"):
            try:
                si.upsert_glossary(term, definition, [r.strip() for r in related.split(",") if r.strip()])
                _invalidate()
                st.success("Tersimpan.")
            except Exception as e:
                _show_error(e)
    for g in si.list_glossary():
        with st.expander(g["term"]):
            d = st.text_area("Definisi", value=g["definition"], key=f"g_def_{g['term']}")
            c1, c2 = st.columns(2)
            if c1.button("Simpan", key=f"g_save_{g['term']}"):
                try:
                    si.upsert_glossary(g["term"], d, g.get("related") or [])
                    _invalidate()
                    st.success("Tersimpan.")
                except Exception as e:
                    _show_error(e)
            if c2.button("Hapus", key=f"g_del_{g['term']}"):
                si.delete_glossary(g["term"])
                _invalidate()
                st.rerun()


# =====================================================================================

t_connect, t_file, t_doc, t_list, t_gloss = st.tabs(
    ["Connect Database", "Upload CSV / Excel", "Upload Dokumen", "Daftar Sumber", "Glossary"])
with t_connect:
    tab_connect()
with t_file:
    tab_file()
with t_doc:
    tab_document()
with t_list:
    _sources_section()
with t_gloss:
    tab_glossary()
