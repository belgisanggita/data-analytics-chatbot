"""Ingestion MySQL: connect, cek read-only, introspect, profiling, merge, upsert kartu, refresh -> sql-csv §4.

Alur dipecah agar UI bisa menjeda untuk review deskripsi:
  connect_source -> introspect -> prepare_review (profiling + draf LLM) -> [user review] -> finalize | cancel_review
Modul ini juga memuat operasi kartu generik (edit deskripsi, buat ulang draf) dan glossary (sql-csv §7, §8).
"""
from __future__ import annotations

import re
from typing import Any

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict

from app.index import qdrant_index as qi
from app.infra import sqlite_infra as sq
from app.infra.mysql_infra import PROFILING_TIMEOUT_MS, build_engine, get_engine, test_connection
from app.ingestion.description_drafter import (DescriptionCheck, TableDraft, draft_table, validate_description)
from app.utils.logger import get_logger
from app.utils.profiler import (ColumnProfile, TableProfile, build_card_embed_text, embed_hash, is_sensitive_name,
                                profile_mysql_table, utc_now_iso)

log = get_logger("sql_ingest")

_WRITE_PRIVILEGES = {"INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "ALL"}


# ---- model ----

class ColumnSchema(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str
    type: Any            # objek tipe SQLAlchemy
    nullable: bool
    comment: str | None = None


class TableSchema(BaseModel):
    name: str
    comment: str | None = None
    columns: list[ColumnSchema]
    primary_key: list[str] = []
    foreign_keys: list[dict[str, str]] = []
    row_count: int | None = None


class ConnectResult(BaseModel):
    source: sq.Source
    warnings: list[str]


class ReviewItem(BaseModel):
    table: TableSchema
    profile: TableProfile
    sensitive: list[str]
    existing: dict[str, Any] | None = None   # payload kartu lama
    draft: TableDraft | None = None          # hanya untuk tabel baru

    @property
    def needs_description(self) -> bool:
        return self.existing is None


class ReviewBundle(BaseModel):
    source_id: str
    source_name: str
    run_id: str
    trigger: str
    items: list[ReviewItem]


class ApprovedTable(BaseModel):
    table_name: str
    description: str
    description_source: str                      # llm_accepted | llm_edited | manual
    column_descriptions: dict[str, str] = {}


class FinalizeResult(BaseModel):
    status: str
    stats: dict[str, int]
    warnings: dict[str, list[str]] = {}          # table_name -> peringatan deskripsi


# ---- Step 1-3: connect ----

def check_readonly(cred: sq.MySQLCredential) -> list[str]:
    """Return daftar privilege tulis yang dimiliki user (kosong = read-only)."""
    engine = build_engine(cred)
    found: list[str] = []
    try:
        with engine.connect() as conn:
            for (grant,) in conn.execute(sa.text("SHOW GRANTS FOR CURRENT_USER()")).fetchall():
                m = re.match(r"GRANT\s+(.+?)\s+ON\s", grant, re.IGNORECASE | re.DOTALL)
                if not m:
                    continue
                for priv in m.group(1).split(","):
                    word = priv.strip().upper().split(" ")[0]
                    if word in _WRITE_PRIVILEGES and priv.strip().upper() not in found:
                        found.append(priv.strip().upper())
    finally:
        engine.dispose()
    return found


def connect_source(name: str, cred: sq.MySQLCredential) -> ConnectResult:
    """Test koneksi -> cek read-only (peringatan, tetap lanjut) -> simpan source + credential terenkripsi."""
    if sq.get_source_by_name(name):
        raise ValueError(f"Nama source '{name}' sudah dipakai")
    test_connection(cred)
    write_privs = check_readonly(cred)
    warnings = []
    if write_privs:
        msg = "User database memiliki privilege tulis (" + ", ".join(write_privs) + "); disarankan akun read-only."
        warnings.append(msg)
        log.warning("Source %s: %s", name, msg)
    source = sq.create_source(name, "mysql", cred)
    log.info("Source terhubung: %s", name)
    return ConnectResult(source=source, warnings=warnings)


# ---- Step 4: introspect ----

def introspect(source_id: str) -> list[TableSchema]:
    engine = get_engine(source_id)
    try:
        insp = sa.inspect(engine)
        db = engine.url.database
        with engine.connect() as conn:
            rows = conn.execute(
                sa.text("SELECT TABLE_NAME, TABLE_ROWS FROM information_schema.TABLES "
                        "WHERE TABLE_SCHEMA = :db AND TABLE_TYPE = 'BASE TABLE'"), {"db": db}).fetchall()
        row_counts = {r[0]: (int(r[1]) if r[1] is not None else None) for r in rows}

        tables: list[TableSchema] = []
        for name in sorted(insp.get_table_names()):
            cols = [ColumnSchema(name=c["name"], type=c["type"], nullable=bool(c.get("nullable", True)),
                                 comment=c.get("comment")) for c in insp.get_columns(name)]
            pk = insp.get_pk_constraint(name).get("constrained_columns") or []
            fks = [{"column": col, "ref": f"{fk['referred_table']}.{ref}"}
                   for fk in insp.get_foreign_keys(name)
                   for col, ref in zip(fk["constrained_columns"], fk["referred_columns"])]
            try:
                comment = (insp.get_table_comment(name) or {}).get("text")
            except NotImplementedError:
                comment = None
            tables.append(TableSchema(name=name, comment=comment, columns=cols, primary_key=list(pk),
                                      foreign_keys=fks, row_count=row_counts.get(name)))
        return tables
    finally:
        engine.dispose()


def existing_cards(source_id: str) -> dict[str, dict[str, Any]]:
    return {h.payload["table_name"]: h.payload for h in qi.scroll_kind("sql_table", source_id=source_id)}


# ---- Step 5-6: profiling + draf ----

def prepare_review(source_id: str, tables: list[str], trigger: str = "connect",
                   sensitive_overrides: dict[str, set[str]] | None = None) -> ReviewBundle:
    """Profiling tabel terpilih; draf LLM hanya untuk tabel yang belum punya kartu.

    `sensitive_overrides[table]` = himpunan lengkap kolom sensitif (mis. dari UI). Default: kartu lama,
    atau deteksi nama (email/phone/nik/card_number) untuk tabel baru.
    """
    source = sq.get_source(source_id)
    if source is None:
        raise KeyError("Source tidak ditemukan")
    overrides = sensitive_overrides or {}
    run_id = sq.start_ingestion_run(source_id, trigger)
    engine = None
    try:
        schemas = {t.name: t for t in introspect(source_id) if t.name in set(tables)}
        existing = existing_cards(source_id)
        engine = get_engine(source_id, PROFILING_TIMEOUT_MS)
        items: list[ReviewItem] = []
        for name in tables:
            schema = schemas.get(name)
            if schema is None:
                continue
            old = existing.get(name)
            if name in overrides:
                sensitive = set(overrides[name])
            elif old:
                sensitive = {c["name"] for c in old.get("columns", []) if c.get("sensitive")}
            else:
                sensitive = {c.name for c in schema.columns if is_sensitive_name(c.name)}
            profile = profile_mysql_table(
                engine, name, [{"name": c.name, "type": c.type, "nullable": c.nullable} for c in schema.columns],
                sensitive, schema.row_count)
            draft = None
            if old is None:
                draft = draft_table("tabel", name, profile.columns, profile.sample_rows, schema.comment,
                                    {c.name: c.comment for c in schema.columns if c.comment})
            items.append(ReviewItem(table=schema, profile=profile, sensitive=sorted(sensitive),
                                    existing=old, draft=draft))
    except Exception as e:
        sq.update_ingestion_run(run_id, "failed", error=type(e).__name__)
        raise
    finally:
        if engine is not None:
            engine.dispose()

    bundle = ReviewBundle(source_id=source_id, source_name=source.name, run_id=run_id, trigger=trigger, items=items)
    if any(i.needs_description for i in items):
        sq.update_ingestion_run(run_id, "awaiting_description")
    return bundle


def cancel_review(bundle: ReviewBundle) -> None:
    """User batal / meninggalkan halaman: tidak ada kartu yang ditulis."""
    sq.update_ingestion_run(bundle.run_id, "cancelled")


# ---- Step 8-11: merge, upsert, bersihkan, log ----

def _build_payload(bundle: ReviewBundle, item: ReviewItem, approval: ApprovedTable | None) -> dict[str, Any]:
    old = item.existing
    if old:
        description, source = old["description"], old["description_source"]
        updated_at = old["description_updated_at"]
        col_desc = {c["name"]: c["description"] for c in old.get("columns", []) if c.get("description")}
    else:
        assert approval is not None
        description, source = approval.description.strip(), approval.description_source
        updated_at = utc_now_iso()
        col_desc = {k: v for k, v in approval.column_descriptions.items() if v and v.strip()}

    columns: list[dict[str, Any]] = []
    for cp in item.profile.columns:
        col: dict[str, Any] = {"name": cp.name, "type": cp.type, "nullable": cp.nullable}
        if col_desc.get(cp.name):
            col["description"] = col_desc[cp.name]
        if cp.sensitive:
            col["sensitive"] = True
        else:
            for key in ("values", "range", "stats", "null_ratio"):
                if getattr(cp, key) is not None:
                    col[key] = getattr(cp, key)
        columns.append(col)

    payload = {
        "kind": "sql_table",
        "source_id": bundle.source_id,
        "source_name": bundle.source_name,
        "source_type": "mysql",
        "dialect": "mysql",
        "table_name": item.table.name,
        "description": description,
        "description_source": source,
        "description_updated_at": updated_at,
        "row_count": item.profile.row_count,
        "primary_key": item.table.primary_key,
        "foreign_keys": item.table.foreign_keys,
        "columns": columns,
        "sample_rows": item.profile.sample_rows,
        "profiled_at": utc_now_iso(),
    }
    payload["embed_hash"] = embed_hash(build_card_embed_text(payload))
    return payload


def finalize(bundle: ReviewBundle, approvals: dict[str, ApprovedTable]) -> FinalizeResult:
    """Tulis kartu: tabel lama (deskripsi dipertahankan) + tabel baru yang disetujui. Tabel baru tanpa persetujuan
    tidak dibuatkan kartu (label "Butuh deskripsi"). Kartu tabel yang sudah tidak ada / tidak dipilih dihapus."""
    # validasi semua persetujuan dulu, sebelum menulis apa pun (sql-csv §2.4)
    warnings: dict[str, list[str]] = {}
    for item in bundle.items:
        ap = approvals.get(item.table.name)
        if item.needs_description and ap is not None:
            check = validate_description(ap.description, item.table.name)
            if not check.ok:
                raise ValueError(f"{item.table.name}: " + " ".join(check.errors))
            if check.warnings:
                warnings[item.table.name] = check.warnings

    try:
        qi.ensure_collection()
        added = updated = pending = 0
        for item in bundle.items:
            ap = approvals.get(item.table.name)
            if item.needs_description and ap is None:
                pending += 1
                continue
            payload = _build_payload(bundle, item, ap)
            text = build_card_embed_text(payload)
            qi.upsert_card(qi.IndexItem(id=qi.sql_table_id(bundle.source_id, item.table.name),
                                        embed_text=text, payload=payload))
            if item.needs_description:
                added += 1
            else:
                updated += 1

        keep = {i.table.name for i in bundle.items}
        stale = [h.id for h in qi.scroll_kind("sql_table", source_id=bundle.source_id)
                 if h.payload["table_name"] not in keep]
        qi.delete_ids(stale)
    except Exception as e:
        sq.update_ingestion_run(bundle.run_id, "failed", error=type(e).__name__)
        raise

    stats = {"tables_added": added, "tables_updated": updated, "tables_removed": len(stale),
             "tables_pending": pending}
    log.info("Source %s difinalisasi: %s", bundle.source_name, stats)
    status = "partial" if any(i.profile.partial for i in bundle.items) else "success"
    sq.update_ingestion_run(bundle.run_id, status, stats=stats)
    sq.touch_source_ingested(bundle.source_id)
    return FinalizeResult(status=status, stats=stats, warnings=warnings)


# ---- Edit deskripsi / buat ulang draf (sql_table & file_dataset) -> sql-csv §8 ----

def edit_card_description(point_id: str, description: str,
                          column_descriptions: dict[str, str] | None = None) -> DescriptionCheck:
    """Simpan deskripsi baru -> description_source = "manual" -> embed ulang kartu. Validasi gagal -> ValueError."""
    hit = qi.get_hit(point_id)
    if hit is None or hit.payload.get("kind") not in ("sql_table", "file_dataset"):
        raise KeyError("Kartu tidak ditemukan")
    payload = dict(hit.payload)
    name = payload.get("table_name") or payload["dataset_name"]
    check = validate_description(description, name)
    if not check.ok:
        raise ValueError(" ".join(check.errors))
    payload["description"] = description.strip()
    payload["description_source"] = "manual"
    payload["description_updated_at"] = utc_now_iso()
    if column_descriptions is not None:
        cols = []
        for c in payload.get("columns", []):
            c = dict(c)
            d = (column_descriptions.get(c["name"]) or "").strip()
            if d:
                c["description"] = d
            else:
                c.pop("description", None)
            cols.append(c)
        payload["columns"] = cols
    text = build_card_embed_text(payload)
    payload["embed_hash"] = embed_hash(text)
    qi.upsert_card(qi.IndexItem(id=point_id, embed_text=text, payload=payload))
    return check


def redraft_card(point_id: str) -> TableDraft | None:
    """Tombol "Buat ulang draf": hasil hanya saran, tetap harus disetujui lewat edit_card_description."""
    hit = qi.get_hit(point_id)
    if hit is None:
        raise KeyError("Kartu tidak ditemukan")
    p = hit.payload
    cols = [ColumnProfile(name=c["name"], type=c["type"], values=c.get("values"), range=c.get("range"),
                          sensitive=bool(c.get("sensitive"))) for c in p.get("columns", [])]
    is_table = p["kind"] == "sql_table"
    return draft_table("tabel" if is_table else "dataset", p.get("table_name") or p["dataset_name"], cols,
                       p.get("sample_rows", []))


# ---- Glossary (sql-csv §7) ----

def upsert_glossary(term: str, definition: str, related: list[str] | None = None) -> None:
    term, definition = term.strip(), definition.strip()
    if not term or not definition:
        raise ValueError("Istilah dan definisi wajib diisi")
    qi.ensure_collection()
    qi.upsert([qi.IndexItem(
        id=qi.glossary_id(term), embed_text=f"{term}: {definition}",
        payload={"kind": "glossary", "term": term, "definition": definition, "related": related or []})])


def delete_glossary(term: str) -> None:
    qi.delete_ids([qi.glossary_id(term)])


def list_glossary() -> list[dict[str, Any]]:
    return sorted((h.payload for h in qi.scroll_kind("glossary")), key=lambda p: p["term"].lower())
