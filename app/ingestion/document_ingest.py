"""Ingestion dokumen (PDF, DOCX, TXT): dua fase (proses -> simpan & index), versi, hapus, retry -> dokumen §5-§8.

Fase 1 (di memori, belum ada yang disimpan): process_document -> [user review deskripsi]
Fase 2: index_document (MinIO -> chunking -> embedding -> Qdrant) | cancel_document
"""
from __future__ import annotations

import hashlib
import io
import os
import uuid
import zipfile
from typing import Any

import pymupdf
from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict

from app.config.properties_setup import get_settings
from app.index import qdrant_index as qi
from app.infra import sqlite_infra as sq
from app.infra.minio_infra import ensure_buckets, get_minio_client
from app.ingestion.description_drafter import (DocumentDraft, draft_document, validate_description)
from app.utils.chunker import (ChunkRecord, build_header, build_sections, chunk_sections, clean_text,
                               list_headings, rows_to_markdown)
from app.utils.extract_docx import DocxLoader
from app.utils.extract_pdf import PdfLoader
from app.utils.extract_txt import TxtLoader
from app.utils.logger import get_logger
from app.utils.profiler import embed_hash, fits_embedding, utc_now_iso

log = get_logger("document_ingest")

MAX_FILE_MB = 50
MAX_PAGES = 500
OCR_MAJORITY_RATIO = 0.5
ALLOWED_EXTENSIONS = ("pdf", "docx", "txt")
DOC_CATEGORIES = ("SOP", "Kebijakan", "Laporan", "FAQ", "Lainnya")


# ---- error ----

class DuplicateDocumentError(ValueError):
    def __init__(self, existing: dict[str, Any]):
        super().__init__(f"Dokumen ini sudah ada: {existing.get('doc_title')}")
        self.existing = existing


class NameConflictError(ValueError):
    """Nama file + divisi sama, hash beda: UI harus menanyakan update versi atau dokumen baru."""
    def __init__(self, existing: dict[str, Any]):
        super().__init__(f"Dokumen dengan nama file yang sama sudah ada: {existing.get('doc_title')} (v{existing.get('version')})")
        self.existing = existing


class EmptyDocumentError(ValueError):
    pass


# ---- model ----

class DuplicateCheck(BaseModel):
    status: str                      # new | duplicate | name_conflict
    existing: dict[str, Any] | None = None


class ApprovedDescription(BaseModel):
    description: str
    description_source: str          # llm_accepted | llm_edited | manual


class DocumentBundle(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    run_id: str
    trigger: str                     # upload | update
    doc_id: str
    version: int
    file_name: str
    file_type: str
    doc_hash: str
    doc_title: str
    division: str
    doc_category: str
    data: bytes
    headings: list[str]
    page_count: int | None
    ocr_pages: list[int]
    table_count: int
    block_count: int
    section_count: int
    existing: dict[str, Any] | None = None         # kartu versi lama (update)
    draft: DocumentDraft | None = None
    messages: list[str] = []                       # info untuk UI (mis. dokumen hasil scan)
    approved: ApprovedDescription | None = None    # diisi saat index_document dipanggil (untuk retry)

    @property
    def minio_key(self) -> str:
        return f"{self.doc_id}/v{self.version}/original.{self.file_type}"


class IndexResult(BaseModel):
    stats: dict[str, int]
    warnings: list[str] = []


class _Content(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    blocks: list[Any]
    sections: list[Any]
    headings: list[str]
    page_count: int | None
    ocr_pages: list[int]
    table_count: int
    loader_title: str | None


# ---- Step 2: validasi file ----

def validate_file(file_name: str, data: bytes) -> str:
    """Return file_type (pdf | docx | txt). Gagal -> ValueError dengan pesan jelas."""
    ext = os.path.splitext(file_name)[1].lower().lstrip(".")
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Ekstensi harus .pdf, .docx, atau .txt")
    if not data:
        raise ValueError("File kosong")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"Ukuran file melebihi {MAX_FILE_MB} MB")
    if ext == "pdf":
        if not data.startswith(b"%PDF"):
            raise ValueError("File bukan PDF yang valid")
        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception:
            raise ValueError("File PDF korup atau tidak bisa dibuka") from None
        try:
            if doc.needs_pass or doc.is_encrypted:
                raise ValueError("PDF terenkripsi / diproteksi password tidak didukung")
            if doc.page_count > MAX_PAGES:
                raise ValueError(f"Jumlah halaman melebihi {MAX_PAGES}")
        finally:
            doc.close()
    elif ext == "docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                if "word/document.xml" not in z.namelist():
                    raise ValueError("File bukan DOCX yang valid")
        except zipfile.BadZipFile:
            raise ValueError("File bukan DOCX yang valid") from None
    return ext


def _loader(file_type: str, data: bytes):
    return {"pdf": PdfLoader, "docx": DocxLoader, "txt": TxtLoader}[file_type](data)


def default_doc_title(file_name: str, data: bytes) -> str:
    """Judul dari metadata file; fallback nama file tanpa ekstensi."""
    file_type = validate_file(file_name, data)
    title = None
    try:
        if file_type == "pdf":
            doc = pymupdf.open(stream=data, filetype="pdf")
            title = ((doc.metadata or {}).get("title") or "").strip() or None
            doc.close()
        elif file_type == "docx":
            title = _loader("docx", data).title
    except Exception:
        title = None
    return title or os.path.splitext(os.path.basename(file_name))[0]


# ---- Step 3: hash & duplikat ----

def compute_hash(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def check_duplicate(data: bytes, file_name: str, division: str) -> DuplicateCheck:
    doc_hash = compute_hash(data)
    same = qi.scroll(qi.build_filter(must={"kind": "document", "doc_hash": doc_hash}))
    if same:
        return DuplicateCheck(status="duplicate", existing=same[0].payload)
    named = qi.scroll(qi.build_filter(must={"kind": "document", "file_name": file_name, "division": division}))
    if named:
        return DuplicateCheck(status="name_conflict", existing=named[0].payload)
    return DuplicateCheck(status="new")


# ---- Step 4-7: ekstraksi, cleaning, validasi isi, tree ----

def _clean_blocks(blocks: list[Document]) -> list[Document]:
    out: list[Document] = []
    for b in blocks:
        m = dict(b.metadata)
        if m["type"] == "table":
            rows = [[clean_text("" if c is None else str(c)) for c in r] for r in (m.get("rows") or [])]
            rows = [r for r in rows if any(r)]
            if not rows:
                continue
            m["rows"] = rows
            out.append(Document(page_content=rows_to_markdown(rows), metadata=m))
        else:
            text = clean_text(b.page_content)
            if text:
                out.append(Document(page_content=text, metadata=m))
    return out


def _build_content(file_type: str, data: bytes, doc_id: str, doc_title: str) -> _Content:
    loader = _loader(file_type, data)
    blocks = _clean_blocks(list(loader.lazy_load()))
    if not any(b.page_content.strip() for b in blocks):
        raise EmptyDocumentError("Dokumen tidak berisi teks yang bisa dibaca")
    sections = build_sections(blocks, doc_id, doc_title)
    return _Content(
        blocks=blocks, sections=sections, headings=list_headings(sections),
        page_count=getattr(loader, "page_count", None) if file_type == "pdf" else None,
        ocr_pages=list(getattr(loader, "ocr_pages", [])), table_count=sum(b.metadata["type"] == "table" for b in blocks),
        loader_title=getattr(loader, "title", None))


def _text_head(blocks: list[Document]) -> str:
    return "\n".join(b.page_content for b in blocks)


# ---- Fase 1 ----

def process_document(data: bytes, file_name: str, division: str, doc_category: str, doc_title: str | None = None,
                     update_existing: bool | None = None) -> DocumentBundle:
    """Validasi -> hash/duplikat -> ekstraksi -> cleaning -> tree -> draf deskripsi (LLM). Belum ada yang disimpan.

    Hash sama -> DuplicateDocumentError. Nama+divisi sama dengan hash beda -> NameConflictError kecuali
    `update_existing` diberikan (True = update versi, False = dokumen baru).
    """
    file_name = os.path.basename(file_name)
    file_type = validate_file(file_name, data)
    division = division.strip()
    if not division:
        raise ValueError("Divisi wajib diisi")
    if doc_category not in DOC_CATEGORIES:
        raise ValueError("Kategori tidak valid")

    dup = check_duplicate(data, file_name, division)
    if dup.status == "duplicate":
        raise DuplicateDocumentError(dup.existing or {})
    existing = None
    if dup.status == "name_conflict":
        if update_existing is None:
            raise NameConflictError(dup.existing or {})
        existing = dup.existing if update_existing else None

    doc_id = existing["doc_id"] if existing else str(uuid.uuid4())
    version = existing["version"] + 1 if existing else 1
    trigger = "update" if existing else "upload"
    title = (doc_title or "").strip() or (existing or {}).get("doc_title") or default_doc_title(file_name, data)

    run_id = sq.start_doc_run(doc_id, version, file_name, trigger)
    log.info("Dokumen diproses: %s (%s, %d byte, %s v%d)", file_name, file_type, len(data), trigger, version)
    try:
        content = _build_content(file_type, data, doc_id, title)
        messages = []
        if content.page_count and len(content.ocr_pages) / content.page_count > OCR_MAJORITY_RATIO:
            messages.append("Sebagian besar dokumen hasil scan; akurasi teks mungkin lebih rendah.")
        draft = draft_document(title, file_name, doc_category, content.headings, _text_head(content.blocks))
    except Exception as e:
        log.warning("Pemrosesan dokumen %s gagal: %s", file_name, type(e).__name__, exc_info=True)
        sq.update_doc_run(run_id, "failed", error=str(e) if isinstance(e, EmptyDocumentError) else type(e).__name__)
        raise
    log.info("Dokumen %s siap direview: %d blok, %d seksi, %d tabel", file_name, len(content.blocks),
             len(content.sections), content.table_count)
    sq.update_doc_run(run_id, "awaiting_description")
    return DocumentBundle(
        run_id=run_id, trigger=trigger, doc_id=doc_id, version=version, file_name=file_name, file_type=file_type,
        doc_hash=compute_hash(data), doc_title=title, division=division, doc_category=doc_category, data=data,
        headings=content.headings, page_count=content.page_count, ocr_pages=content.ocr_pages,
        table_count=content.table_count, block_count=len(content.blocks), section_count=len(content.sections),
        existing=existing, draft=draft, messages=messages)


def cancel_document(bundle: DocumentBundle) -> None:
    """Batal / meninggalkan halaman: MinIO & Qdrant tidak disentuh."""
    log.info("Dokumen dibatalkan: %s", bundle.file_name)
    sq.update_doc_run(bundle.run_id, "cancelled")


# ---- teks kartu (dokumen §6 Step 12) ----

def build_document_card_text(payload: dict[str, Any]) -> str:
    """Judul + deskripsi + daftar heading. Deskripsi tidak dipotong; heading dipangkas dari belakang."""
    head = f"[Dokumen] {payload['doc_title']} ({payload['doc_category']}, divisi {payload['division']})"
    desc = f"Deskripsi: {payload['description']}"
    headings = list(payload.get("headings", []))

    def compose(hs: list[str]) -> str:
        return "\n".join([head, desc] + ([f"Isi: {'; '.join(hs)}"] if hs else []))

    text = compose(headings)
    while not fits_embedding(text) and headings:
        headings.pop()
        text = compose(headings)
    if not fits_embedding(text):
        raise ValueError("Deskripsi terlalu panjang untuk batas token model embedding")
    return text


# ---- Fase 2 ----

def _chunk_payload(bundle_like: dict[str, Any], rec: ChunkRecord) -> dict[str, Any]:
    return {
        "kind": "doc_chunk",
        "doc_id": bundle_like["doc_id"], "version": bundle_like["version"],
        "file_name": bundle_like["file_name"], "file_type": bundle_like["file_type"],
        "doc_title": bundle_like["doc_title"], "division": bundle_like["division"],
        "doc_category": bundle_like["doc_category"],
        "chunk_index": rec.chunk_index, "section_id": rec.section_id, "section_path": rec.section_path,
        "section_part": rec.section_part, "page_start": rec.page_start, "page_end": rec.page_end,
        "content_type": rec.content_type, "ocr": rec.ocr, "token_count": rec.token_count, "text": rec.text,
        "embed_model": get_settings().EMBEDDING_MODEL,
    }


def _index_core(bundle: DocumentBundle, content: _Content, approved: ApprovedDescription, run_id: str) -> IndexResult:
    s = get_settings()
    uploaded_at = utc_now_iso()
    try:
        qi.ensure_collection()
        ensure_buckets()
        data = bundle.data
        get_minio_client().put_object(s.MINIO_BUCKET_DOCUMENTS, bundle.minio_key, io.BytesIO(data),
                                         length=len(data), content_type="application/octet-stream")

        records = chunk_sections(content.sections, bundle.doc_title)
        meta = bundle.model_dump(include={"doc_id", "version", "file_name", "file_type", "doc_title", "division",
                                          "doc_category"})
        qi.upsert([qi.IndexItem(id=qi.chunk_id(bundle.doc_id, bundle.version, r.chunk_index),
                                embed_text=r.embed_text, payload=_chunk_payload(meta, r)) for r in records])

        card: dict[str, Any] = {
            "kind": "document", "doc_id": bundle.doc_id, "version": bundle.version, "doc_hash": bundle.doc_hash,
            "file_name": bundle.file_name, "file_type": bundle.file_type,
            "minio_path": f"{s.MINIO_BUCKET_DOCUMENTS}/{bundle.minio_key}",
            "doc_title": bundle.doc_title, "division": bundle.division, "doc_category": bundle.doc_category,
            "description": approved.description.strip(), "description_source": approved.description_source,
            "description_updated_at": uploaded_at, "headings": content.headings, "page_count": content.page_count,
            "ocr_pages": content.ocr_pages, "chunk_count": len(records), "uploaded_at": uploaded_at,
            "embed_model": s.EMBEDDING_MODEL,
        }
        text = build_document_card_text(card)
        card["embed_hash"] = embed_hash(text)
        # kartu ditulis SETELAH chunk, agar tidak pernah menunjuk chunk yang belum ada
        qi.upsert_card(qi.IndexItem(id=qi.document_id(bundle.doc_id), embed_text=text, payload=card))

        qi.delete_by_filter(qi.build_filter(must={"kind": "doc_chunk", "doc_id": bundle.doc_id},
                                            must_not={"version": bundle.version}))
    except Exception as e:
        try:   # Fase 2 gagal: hapus chunk versi ini; kartu tidak ditulis; versi lama tidak tersentuh
            qi.delete_by_filter(qi.build_filter(must={"kind": "doc_chunk", "doc_id": bundle.doc_id,
                                                      "version": bundle.version}))
        except Exception:
            log.warning("Pembersihan chunk setelah kegagalan juga gagal")
        log.warning("Indexing dokumen %s gagal: %s", bundle.file_name, type(e).__name__, exc_info=True)
        sq.update_doc_run(run_id, "failed", error=type(e).__name__)
        raise

    stats = {"pages": content.page_count or 0, "ocr_pages": len(content.ocr_pages), "blocks": len(content.blocks),
             "sections": len(content.sections), "chunks": len(records), "tables": content.table_count}
    sq.update_doc_run(run_id, "success", stats=stats)
    log.info("Dokumen %s terindeks: %s", bundle.file_name, stats)
    return IndexResult(stats=stats)


def index_document(bundle: DocumentBundle, description: str, description_source: str) -> IndexResult:
    """Fase 2: simpan original ke MinIO -> chunking -> embedding -> upsert chunk -> upsert kartu -> hapus chunk lama."""
    check = validate_description(description, bundle.doc_title, bundle.file_name)
    if not check.ok:
        raise ValueError(" ".join(check.errors))
    approved = ApprovedDescription(description=description, description_source=description_source)
    bundle.approved = approved
    sq.update_doc_run(bundle.run_id, "running")
    try:
        content = _build_content(bundle.file_type, bundle.data, bundle.doc_id, bundle.doc_title)
    except Exception as e:
        sq.update_doc_run(bundle.run_id, "failed", error=type(e).__name__)
        raise
    result = _index_core(bundle, content, approved, bundle.run_id)
    result.warnings = check.warnings
    return result


def retry_document(bundle: DocumentBundle) -> IndexResult:
    """Ulangi dari Step 4 memakai original di MinIO + deskripsi yang sudah disetujui (tanpa review ulang)."""
    if bundle.approved is None:
        raise ValueError("Belum ada deskripsi yang disetujui untuk dokumen ini")
    s = get_settings()
    resp = get_minio_client().get_object(s.MINIO_BUCKET_DOCUMENTS, bundle.minio_key)
    try:
        data = resp.read()
    finally:
        resp.close(); resp.release_conn()
    run_id = sq.start_doc_run(bundle.doc_id, bundle.version, bundle.file_name, "retry")
    try:
        content = _build_content(bundle.file_type, data, bundle.doc_id, bundle.doc_title)
    except Exception as e:
        sq.update_doc_run(run_id, "failed", error=type(e).__name__)
        raise
    return _index_core(bundle.model_copy(update={"data": data}), content, bundle.approved, run_id)


# ---- Hapus ----

def delete_document(doc_id: str) -> None:
    """Hapus kartu + semua chunk di Qdrant dan prefix documents/{doc_id}/ di MinIO."""
    log.info("Hapus dokumen: %s", doc_id)
    qi.delete_by_filter(qi.build_filter(must={"doc_id": doc_id}))
    qi.delete_ids([qi.document_id(doc_id)])
    client = get_minio_client()
    bucket = get_settings().MINIO_BUCKET_DOCUMENTS
    objects = list(client.list_objects(bucket, prefix=f"{doc_id}/", recursive=True))
    for o in objects:
        client.remove_object(bucket, o.object_name)
    log.info("Dokumen %s dihapus (%d objek MinIO)", doc_id, len(objects))


# ---- Edit metadata (§8) ----

def _chunk_hits(doc_id: str):
    return qi.scroll(qi.build_filter(must={"kind": "doc_chunk", "doc_id": doc_id}))


def edit_document_metadata(doc_id: str, description: str | None = None, doc_category: str | None = None,
                           division: str | None = None, doc_title: str | None = None) -> list[str]:
    """description -> embed ulang kartu; category/division -> set_payload kartu + chunk, embed ulang kartu;
    title -> set_payload + embed ulang kartu dan semua chunk. Return peringatan validasi."""
    card_id = qi.document_id(doc_id)
    hit = qi.get_hit(card_id)
    if hit is None:
        raise KeyError("Dokumen tidak ditemukan")
    card = dict(hit.payload)
    old_title = card["doc_title"]
    warnings: list[str] = []

    if doc_category is not None:
        if doc_category not in DOC_CATEGORIES:
            raise ValueError("Kategori tidak valid")
        card["doc_category"] = doc_category
    if division is not None:
        if not division.strip():
            raise ValueError("Divisi wajib diisi")
        card["division"] = division.strip()
    if doc_title is not None:
        if not doc_title.strip():
            raise ValueError("Judul wajib diisi")
        card["doc_title"] = doc_title.strip()
    if description is not None:
        check = validate_description(description, card["doc_title"], card["file_name"])
        if not check.ok:
            raise ValueError(" ".join(check.errors))
        warnings = check.warnings
        card["description"] = description.strip()
        card["description_source"] = "manual"
        card["description_updated_at"] = utc_now_iso()

    text = build_document_card_text(card)
    card["embed_hash"] = embed_hash(text)

    if doc_title is not None and card["doc_title"] != old_title:
        items = []
        for ch in _chunk_hits(doc_id):
            p = dict(ch.payload)
            p["doc_title"] = card["doc_title"]
            if p["section_path"] == [old_title]:
                p["section_path"] = [card["doc_title"]]
            if doc_category is not None:
                p["doc_category"] = card["doc_category"]
            if division is not None:
                p["division"] = card["division"]
            header = build_header(p["doc_title"], p["section_path"], tuple(p["section_part"]))
            items.append(qi.IndexItem(id=ch.id, embed_text=header + "\n" + p["text"], payload=p))
        qi.upsert(items)
    elif doc_category is not None or division is not None:
        upd = {k: card[k] for k, v in (("doc_category", doc_category), ("division", division)) if v is not None}
        qi.set_payload_by_filter(qi.build_filter(must={"kind": "doc_chunk", "doc_id": doc_id}), upd)

    qi.upsert_card(qi.IndexItem(id=card_id, embed_text=text, payload=card))
    return warnings


def redraft_document(doc_id: str) -> DocumentDraft | None:
    """Tombol "Buat ulang draf": ekstrak ulang dari original di MinIO; hasil hanya saran."""
    hit = qi.get_hit(qi.document_id(doc_id))
    if hit is None:
        raise KeyError("Dokumen tidak ditemukan")
    card = hit.payload
    s = get_settings()
    resp = get_minio_client().get_object(s.MINIO_BUCKET_DOCUMENTS, card["minio_path"].split("/", 1)[1])
    try:
        data = resp.read()
    finally:
        resp.close(); resp.release_conn()
    content = _build_content(card["file_type"], data, doc_id, card["doc_title"])
    return draft_document(card["doc_title"], card["file_name"], card["doc_category"], card["headings"],
                          _text_head(content.blocks))


# ---- Ganti embedding model (§7) ----

def stale_document_ids() -> list[str]:
    """Dokumen yang kartu atau chunk-nya belum memakai EMBEDDING_MODEL saat ini."""
    model = get_settings().EMBEDDING_MODEL
    stale = {h.payload["doc_id"] for h in qi.scroll_kind("document") if h.payload.get("embed_model") != model}
    stale |= {h.payload["doc_id"] for h in qi.scroll_kind("doc_chunk") if h.payload.get("embed_model") != model}
    return sorted(stale)


def reembed_document(doc_id: str) -> int:
    """Embed ulang kartu + semua chunk dari payload tersimpan (header dibangun ulang). Return jumlah point."""
    model = get_settings().EMBEDDING_MODEL
    hit = qi.get_hit(qi.document_id(doc_id))
    if hit is None:
        raise KeyError("Dokumen tidak ditemukan")
    card = dict(hit.payload)
    run_id = sq.start_doc_run(doc_id, card["version"], card["file_name"], "reembed")
    try:
        items = []
        for ch in _chunk_hits(doc_id):
            p = dict(ch.payload, embed_model=model)
            header = build_header(p["doc_title"], p["section_path"], tuple(p["section_part"]))
            items.append(qi.IndexItem(id=ch.id, embed_text=header + "\n" + p["text"], payload=p))
        qi.upsert(items)
        text = build_document_card_text(card)
        card.update(embed_model=model, embed_hash=embed_hash(text))
        qi.upsert([qi.IndexItem(id=qi.document_id(doc_id), embed_text=text, payload=card)])
    except Exception as e:
        sq.update_doc_run(run_id, "failed", error=type(e).__name__)
        raise
    sq.update_doc_run(run_id, "success", stats={"chunks": len(items)})
    return len(items) + 1
