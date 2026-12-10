"""Draf deskripsi tabel/dataset/dokumen oleh LLM + validasi deskripsi -> sql-csv §2.3-§2.5, dokumen §2.3-§2.5."""
from __future__ import annotations

import json
import re

from pydantic import BaseModel

from app.llm.chat_llm import LLMRateLimitError, StructuredOutputError, invoke_structured
from app.llm.embedding import get_tokenizer
from app.prompts.description_prompt import DOCUMENT_DRAFT_PROMPT, TABLE_DRAFT_PROMPT
from app.utils.logger import get_logger
from app.utils.profiler import ColumnProfile

log = get_logger("description_drafter")

DESC_INPUT_TOKENS = 1500
MIN_DESCRIPTION_WORDS = 20

DESCRIPTION_SOURCES = ("llm_accepted", "llm_edited", "manual")


class ColumnDraft(BaseModel):
    name: str
    description: str


class TableDraft(BaseModel):
    description: str
    columns: list[ColumnDraft]


class DocumentDraft(BaseModel):
    description: str


# ---- draf ----

def _render_columns(columns: list[ColumnProfile], comments: dict[str, str] | None) -> str:
    lines = []
    for c in columns:
        line = f"- {c.name} ({c.type})"
        if c.sensitive:
            line += " [sensitif: nilai tidak ditampilkan]"
        else:
            if c.values:
                line += " | nilai: " + ", ".join(c.values.keys())
            if c.range:
                line += f" | rentang: {c.range[0]} s/d {c.range[1]}"
        if comments and comments.get(c.name):
            line += f" | komentar: {comments[c.name]}"
        lines.append(line)
    return "\n".join(lines)


def draft_table(kind_label: str, name: str, columns: list[ColumnProfile], sample_rows: list[dict],
                table_comment: str | None = None, comments: dict[str, str] | None = None) -> TableDraft | None:
    """`kind_label`: "tabel" | "dataset". Gagal -> None (form deskripsi ditampilkan kosong)."""
    sample_text = "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in sample_rows) or "(tidak ada)"
    variables = {
        "kind_label": kind_label,
        "name": name + (f" (komentar: {table_comment})" if table_comment else ""),
        "columns_text": _render_columns(columns, comments),
        "sample_text": sample_text,
    }
    try:
        return invoke_structured(TABLE_DRAFT_PROMPT, variables, TableDraft)
    except (StructuredOutputError, LLMRateLimitError):
        log.warning("Draf deskripsi gagal untuk %s", name)
        return None


def truncate_to_tokens(text: str, max_tokens: int = DESC_INPUT_TOKENS) -> str:
    tok = get_tokenizer()
    ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
    return text if len(ids) <= max_tokens else tok.decode(ids[:max_tokens])


def draft_document(doc_title: str, file_name: str, doc_category: str, headings: list[str],
                   text: str) -> DocumentDraft | None:
    """Input: judul, nama file, kategori, heading level 1-2, DESC_INPUT_TOKENS token pertama. Gagal -> None."""
    variables = {
        "doc_title": doc_title,
        "file_name": file_name,
        "doc_category": doc_category,
        "headings": "\n".join(f"- {h}" for h in headings) or "(tidak ada heading)",
        "text_head": truncate_to_tokens(text),
    }
    try:
        return invoke_structured(DOCUMENT_DRAFT_PROMPT, variables, DocumentDraft)
    except (StructuredOutputError, LLMRateLimitError):
        log.warning("Draf deskripsi dokumen gagal: %s", file_name)
        return None


# ---- validasi (sql-csv §2.4, dokumen §2.4) ----

class DescriptionCheck(BaseModel):
    errors: list[str] = []    # memblokir penyimpanan
    warnings: list[str] = []  # hanya peringatan

    @property
    def ok(self) -> bool:
        return not self.errors


_METRIC_RE = re.compile(r"\d\s*%|\d{1,3}(?:[.,]\d{3})+")


def _norm(s: str) -> str:
    return re.sub(r"[\s_\-]+", " ", s.strip().casefold())


def validate_description(description: str, name: str, file_name: str | None = None) -> DescriptionCheck:
    """`name`: nama tabel/dataset atau judul dokumen; `file_name`: nama file (dokumen / dataset file)."""
    check = DescriptionCheck()
    text = (description or "").strip()
    if not text:
        check.errors.append("Deskripsi tidak boleh kosong.")
        return check
    if len(text.split()) < MIN_DESCRIPTION_WORDS:
        check.errors.append(f"Deskripsi minimal {MIN_DESCRIPTION_WORDS} kata.")
    forbidden = {_norm(name)}
    if file_name:
        forbidden |= {_norm(file_name), _norm(file_name.rsplit(".", 1)[0])}
    if _norm(text) in forbidden:
        check.errors.append("Deskripsi tidak boleh sama dengan nama tabel/file atau judul.")
    if _METRIC_RE.search(text):
        check.warnings.append("Deskripsi mengandung angka metrik; sebaiknya jelaskan makna data, bukan angkanya.")
    return check


def resolve_description_source(draft_text: str | None, final_text: str) -> str:
    """llm_accepted = draf disetujui tanpa perubahan; llm_edited = draf diedit; manual = tanpa draf."""
    if draft_text is None:
        return "manual"
    return "llm_accepted" if draft_text.strip() == final_text.strip() else "llm_edited"
