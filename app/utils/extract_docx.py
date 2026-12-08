"""Ekstraksi DOCX -> blok (Document) -> dokumen §6 Step 4b."""
from __future__ import annotations

import io
import re
from typing import Iterator

from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from app.utils.chunker import rows_to_markdown

_HEADING_STYLE_RE = re.compile(r"^(?:heading|judul)\s*(\d+)$", re.IGNORECASE)
_LIST_STYLE_RE = re.compile(r"^(?:list|daftar)\b", re.IGNORECASE)


def _block(type_: str, text: str, level: int | None = None, rows: list | None = None) -> Document:
    return Document(page_content=text, metadata={"type": type_, "level": level, "rows": rows, "page": None, "ocr": False})


def _is_list(p: Paragraph) -> bool:
    ppr = p._p.pPr
    if ppr is not None and ppr.numPr is not None:
        return True
    return bool(_LIST_STYLE_RE.match(p.style.name or ""))


def _heading_level(p: Paragraph) -> int | None:
    name = (p.style.name or "").strip()
    m = _HEADING_STYLE_RE.match(name)
    if m:
        return int(m.group(1))
    if name.lower() in ("title", "judul"):
        return 1
    return None


def _table_rows(t: Table) -> list[list[str]]:
    rows = []
    for r in t.rows:
        cells: list[str] = []
        prev = None
        for c in r.cells:
            if c._tc is prev:      # sel yang digabung (merge) muncul berulang
                continue
            prev = c._tc
            cells.append(c.text.replace("\n", " ").strip())
        if any(cells):
            rows.append(cells)
    return rows


class DocxLoader(BaseLoader):
    """Header/footer dan gambar diabaikan; `page = None`."""
    page_count: int | None = None

    def __init__(self, data: bytes):
        self._doc = DocxDocument(io.BytesIO(data))

    @property
    def title(self) -> str | None:
        return (self._doc.core_properties.title or "").strip() or None

    def lazy_load(self) -> Iterator[Document]:
        for child in self._doc.element.body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                p = Paragraph(child, self._doc)
                text = p.text.strip()
                if not text:
                    continue
                level = _heading_level(p)
                if level is not None:
                    yield _block("heading", text, level)
                elif _is_list(p):
                    yield _block("list_item", text)
                else:
                    yield _block("paragraph", text)
            elif tag == "tbl":
                rows = _table_rows(Table(child, self._doc))
                if rows:
                    yield _block("table", rows_to_markdown(rows), rows=rows)
