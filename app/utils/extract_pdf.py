"""Ekstraksi PDF (PyMuPDF) + OCR Tesseract -> blok (Document) -> dokumen §6 Step 4a."""
from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterator

import pymupdf
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from app.config.properties_setup import get_settings
from app.utils.chunker import rows_to_markdown
from app.utils.logger import get_logger

log = get_logger("extract_pdf")

OCR_MIN_CHARS = 50
OCR_LANG = "ind+eng"
OCR_DPI = 300
HEADER_FOOTER_ZONE = 0.08
HEADER_FOOTER_MIN_RATIO = 0.5
HEADING_FONT_RATIO = 1.15
HEADING_MAX_WORDS = 12

_LIST_RE = re.compile(r"^\s*(?:\d+[.)]|[a-zA-Z][.)]|[-•●▪◦*])\s+\S")
_NUM_DEPTH_RE = re.compile(r"^\s*(\d+(?:\.\d+)+)\.?\s+\S")
_BAB_RE = re.compile(r"^\s*BAB\s+[IVXLC\d]+\b", re.IGNORECASE)
_PAGE_NUMBER_RES = (
    re.compile(r"^\s*[-–—]?\s*\d{1,4}\s*[-–—]?\s*$"),
    re.compile(r"^\s*(?:halaman|hal\.?|page)\s*\d+(?:\s*(?:dari|of|/)\s*\d+)?\s*$", re.IGNORECASE),
)


class OcrUnavailableError(RuntimeError):
    """Tesseract (atau data bahasa) tidak ditemukan."""


@dataclass
class _Line:
    text: str
    size: float
    bold: bool
    y0: float
    y1: float
    x0: float
    block: int


@dataclass
class _Table:
    y0: float
    rows: list[list[str]]


@dataclass
class _Page:
    number: int
    height: float
    lines: list[_Line]
    tables: list[_Table]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().casefold()


def _block(type_: str, text: str, page: int, level: int | None = None, rows: list | None = None,
           ocr: bool = False) -> Document:
    return Document(page_content=text, metadata={"type": type_, "level": level, "rows": rows, "page": page, "ocr": ocr})


def _join_lines(prev: str, nxt: str) -> str:
    if prev.endswith("-") and nxt[:1].islower():
        return prev[:-1] + nxt          # "transak-" + "si" -> "transaksi"
    return prev + " " + nxt


def _extract_lines(page: Any, table_boxes: list[Any]) -> list[_Line]:
    lines: list[_Line] = []
    for b in page.get_text("dict", sort=True)["blocks"]:
        if b.get("type") != 0:
            continue
        for ln in b["lines"]:
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            x0, y0, x1, y1 = ln["bbox"]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if any(t.x0 <= cx <= t.x1 and t.y0 <= cy <= t.y1 for t in table_boxes):
                continue
            text = "".join(s["text"] for s in ln["spans"]).strip()
            weights = Counter()
            bold_chars = 0
            for s in spans:
                n = len(s["text"].strip())
                weights[round(s["size"] * 2) / 2] += n
                if (s["flags"] & 16) or "bold" in s["font"].lower():
                    bold_chars += n
            total = sum(weights.values())
            lines.append(_Line(text=text, size=weights.most_common(1)[0][0], bold=bold_chars > total / 2,
                               y0=y0, y1=y1, x0=x0, block=b["number"]))
    return lines


class PdfLoader(BaseLoader):
    def __init__(self, data: bytes):
        self._data = data
        self.page_count = 0
        self.ocr_pages: list[int] = []
        self.table_count = 0
        self.title: str | None = None

    def lazy_load(self) -> Iterator[Document]:
        yield from self._extract()

    # ---- OCR ----
    def _ocr_blocks(self, page: Any, number: int) -> list[Document]:
        s = get_settings()
        if s.TESSDATA_PREFIX:
            os.environ["TESSDATA_PREFIX"] = s.TESSDATA_PREFIX
        try:
            tp = page.get_textpage_ocr(language=OCR_LANG, dpi=OCR_DPI, full=True)
        except Exception as e:
            raise OcrUnavailableError(
                "OCR membutuhkan Tesseract terpasang beserta data bahasa 'ind' dan 'eng'. "
                "Pasang Tesseract atau isi TESSDATA_PREFIX di config/properties.env. "
                f"({type(e).__name__})") from None
        blocks = sorted(page.get_text("blocks", textpage=tp), key=lambda b: (round(b[1]), b[0]))
        out = []
        for b in blocks:
            text = " ".join(str(b[4]).split())
            if text:
                out.append(_block("paragraph", text, number, ocr=True))
        return out

    # ---- ekstraksi utama ----
    def _extract(self) -> Iterator[Document]:
        doc = pymupdf.open(stream=self._data, filetype="pdf")
        self.page_count = doc.page_count
        self.title = ((doc.metadata or {}).get("title") or "").strip() or None
        toc: dict[int, list[tuple[int, str]]] = {}
        for lvl, title, pg in doc.get_toc():
            toc.setdefault(pg, []).append((max(1, lvl), _norm(title)))

        pages: list[_Page] = []
        ocr_blocks: dict[int, list[Document]] = {}
        for i, page in enumerate(doc, start=1):
            if len(page.get_text().strip()) < OCR_MIN_CHARS and page.get_images():
                self.ocr_pages.append(i)
                ocr_blocks[i] = self._ocr_blocks(page, i)
                pages.append(_Page(i, page.rect.height, [], []))
                continue
            tables: list[_Table] = []
            boxes: list[Any] = []
            try:
                for t in page.find_tables().tables:
                    rows = [[("" if c is None else str(c)) for c in r] for r in t.extract()]
                    rows = [r for r in rows if any(c.strip() for c in r)]
                    if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
                        boxes.append(pymupdf.Rect(t.bbox))
                        tables.append(_Table(y0=t.bbox[1], rows=rows))
            except Exception as e:
                log.warning("find_tables gagal pada halaman %d: %s", i, type(e).__name__)
            pages.append(_Page(i, page.rect.height, _extract_lines(page, boxes), tables))
        doc.close()
        self.table_count = sum(len(p.tables) for p in pages)

        self._drop_headers_footers(pages)
        body = self._body_size(pages)
        heading_sizes = self._heading_sizes(pages, body)

        for p in pages:
            if p.number in ocr_blocks:
                yield from ocr_blocks[p.number]
            else:
                yield from self._page_blocks(p, body, heading_sizes, toc.get(p.number) if toc else None, bool(toc))

    # ---- header / footer ----
    def _drop_headers_footers(self, pages: list[_Page]) -> None:
        def in_zone(p: _Page, ln: _Line) -> bool:
            cy = (ln.y0 + ln.y1) / 2
            return cy < HEADER_FOOTER_ZONE * p.height or cy > (1 - HEADER_FOOTER_ZONE) * p.height

        counts: Counter[str] = Counter()
        for p in pages:
            counts.update({_norm(ln.text) for ln in p.lines if in_zone(p, ln)})
        repeated = set()
        if self.page_count >= 2:
            repeated = {k for k, c in counts.items() if c / self.page_count >= HEADER_FOOTER_MIN_RATIO}
        for p in pages:
            p.lines = [ln for ln in p.lines
                       if not (in_zone(p, ln) and (_norm(ln.text) in repeated
                                                   or any(r.match(ln.text) for r in _PAGE_NUMBER_RES)))]

    # ---- font ----
    @staticmethod
    def _body_size(pages: list[_Page]) -> float:
        c: Counter[float] = Counter()
        for p in pages:
            for ln in p.lines:
                c[ln.size] += len(ln.text)
        return c.most_common(1)[0][0] if c else 0.0

    @staticmethod
    def _heading_sizes(pages: list[_Page], body: float) -> list[float]:
        sizes = {ln.size for p in pages for ln in p.lines
                 if body and ln.size >= HEADING_FONT_RATIO * body and len(ln.text.split()) <= HEADING_MAX_WORDS}
        return sorted(sizes, reverse=True)

    def _heading_level(self, ln: _Line, body: float, heading_sizes: list[float],
                       toc_entries: list[tuple[int, str]] | None, has_toc: bool) -> int | None:
        text = ln.text.strip()
        if has_toc:                       # outline PDF dipakai sebagai satu-satunya sumber heading
            n = _norm(text)
            for lvl, title in toc_entries or []:
                if n and (n == title or (len(n) >= 5 and title.startswith(n))):
                    return lvl
            return None
        words = len(text.split())
        if words == 0 or words > HEADING_MAX_WORDS or re.fullmatch(r"[\d\W]+", text):
            return None
        ends_sentence = text.endswith(".")
        big = bool(body) and ln.size >= HEADING_FONT_RATIO * body
        boldish = ln.bold and not ends_sentence
        m = _NUM_DEPTH_RE.match(text)
        strengthened = (bool(_BAB_RE.match(text)) or bool(m)) and not ends_sentence
        if not (big or boldish or strengthened):
            return None
        if m:
            return m.group(1).count(".") + 1
        if _BAB_RE.match(text):
            return 1
        if big and ln.size in heading_sizes:
            return heading_sizes.index(ln.size) + 1
        return len(heading_sizes) + 1

    # ---- klasifikasi blok per halaman ----
    def _page_blocks(self, p: _Page, body: float, heading_sizes: list[float],
                     toc_entries: list[tuple[int, str]] | None, has_toc: bool) -> Iterator[Document]:
        items: list[Any] = sorted([*p.lines, *p.tables], key=lambda x: x.y0)
        cur_type: str | None = None
        cur_text = ""
        cur_level: int | None = None
        cur_block = -1

        def flush() -> Iterator[Document]:
            nonlocal cur_type, cur_text, cur_level
            if cur_type and cur_text.strip():
                yield _block(cur_type, cur_text.strip(), p.number, level=cur_level)
            cur_type, cur_text, cur_level = None, "", None

        for it in items:
            if isinstance(it, _Table):
                yield from flush()
                yield _block("table", rows_to_markdown(it.rows), p.number, rows=it.rows)
                continue
            text = it.text.strip()
            level = self._heading_level(it, body, heading_sizes, toc_entries, has_toc)
            if level is not None:
                if cur_type == "heading" and cur_level == level and cur_block == it.block:
                    cur_text = _join_lines(cur_text, text)
                else:
                    yield from flush()
                    cur_type, cur_text, cur_level = "heading", text, level
            elif _LIST_RE.match(text):
                yield from flush()
                cur_type, cur_text = "list_item", text
            elif cur_type in ("paragraph", "list_item") and cur_block == it.block:
                cur_text = _join_lines(cur_text, text)
            else:
                yield from flush()
                cur_type, cur_text = "paragraph", text
            cur_block = it.block
        yield from flush()
