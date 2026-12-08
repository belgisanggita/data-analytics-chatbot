"""Ekstraksi TXT -> blok (Document) -> dokumen §6 Step 4c."""
from __future__ import annotations

import re
from typing import Iterator

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

_LIST_RE = re.compile(r"^\s*(?:\d+[.)]|[a-zA-Z][.)]|[-•*])\s+\S")
_NUM_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+\S")
_BAB_RE = re.compile(r"^\s*BAB\s+[IVXLC\d]+\b", re.IGNORECASE)
_MAX_HEADING_WORDS = 12
_MAX_CAPS_WORDS = 8


def decode_text(data: bytes) -> str:
    """utf-8 -> utf-8-sig -> cp1252; newline dinormalisasi ke \\n."""
    for enc in ("utf-8", "utf-8-sig", "cp1252"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = data.decode("cp1252", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _block(type_: str, text: str, level: int | None = None) -> Document:
    return Document(page_content=text, metadata={"type": type_, "level": level, "rows": None, "page": None, "ocr": False})


def _heading_level(line: str, standalone: bool, followed_by_blank: bool) -> int | None:
    s = line.strip()
    m = re.match(r"^(#{1,6})\s+(.+)$", s)
    if m:
        return len(m.group(1))
    words = len(s.split())
    if words > _MAX_HEADING_WORDS:
        return None
    if _BAB_RE.match(s):
        return 1
    if standalone and not s.endswith((".", ";", ",", ":")):
        m = _NUM_HEADING_RE.match(s)
        if m:
            return m.group(1).count(".") + 1
    letters = [c for c in s if c.isalpha()]
    if followed_by_blank and len(letters) >= 3 and s == s.upper() and words <= _MAX_CAPS_WORDS:
        return 1
    return None


class TxtLoader(BaseLoader):
    title: str | None = None
    page_count: int | None = None

    def __init__(self, data: bytes):
        self._data = data

    def lazy_load(self) -> Iterator[Document]:
        lines = decode_text(self._data).split("\n")
        n = len(lines)
        para: list[str] = []

        def flush() -> Iterator[Document]:
            if para:
                yield _block("paragraph", " ".join(p.strip() for p in para))
                para.clear()

        for i, line in enumerate(lines):
            if not line.strip():
                yield from flush()
                continue
            prev_blank = i == 0 or not lines[i - 1].strip()
            next_blank = i == n - 1 or not lines[i + 1].strip()
            level = _heading_level(line, prev_blank and next_blank, next_blank)
            if level is not None:
                yield from flush()
                text = re.sub(r"^#{1,6}\s+", "", line.strip())
                yield _block("heading", text, level)
            elif _LIST_RE.match(line):
                yield from flush()
                yield _block("list_item", line.strip())
            else:
                para.append(line)
        yield from flush()
