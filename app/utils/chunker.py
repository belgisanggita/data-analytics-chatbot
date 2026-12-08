"""Tree section + aturan chunking + header konteks -> dokumen §6 Step 5, 7, 11.

Input: daftar blok (Document LangChain; metadata: type, level, rows, page, ocr) hasil ekstraktor.
RecursiveCharacterTextSplitter.from_huggingface_tokenizer dipakai hanya sebagai fallback pemecahan kalimat/paragraf
yang sendirian melebihi budget; aturan lainnya (blok, list item, tabel, overlap, merge) ditulis di sini.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

from app.llm.embedding import count_tokens, get_tokenizer

CHUNK_MAX_TOKENS = 400
CHUNK_OVERLAP_TOKENS = 60
CHUNK_MIN_TOKENS = 100

_PART_PLACEHOLDER = (99, 99)
_ABBREVIATIONS = {"no", "dll", "dsb", "dst", "rp", "dr", "jl", "hlm", "yg", "dg", "tn", "ny", "mis", "sbb", "ttd",
                  "pt", "cv", "tbk", "prof", "ir", "drs", "sdr", "st", "al", "vs", "ed", "no."}
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.?!])\s+(?=[A-Z])")


# ---- util teks ----

def clean_text(s: str) -> str:
    """NFKC, hapus karakter kontrol, non-breaking space -> spasi, rapatkan whitespace."""
    s = unicodedata.normalize("NFKC", s).replace(" ", " ")
    s = "".join(ch for ch in s if ch in "\t\n" or (unicodedata.category(ch) not in ("Cc", "Cf")))
    return re.sub(r"\s+", " ", s).strip()


def _cell(v: Any) -> str:
    return clean_text("" if v is None else str(v)).replace("|", "\\|")


def rows_to_markdown(rows: list[list[Any]]) -> str:
    """Baris pertama = header."""
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [[_cell(c) for c in r] + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(norm[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in norm[1:]]
    return "\n".join(lines)


@lru_cache(maxsize=50_000)
def ntok(text: str) -> int:
    """Jumlah token tanpa special tokens."""
    return len(get_tokenizer()(text, add_special_tokens=False, truncation=False)["input_ids"])


def split_sentences(text: str) -> list[str]:
    """Pisah di akhir kalimat (. ? ! + spasi + huruf kapital), tidak memotong singkatan (No., dll., Rp.)."""
    parts: list[str] = []
    start = 0
    for m in _SENTENCE_BOUNDARY.finditer(text):
        before = text[start:m.start()]
        last_word = before.rsplit(" ", 1)[-1].lower().rstrip(".")
        if last_word in _ABBREVIATIONS:
            continue
        parts.append(before)
        start = m.end()
    parts.append(text[start:])
    return [p for p in parts if p.strip()]


@lru_cache(maxsize=16)
def _word_splitter(limit: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        get_tokenizer(), chunk_size=limit, chunk_overlap=0, separators=[" ", ""])


# ---- tree section ----

@dataclass
class Section:
    id: str
    title: str
    level: int                       # 0 = konten sebelum heading pertama / dokumen tanpa heading
    path: list[str]
    blocks: list[Document] = field(default_factory=list)  # blok isi (tanpa heading)


def build_sections(blocks: list[Document], doc_id: str, doc_title: str) -> list[Section]:
    """Heading membuka section pada level-nya dan menutup section dengan level >= itu."""
    sections: list[Section] = []
    stack: list[Section] = []
    current: Section | None = None

    def new_section(title: str, level: int, path: list[str]) -> Section:
        s = Section(id=f"{doc_id}:s{len(sections) + 1}", title=title, level=level, path=path)
        sections.append(s)
        return s

    for b in blocks:
        if b.metadata["type"] == "heading":
            level = max(1, int(b.metadata.get("level") or 1))
            while stack and stack[-1].level >= level:
                stack.pop()
            current = new_section(b.page_content, level, [s.title for s in stack] + [b.page_content])
            stack.append(current)
        else:
            if current is None:
                current = new_section(doc_title, 0, [doc_title])
            current.blocks.append(b)
    return sections


def list_headings(sections: list[Section], max_level: int = 2) -> list[str]:
    return [s.title for s in sections if 1 <= s.level <= max_level]


# ---- header & chunk ----

def build_header(doc_title: str, section_path: list[str], part: tuple[int, int] | None = None) -> str:
    path = section_path[1:] if section_path and section_path[0] == doc_title else section_path
    header = " > ".join([doc_title, *path])
    if part and part[1] > 1:
        header += f" (bagian {part[0]}/{part[1]})"
    return header


class ChunkRecord(BaseModel):
    chunk_index: int
    section_id: str
    section_path: list[str]
    section_part: list[int]
    page_start: int | None = None
    page_end: int | None = None
    content_type: str = "text"       # text | table
    ocr: bool = False
    token_count: int
    text: str
    header: str                      # ikut di-embed, tidak disimpan di `text`

    @property
    def embed_text(self) -> str:
        return self.header + "\n" + self.text


@dataclass
class _Unit:
    text: str
    tokens: int
    block: int
    page: int | None
    ocr: bool
    kind: str                        # paragraph | list_item | sentence | heading


def _join(units: list[_Unit]) -> str:
    out = units[0].text
    for prev, u in zip(units, units[1:]):
        out += (" " if u.block == prev.block else "\n") + u.text
    return out


def _fits(header: str, text: str) -> bool:
    return count_tokens(header + "\n" + text) <= CHUNK_MAX_TOKENS


def _unit_limit(header_placeholder: str) -> int:
    return CHUNK_MAX_TOKENS - count_tokens(header_placeholder + "\n") - 2


def _make_units(blocks: list[tuple[int, str, str, int | None, bool]], limit: int) -> list[_Unit]:
    """blocks: (block_id, type, text, page, ocr). Blok yang melebihi `limit` dipecah per kalimat, lalu per kata."""
    units: list[_Unit] = []
    for bid, btype, text, page, ocr in blocks:
        kind = "list_item" if btype == "list_item" else ("heading" if btype == "heading" else "paragraph")
        if ntok(text) <= limit:
            units.append(_Unit(text, ntok(text), bid, page, ocr, kind))
            continue
        for sent in split_sentences(text):
            pieces = [sent] if ntok(sent) <= limit else _word_splitter(limit).split_text(sent)
            for p in pieces:
                units.append(_Unit(p, ntok(p), bid, page, ocr, "sentence"))
    return units


def _overlap(cur: list[_Unit]) -> list[_Unit]:
    """Kalimat/item terakhir potongan sebelumnya sampai ~CHUNK_OVERLAP_TOKENS."""
    pieces: list[_Unit] = []
    for u in cur:
        if u.kind == "paragraph":
            pieces += [_Unit(s, ntok(s), u.block, u.page, u.ocr, "sentence") for s in split_sentences(u.text)]
        else:
            pieces.append(u)
    picked: list[_Unit] = []
    total = 0
    for p in reversed(pieces):
        if total + p.tokens > CHUNK_OVERLAP_TOKENS:
            break
        picked.append(p)
        total += p.tokens
    picked.reverse()
    if total >= sum(u.tokens for u in cur):   # overlap = seluruh potongan sebelumnya -> tidak berguna
        return []
    return picked


def _pack(units: list[_Unit], header_whole: str, header_part: str) -> list[list[_Unit]]:
    """Kumpulkan unit berurutan sampai budget; potongan berikutnya diawali overlap."""
    if not units:
        return []
    if _fits(header_whole, _join(units)):
        return [units]
    chunks: list[list[_Unit]] = []
    cur: list[_Unit] = []
    for u in units:
        if not cur or _fits(header_part, _join(cur + [u])):
            cur.append(u)
            continue
        chunks.append(cur)
        start = _overlap(cur) + [u]
        if not _fits(header_part, _join(start)):
            start = [u]
        cur = start
    chunks.append(cur)
    return chunks


def _pages(units_or_pages: list[int | None]) -> tuple[int | None, int | None]:
    pages = [p for p in units_or_pages if p is not None]
    return (min(pages), max(pages)) if pages else (None, None)


# ---- tabel ----

def _table_pieces(rows: list[list[Any]], header: str) -> list[str]:
    """Pecah per baris; baris header diulang di setiap potongan; tanpa overlap."""
    if not rows:
        return []
    head, body = rows[0], rows[1:]
    pieces: list[str] = []
    cur: list[list[Any]] = []

    def fit(rs: list[list[Any]]) -> bool:
        return _fits(header, rows_to_markdown([head] + rs))

    for r in body:
        if cur and not fit(cur + [r]):
            pieces.append(rows_to_markdown([head] + cur))
            cur = []
        cur.append(r)
        while not fit(cur) and len(cur) == 1:      # satu baris terlalu besar: perpendek sel terpanjang
            longest = max(range(len(cur[0])), key=lambda i: len(str(cur[0][i])))
            cell = str(cur[0][longest])
            if len(cell) < 20:
                break
            cur[0] = list(cur[0]); cur[0][longest] = cell[: int(len(cell) * 0.8)]
    if cur or not body:
        pieces.append(rows_to_markdown([head] + cur))
    return pieces


# ---- grouping section kecil ----

def _text_blocks(sec: Section) -> list[Document]:
    return [b for b in sec.blocks if b.metadata["type"] != "table"]


def _content_tokens(sec: Section) -> int:
    return sum(ntok(b.page_content) for b in _text_blocks(sec))


def _group_sections(sections: list[Section], doc_title: str) -> list[list[Section]]:
    groups: list[list[Section]] = []
    i = 0
    while i < len(sections):
        s = sections[i]
        group = [s]
        total = _content_tokens(s)
        if _text_blocks(s) and total < CHUNK_MIN_TOKENS and s.level > 0:
            parent = s.path[:-1] or [doc_title]
            budget = CHUNK_MAX_TOKENS - count_tokens(build_header(doc_title, parent, _PART_PLACEHOLDER) + "\n") - 2
            merged_total = total + ntok(s.title)
            j = i + 1
            while j < len(sections) and total < CHUNK_MIN_TOKENS:
                n = sections[j]
                if n.level == s.level and n.path[:-1] == s.path[:-1] and _text_blocks(n):
                    add = _content_tokens(n) + ntok(n.title) + 1
                    if merged_total + add > budget:
                        break
                    group.append(n)
                    total += _content_tokens(n)
                    merged_total += add
                    j += 1
                else:
                    break
        groups.append(group)
        i += len(group)
    return groups


# ---- entry point ----

def chunk_sections(sections: list[Section], doc_title: str) -> list[ChunkRecord]:
    records: list[ChunkRecord] = []

    def add(**kw: Any) -> None:
        records.append(ChunkRecord(chunk_index=len(records), **kw))

    for group in _group_sections(sections, doc_title):
        first = group[0]
        merged = len(group) > 1
        path = (first.path[:-1] or [doc_title]) if merged else first.path

        blocks: list[tuple[int, str, str, int | None, bool]] = []
        bid = 0
        for sec in group:
            if merged:
                blocks.append((bid, "heading", sec.title, None, False)); bid += 1
            for b in _text_blocks(sec):
                m = b.metadata
                blocks.append((bid, m["type"], b.page_content, m.get("page"), bool(m.get("ocr")))); bid += 1

        h_whole = build_header(doc_title, path)
        h_part = build_header(doc_title, path, _PART_PLACEHOLDER)
        units = _make_units(blocks, _unit_limit(h_part))
        pieces = _pack(units, h_whole, h_part)
        for i, piece in enumerate(pieces, start=1):
            ps, pe = _pages([u.page for u in piece])
            text = _join(piece)
            add(section_id=first.id, section_path=path, section_part=[i, len(pieces)], page_start=ps, page_end=pe,
                content_type="text", ocr=any(u.ocr for u in piece), token_count=ntok(text), text=text,
                header=build_header(doc_title, path, (i, len(pieces))))

        for sec in group:
            k = 0
            for b in sec.blocks:
                if b.metadata["type"] != "table":
                    continue
                k += 1
                rows = b.metadata.get("rows") or []
                t_whole = build_header(doc_title, sec.path)
                t_part = build_header(doc_title, sec.path, _PART_PLACEHOLDER)
                whole = rows_to_markdown(rows)
                texts = [whole] if _fits(t_whole, whole) else _table_pieces(rows, t_part)
                for i, text in enumerate(texts, start=1):
                    add(section_id=f"{sec.id}:t{k}", section_path=sec.path, section_part=[i, len(texts)],
                        page_start=b.metadata.get("page"), page_end=b.metadata.get("page"), content_type="table",
                        ocr=False, token_count=ntok(text), text=text,
                        header=build_header(doc_title, sec.path, (i, len(texts))))
    return records
