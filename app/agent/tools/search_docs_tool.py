"""Tool search_docs (deterministik, tanpa LLM): pencarian dokumen dua tahap di Qdrant -> chat §7.4."""
from __future__ import annotations

from typing import Any

from app.index import qdrant_index as qi
from app.utils.chunker import ntok
from app.utils.logger import get_logger

log = get_logger("search_docs")

CARD_TOP_K = 3
CHUNK_TOP_K = 8
T_CARD = 0.45     # awal; dikalibrasi dari uji coba (cosine)
T_CHUNK = 0.50
DOC_CONTEXT_MAX_TOKENS = 3000
_MIN_OVERLAP_CHARS = 20


def _resolve_doc_ids(items: list[str]) -> list[str]:
    """`doc_ids` boleh berisi doc_id atau judul dokumen (persis seperti di DOKUMEN TERSEDIA)."""
    cards = qi.scroll_kind("document")
    by_id = {h.payload["doc_id"] for h in cards}
    by_title = {h.payload["doc_title"].casefold(): h.payload["doc_id"] for h in cards}
    out = []
    for it in items:
        key = it.strip()
        doc_id = key if key in by_id else by_title.get(key.casefold())
        if doc_id and doc_id not in out:
            out.append(doc_id)
    return out


def _merge_text(prev: str, nxt: str, content_type: str) -> str:
    if content_type == "table":                       # potongan tabel: buang baris header yang diulang
        return prev + "\n" + "\n".join(nxt.split("\n")[2:])
    for k in range(min(len(prev), len(nxt)), _MIN_OVERLAP_CHARS - 1, -1):   # buang overlap
        if prev.endswith(nxt[:k]):
            return prev + nxt[k:]
    return prev + "\n" + nxt


def search_docs(query: str, step_id: str, doc_ids: list[str] | None = None, division: str | None = None,
                doc_category: str | None = None) -> dict[str, Any]:
    searched: list[str] = []
    filters = {k: v for k, v in (("division", division), ("doc_category", doc_category)) if v}

    selected: list[str] = _resolve_doc_ids(doc_ids) if doc_ids else []
    if doc_ids and not selected:
        searched.append("doc_ids: tidak ada yang cocok dengan dokumen terdaftar")

    if not selected:
        cards = qi.search(query, qi.build_filter(must={"kind": "document", **filters}), k=CARD_TOP_K,
                          score_threshold=T_CARD)
        selected = [c.payload["doc_id"] for c in cards]
        searched.append(f"kartu: {len(cards)} lolos")

    must: dict[str, Any] = {"kind": "doc_chunk", **filters}
    flt = qi.build_filter(must=must, must_any={"doc_id": selected} if selected else None)
    hits = qi.search(query, flt, k=CHUNK_TOP_K, score_threshold=T_CHUNK)
    searched.append(f"chunk: {len(hits)} lolos" + (" (semua dokumen)" if not selected else ""))
    if not hits:
        return {"step_id": step_id, "type": "doc", "found": False, "searched": searched}

    # Tahap 3: perluasan section (potongan lain dari section_id yang sama, termasuk tabel terpotong)
    chunks: dict[str, tuple[dict[str, Any], float]] = {h.id: (h.payload, h.score or 0.0) for h in hits}
    for h in hits:
        part = h.payload.get("section_part") or [1, 1]
        if part[1] > 1:
            for sib in qi.scroll(qi.build_filter(must={"kind": "doc_chunk", "doc_id": h.payload["doc_id"],
                                                       "version": h.payload["version"],
                                                       "section_id": h.payload["section_id"]})):
                prev = chunks.get(sib.id)
                chunks[sib.id] = (sib.payload, max(prev[1] if prev else 0.0, h.score or 0.0))

    # Rapikan: urut per dokumen (dokumen paling relevan lebih dulu) lalu chunk_index; gabungkan potongan berurutan dari section yang sama
    best: dict[str, float] = {}
    for payload, score in chunks.values():
        best[payload["doc_id"]] = max(best.get(payload["doc_id"], 0.0), score)
    ordered = sorted(chunks.values(), key=lambda x: (-best[x[0]["doc_id"]], x[0]["doc_id"], x[0]["chunk_index"]))
    passages: list[dict[str, Any]] = []
    for payload, score in ordered:
        last = passages[-1] if passages else None
        if (last and last["doc_id"] == payload["doc_id"] and last["_section"] == payload["section_id"]
                and last["_type"] == payload["content_type"] and last["_last_index"] + 1 == payload["chunk_index"]):
            last["text"] = _merge_text(last["text"], payload["text"], payload["content_type"])
            last["_last_index"] = payload["chunk_index"]
            last["_score"] = max(last["_score"], score)
            last["ocr"] = last["ocr"] or bool(payload.get("ocr"))
            if payload.get("page_end") is not None:
                last["pages"] = [last["pages"][0] if last["pages"] else payload.get("page_start"), payload["page_end"]]
            continue
        pages = [payload["page_start"], payload["page_end"]] if payload.get("page_start") is not None else None
        passages.append({"doc_id": payload["doc_id"], "version": payload["version"], "doc_title": payload["doc_title"],
                         "file_type": payload["file_type"], "section_path": payload["section_path"], "pages": pages,
                         "ocr": bool(payload.get("ocr")), "text": payload["text"], "_section": payload["section_id"],
                         "_type": payload["content_type"], "_last_index": payload["chunk_index"],
                         "_score": score})

    # Budget: buang passage dengan skor terendah lebih dulu
    while len(passages) > 1 and sum(ntok(p["text"]) for p in passages) > DOC_CONTEXT_MAX_TOKENS:
        passages.remove(min(passages, key=lambda p: p["_score"]))

    out = []
    for i, p in enumerate(passages, start=1):
        out.append({"passage_id": f"{step_id}.p{i}", "doc_id": p["doc_id"], "version": p["version"],
                    "doc_title": p["doc_title"], "file_type": p["file_type"], "section_path": p["section_path"],
                    "pages": p["pages"], "ocr": p["ocr"], "text": p["text"]})
    return {"step_id": step_id, "type": "doc", "found": True, "passages": out}
