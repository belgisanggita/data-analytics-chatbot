"""Collection "knowledge": payload index, ID uuid5, upsert / scroll / search / group search / delete.

Payload memakai format QdrantVectorStore: {"page_content": <teks yang di-embed>, "metadata": {...payload spesifikasi...}}.
Semua field spesifikasi (kind, doc_id, ...) berada di bawah `metadata.*`; filter & payload index memakai path itu.
"""
from __future__ import annotations

import uuid
from typing import Any, Iterator, Sequence

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from app.config.properties_setup import get_settings
from app.infra.qdrant_infra import get_qdrant_client
from app.llm.embedding import EMBED_BATCH, EMBEDDING_DIM, get_embeddings
from app.utils.logger import get_logger

log = get_logger("qdrant_index")

NAMESPACE = uuid.UUID("6f1d3c52-8a4e-4b7a-9d0e-2c5b1a7e9f30")
METADATA_KEY = "metadata"
CONTENT_KEY = "page_content"

KINDS = ("sql_table", "file_dataset", "document", "doc_chunk", "glossary")

_KEYWORD_FIELDS = ("kind", "source_id", "table_name", "dataset_name", "doc_id", "doc_hash",
                   "file_name", "division", "doc_category")
_INTEGER_FIELDS = ("version",)
_SCROLL_PAGE = 256


# ---- ID deterministik ----

def sql_table_id(source_id: str, table_name: str) -> str:
    return str(uuid.uuid5(NAMESPACE, f"{source_id}:{table_name}"))


def file_dataset_id(source_id: str, dataset_name: str) -> str:
    return str(uuid.uuid5(NAMESPACE, f"{source_id}:{dataset_name}"))


def document_id(doc_id: str) -> str:
    return str(uuid.uuid5(NAMESPACE, f"doc:{doc_id}"))


def chunk_id(doc_id: str, version: int, chunk_index: int) -> str:
    return str(uuid.uuid5(NAMESPACE, f"{doc_id}:v{version}:{chunk_index}"))


def glossary_id(term: str) -> str:
    return str(uuid.uuid5(NAMESPACE, f"glossary:{term.strip().lower()}"))


# ---- model ----

class IndexItem(BaseModel):
    """Satu point: `embed_text` di-embed (+ prefix passage), `payload` disimpan di bawah `metadata`."""
    id: str
    embed_text: str
    payload: dict[str, Any]


class Hit(BaseModel):
    id: str
    score: float | None = None
    payload: dict[str, Any]       # isi `metadata` (field spesifikasi)
    embed_text: str | None = None  # isi `page_content`


# ---- filter ----

def _key(field: str) -> str:
    return field if field.startswith(f"{METADATA_KEY}.") else f"{METADATA_KEY}.{field}"


def build_filter(must: dict[str, Any] | None = None,
                 must_any: dict[str, Sequence[Any]] | None = None,
                 must_not: dict[str, Any] | None = None) -> models.Filter | None:
    """must: field == nilai. must_any: field IN daftar. must_not: field != nilai. Nama field tanpa prefix `metadata.`."""
    conds_must: list[models.Condition] = []
    for f, v in (must or {}).items():
        conds_must.append(models.FieldCondition(key=_key(f), match=models.MatchValue(value=v)))
    for f, vs in (must_any or {}).items():
        conds_must.append(models.FieldCondition(key=_key(f), match=models.MatchAny(any=list(vs))))
    conds_not = [models.FieldCondition(key=_key(f), match=models.MatchValue(value=v))
                 for f, v in (must_not or {}).items()]
    if not conds_must and not conds_not:
        return None
    return models.Filter(must=conds_must or None, must_not=conds_not or None)


# ---- collection ----

def _collection() -> str:
    return get_settings().QDRANT_COLLECTION


def ensure_collection(client: QdrantClient | None = None) -> None:
    """Buat collection (768, Cosine) + payload index bila belum ada. Idempoten."""
    client = client or get_qdrant_client()
    name = _collection()
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=EMBEDDING_DIM, distance=models.Distance.COSINE),
        )
        log.info("Collection dibuat: %s", name)
    for f in _KEYWORD_FIELDS:
        client.create_payload_index(name, _key(f), models.PayloadSchemaType.KEYWORD)
    for f in _INTEGER_FIELDS:
        client.create_payload_index(name, _key(f), models.PayloadSchemaType.INTEGER)


_ready: set[int] = set()


def _client() -> QdrantClient:
    """Client dengan collection yang dijamin ada (dicek sekali per client), agar baca-sebelum-tulis tidak error."""
    client = get_qdrant_client()
    if id(client) not in _ready:
        ensure_collection(client)
        _ready.add(id(client))
    return client


def _store() -> QdrantVectorStore:
    return QdrantVectorStore(
        client=_client(),
        collection_name=_collection(),
        embedding=get_embeddings(),
        content_payload_key=CONTENT_KEY,
        metadata_payload_key=METADATA_KEY,
        validate_collection_config=False,
    )


def _to_hit(point: Any) -> Hit:
    payload = point.payload or {}
    return Hit(id=str(point.id), score=getattr(point, "score", None),
               payload=payload.get(METADATA_KEY, {}), embed_text=payload.get(CONTENT_KEY))


# ---- write ----

def upsert(items: Sequence[IndexItem]) -> None:
    """Embed `embed_text` (batch EMBED_BATCH) lalu upsert dengan wait=True."""
    if not items:
        return
    log.info("Qdrant upsert: %d point (embedding)", len(items))
    _store().add_texts(
        texts=[i.embed_text for i in items],
        metadatas=[i.payload for i in items],
        ids=[i.id for i in items],
        batch_size=EMBED_BATCH,
        wait=True,
    )


def upsert_card(item: IndexItem) -> bool:
    """Upsert kartu dengan skip embedding: `payload["embed_hash"]` sama dengan yang tersimpan -> set_payload saja.

    Return True jika di-embed ulang.
    """
    existing = get_hit(item.id)
    new_hash = item.payload.get("embed_hash")
    if existing is not None and new_hash is not None and existing.payload.get("embed_hash") == new_hash:
        log.info("Qdrant kartu %s: embed_hash sama, hanya set_payload", item.id)
        set_payload([item.id], item.payload)
        return False
    upsert([item])
    return True


def set_payload(ids: Sequence[str], payload: dict[str, Any]) -> None:
    """Gabungkan field ke `metadata` point (tanpa embed ulang)."""
    _client().set_payload(_collection(), payload=payload, points=list(ids),
                                    key=METADATA_KEY, wait=True)


def set_payload_by_filter(flt: models.Filter, payload: dict[str, Any]) -> None:
    _client().set_payload(_collection(), payload=payload, points=flt,
                                    key=METADATA_KEY, wait=True)


# ---- read ----

def get_hit(point_id: str) -> Hit | None:
    pts = _client().retrieve(_collection(), ids=[point_id], with_payload=True)
    return _to_hit(pts[0]) if pts else None


def get_hits(point_ids: Sequence[str]) -> list[Hit]:
    if not point_ids:
        return []
    pts = _client().retrieve(_collection(), ids=list(point_ids), with_payload=True)
    return [_to_hit(p) for p in pts]


def iter_scroll(flt: models.Filter | None) -> Iterator[Hit]:
    client = _client()
    offset = None
    while True:
        points, offset = client.scroll(_collection(), scroll_filter=flt, limit=_SCROLL_PAGE,
                                       offset=offset, with_payload=True, with_vectors=False)
        for p in points:
            yield _to_hit(p)
        if offset is None:
            return


def scroll(flt: models.Filter | None) -> list[Hit]:
    return list(iter_scroll(flt))


def scroll_kind(kind: str, **must: Any) -> list[Hit]:
    """Semua point `kind` tertentu, opsional difilter field lain (mis. source_id=...)."""
    return scroll(build_filter(must={"kind": kind, **must}))


def count(flt: models.Filter | None = None) -> int:
    return _client().count(_collection(), count_filter=flt, exact=True).count


# ---- search ----

def search(query: str, flt: models.Filter | None = None, k: int = 8,
           score_threshold: float | None = None) -> list[Hit]:
    """Similarity search; query di-embed dengan prefix "query: ". Skor cosine, urut menurun."""
    vec = get_embeddings().embed_query(query)
    results = _store().similarity_search_with_score_by_vector(
        vec, k=k, filter=flt, score_threshold=score_threshold)
    log.debug("Qdrant search %r k=%d threshold=%s -> %d hasil (skor tertinggi %s)", query[:100], k, score_threshold,
              len(results), f"{results[0][1]:.3f}" if results else "-")
    return [_doc_to_hit(doc, score) for doc, score in results]


def _doc_to_hit(doc: Document, score: float) -> Hit:
    meta = dict(doc.metadata)
    point_id = str(meta.pop("_id", ""))
    meta.pop("_collection_name", None)
    return Hit(id=point_id, score=score, payload=meta, embed_text=doc.page_content)


def search_grouped(query: str, group_by: str, group_size: int, limit: int,
                   flt: models.Filter | None = None) -> dict[str, list[Hit]]:
    """query_points_groups: top `group_size` per nilai `group_by` (mis. kind). Skor antar grup tidak dibandingkan."""
    vec = get_embeddings().embed_query(query)
    res = _client().query_points_groups(
        _collection(), query=vec, group_by=_key(group_by), limit=limit, group_size=group_size,
        query_filter=flt, with_payload=True, with_vectors=False)
    return {str(g.id): [_to_hit(p) for p in g.hits] for g in res.groups}


# ---- delete ----

def delete_ids(ids: Sequence[str]) -> None:
    if ids:
        log.info("Qdrant hapus %d point berdasarkan id", len(ids))
        _client().delete(_collection(), points_selector=models.PointIdsList(points=list(ids)), wait=True)


def delete_by_filter(flt: models.Filter) -> None:
    log.info("Qdrant hapus point berdasarkan filter")
    _client().delete(_collection(), points_selector=models.FilterSelector(filter=flt), wait=True)
