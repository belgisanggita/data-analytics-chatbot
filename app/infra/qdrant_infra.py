"""Client Qdrant."""
from __future__ import annotations

from functools import lru_cache

from qdrant_client import QdrantClient

from app.config.properties_setup import get_settings


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    s = get_settings()
    return QdrantClient(url=s.QDRANT_URL, api_key=s.QDRANT_API_KEY)
