"""Factory HuggingFaceEmbeddings (multilingual-e5-base) + prefix passage/query + hitung token."""
from __future__ import annotations

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from app.config.properties_setup import get_settings

EMBEDDING_DIM = 768
EMBEDDING_MAX_TOKENS = 512
EMBED_BATCH = 32


@lru_cache(maxsize=1)
def get_tokenizer() -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(get_settings().EMBEDDING_MODEL)


def count_tokens(text: str) -> int:
    """Jumlah token menurut tokenizer model embedding (termasuk special tokens)."""
    return len(get_tokenizer()(text, add_special_tokens=True, truncation=False)["input_ids"])


def assert_within_limit(text: str) -> None:
    n = count_tokens(text)
    if n > EMBEDDING_MAX_TOKENS:
        raise ValueError(f"Teks embedding {n} token melebihi batas {EMBEDDING_MAX_TOKENS}")


class PrefixedEmbeddings(HuggingFaceEmbeddings):
    """Menambah prefix "passage: " / "query: " dan memastikan setiap teks <= 512 token."""

    passage_prefix: str = ""
    query_prefix: str = ""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [self.passage_prefix + t for t in texts]
        for t in prefixed:
            assert_within_limit(t)
        return super().embed_documents(prefixed)

    def embed_query(self, text: str) -> list[float]:
        prefixed = self.query_prefix + text
        assert_within_limit(prefixed)
        return super().embed_query(prefixed)


@lru_cache(maxsize=1)
def get_embeddings() -> PrefixedEmbeddings:
    s = get_settings()
    return PrefixedEmbeddings(
        model_name=s.EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True, "batch_size": EMBED_BATCH},
        passage_prefix=s.EMBEDDING_PASSAGE_PREFIX,
        query_prefix=s.EMBEDDING_QUERY_PREFIX,
    )
