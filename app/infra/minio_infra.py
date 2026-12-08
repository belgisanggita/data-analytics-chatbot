"""Client MinIO tunggal (upload, download, dan presigned URL). Satu endpoint yang sama untuk app dan browser."""
from __future__ import annotations

from datetime import timedelta
from functools import lru_cache

from minio import Minio

from app.config.properties_setup import get_settings
from app.utils.logger import get_logger

log = get_logger("minio")

PRESIGNED_URL_EXPIRY = timedelta(hours=1)


@lru_cache(maxsize=1)
def get_minio_client() -> Minio:
    s = get_settings()
    return Minio(s.MINIO_ENDPOINT, access_key=s.MINIO_ACCESS_KEY,
                 secret_key=s.MINIO_SECRET_KEY, secure=s.MINIO_SECURE)


def ensure_buckets() -> None:
    s = get_settings()
    client = get_minio_client()
    for bucket in (s.MINIO_BUCKET_DATASETS, s.MINIO_BUCKET_DOCUMENTS):
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
            log.info("Bucket dibuat: %s", bucket)


def presigned_get_url(bucket: str, object_name: str) -> str | None:
    """Presigned URL (1 jam). Gagal -> None (sumber tetap tampil tanpa tombol Buka)."""
    try:
        return get_minio_client().presigned_get_object(bucket, object_name, expires=PRESIGNED_URL_EXPIRY)
    except Exception as e:
        log.warning("Gagal membuat presigned URL: %s", type(e).__name__)
        return None
