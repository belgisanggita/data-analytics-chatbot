"""Load & validasi config/properties.env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import dotenv_values
from pydantic import BaseModel, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROPERTIES_PATH = PROJECT_ROOT / "config" / "properties.env"

# Wajib terisi. QDRANT_API_KEY dikecualikan (Qdrant lokal bisa tanpa API key).
_REQUIRED = (
    "MODEL_API_KEY", "MODEL_BASE_URL", "MODEL_MODEL",
    "EMBEDDING_MODEL", "EMBEDDING_PASSAGE_PREFIX", "EMBEDDING_QUERY_PREFIX",
    "QDRANT_URL", "QDRANT_COLLECTION",
    "MINIO_ENDPOINT", "MINIO_ACCESS_KEY", "MINIO_SECRET_KEY",
    "MINIO_BUCKET_DATASETS", "MINIO_BUCKET_DOCUMENTS",
    "SQLITE_PATH", "FERNET_KEY", "APP_TIMEZONE", "LOG_PATH",
)


class ConfigError(RuntimeError):
    pass


class Settings(BaseModel):
    APP_NAME: str = "Data Analytics"
    APP_VERSION: str = "0.1.0"
    APP_PORT: int = 8000
    DEBUG: bool = False
    API_PREFIX: str = "/api/v1"

    MODEL_API_KEY: str
    MODEL_BASE_URL: str
    MODEL_MODEL: str

    EMBEDDING_MODEL: str
    EMBEDDING_PASSAGE_PREFIX: str
    EMBEDDING_QUERY_PREFIX: str

    QDRANT_URL: str
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION: str

    MINIO_ENDPOINT: str
    MINIO_ACCESS_KEY: str
    MINIO_SECRET_KEY: str
    MINIO_SECURE: bool = False
    MINIO_BUCKET_DATASETS: str
    MINIO_BUCKET_DOCUMENTS: str

    SQLITE_PATH: Path
    FERNET_KEY: str

    TESSDATA_PREFIX: str | None = None  # opsional; kosong = lokasi default sistem

    APP_TIMEZONE: str
    LOG_PATH: Path

    @field_validator("EMBEDDING_PASSAGE_PREFIX", "EMBEDDING_QUERY_PREFIX")
    @classmethod
    def _prefix_keeps_trailing_space(cls, v: str) -> str:
        if not v.endswith(" "):
            raise ValueError('prefix harus diakhiri spasi; tulis dengan tanda kutip, mis. "passage: "')
        return v

    @field_validator("APP_TIMEZONE")
    @classmethod
    def _valid_timezone(cls, v: str) -> str:
        ZoneInfo(v)
        return v

    @field_validator("SQLITE_PATH", "LOG_PATH")
    @classmethod
    def _resolve_path(cls, v: Path) -> Path:
        return v if v.is_absolute() else (PROJECT_ROOT / v).resolve()

    @property
    def timezone(self) -> ZoneInfo:
        return ZoneInfo(self.APP_TIMEZONE)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    if not PROPERTIES_PATH.exists():
        raise ConfigError(f"File konfigurasi tidak ditemukan: {PROPERTIES_PATH}")

    raw = {k: v for k, v in dotenv_values(PROPERTIES_PATH).items()}
    missing = [k for k in _REQUIRED if not (raw.get(k) or "").strip()]
    if missing:
        raise ConfigError("Konfigurasi belum diisi di config/properties.env: " + ", ".join(missing))

    data = {k: v for k, v in raw.items() if v is not None and (v != "" or k in _REQUIRED)}
    for optional in ("QDRANT_API_KEY", "TESSDATA_PREFIX"):
        if not data.get(optional):
            data.pop(optional, None)
    try:
        return Settings(**data)
    except Exception as e:  # pydantic.ValidationError -> pesan tanpa nilai
        fields = ", ".join(str(err["loc"][0]) for err in getattr(e, "errors", lambda: [])()) or str(type(e).__name__)
        raise ConfigError(f"Konfigurasi tidak valid: {fields}") from None
