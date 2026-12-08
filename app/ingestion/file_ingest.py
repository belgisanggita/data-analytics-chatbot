"""Ingestion CSV & Excel: upload, preview, normalisasi, append, Parquet, kartu -> sql-csv §5.

Alur (semua sebelum persetujuan berjalan di memori; MinIO baru ditulis di commit_upload):
  validate_upload -> detect_csv_config / list_sheets -> read_raw (preview) -> prepare_upload (normalisasi, validasi
  append, profiling, draf LLM) -> [user review] -> commit_upload | cancel_upload
Excel: setiap sheet = satu dataset -> panggil prepare_upload sekali per sheet.
"""
from __future__ import annotations

import csv
import io
import os
import re
import uuid
from datetime import date, datetime
from typing import Any

import pandas as pd
from pandas.api import types as pdt
from pydantic import BaseModel, ConfigDict

from app.config.properties_setup import get_settings
from app.index import qdrant_index as qi
from app.infra import sqlite_infra as sq
from app.infra.minio_infra import ensure_buckets, get_minio_client
from app.ingestion.description_drafter import TableDraft, draft_table, validate_description
from app.ingestion.sql_ingest import ApprovedTable, FinalizeResult
from app.utils.logger import get_logger
from app.utils.profiler import (UPLOADS_SOURCE_NAME, TableProfile, build_card_embed_text, embed_hash,
                                is_sensitive_name, profile_dataframe, utc_now_iso)

log = get_logger("file_ingest")

MAX_FILE_MB = 50
ALLOWED_EXTENSIONS = (".csv", ".xlsx", ".xls")
PREVIEW_ROWS = 10
INFER_THRESHOLD = 0.95

_NUMERIC_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")  # format Inggris
_LEADING_ZERO_RE = re.compile(r"^[+-]?0\d")
_DATE_LIKE_RES = (
    re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"),
    re.compile(r"\d{1,2}\s+[A-Za-z]{3,9}\.?\s+\d{2,4}"),
    re.compile(r"[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}"),
)


# ---- model ----

class ReadConfig(BaseModel):
    format: str                      # csv | xlsx | xls
    sheet: str | None = None
    header_row: int = 0
    delimiter: str | None = None
    encoding: str | None = None


class SchemaDiff(BaseModel):
    missing: list[str] = []
    extra: list[str] = []
    type_mismatch: list[str] = []    # "amount (dataset: float, file: string)"

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.type_mismatch)

    def lines(self) -> list[str]:
        out = []
        if self.missing:
            out.append("Kolom hilang : " + ", ".join(self.missing))
        if self.extra:
            out.append("Kolom baru   : " + ", ".join(self.extra))
        if self.type_mismatch:
            out.append("Tipe beda    : " + ", ".join(self.type_mismatch))
        return out


class SchemaMismatchError(ValueError):
    def __init__(self, diff: SchemaDiff):
        super().__init__("Schema file tidak cocok dengan dataset:\n" + "\n".join(diff.lines()))
        self.diff = diff


class UploadBundle(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    run_id: str
    trigger: str                      # upload | append
    mode: str                         # new | append
    source_id: str
    dataset_id: str
    dataset_name: str
    filename: str
    read_config: ReadConfig
    raw_key: str                      # objek di bucket datasets
    part_key: str
    uploaded_at: str
    data: bytes
    df: Any                           # DataFrame ter-normalisasi (baris file ini saja)
    profile: TableProfile             # profil gabungan (lama + baru)
    sensitive: list[str]
    existing: dict[str, Any] | None = None
    draft: TableDraft | None = None
    id_warnings: list[str] = []
    pre_normalize_warnings: list[str] = []

    @property
    def needs_description(self) -> bool:
        return self.mode == "new"


# ---- validasi & baca ----

def _ext(filename: str) -> str:
    return os.path.splitext(filename)[1].lower()


def validate_upload(filename: str, data: bytes) -> str:
    """Return ekstensi (tanpa titik). Gagal -> ValueError."""
    ext = _ext(filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Ekstensi harus .csv, .xlsx, atau .xls")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"Ukuran file melebihi {MAX_FILE_MB} MB")
    if not data:
        raise ValueError("File kosong")
    try:
        if ext == ".csv":
            enc, delim = detect_csv_config(data)
            read_raw(data, ReadConfig(format="csv", encoding=enc, delimiter=delim), nrows=PREVIEW_ROWS)
        else:
            list_sheets(data)
    except Exception as e:
        raise ValueError(f"File tidak bisa dibuka ({type(e).__name__})") from None
    return ext[1:]


def detect_csv_config(data: bytes) -> tuple[str, str]:
    """(encoding, delimiter): utf-8 (utf-8-sig jika ada BOM), fallback latin-1; delimiter via csv.Sniffer."""
    if data.startswith(b"\xef\xbb\xbf"):
        encoding = "utf-8-sig"
    else:
        try:
            data.decode("utf-8")
            encoding = "utf-8"
        except UnicodeDecodeError:
            encoding = "latin-1"
    sample = data[:65536].decode(encoding, errors="replace")
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    return encoding, delimiter


def list_sheets(data: bytes) -> list[str]:
    return list(pd.ExcelFile(io.BytesIO(data)).sheet_names)


def read_raw(data: bytes, config: ReadConfig, nrows: int | None = None) -> pd.DataFrame:
    """Baca apa adanya (sebelum normalisasi). CSV: semua string; hanya sel kosong yang menjadi NaN."""
    if config.format == "csv":
        return pd.read_csv(io.BytesIO(data), sep=config.delimiter or ",", encoding=config.encoding or "utf-8",
                           header=config.header_row, dtype=str, keep_default_na=False, na_values=[""],
                           nrows=nrows)
    return pd.read_excel(io.BytesIO(data), sheet_name=config.sheet or 0, header=config.header_row,
                         dtype=object, nrows=nrows)


# ---- normalisasi ----

def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s or "dataset"


def normalize_column_names(names: list[Any]) -> list[str]:
    """trim, lowercase, spasi & simbol -> `_`, kosong -> col_{n}, duplikat -> suffix `_2`, `_3`."""
    out: list[str] = []
    seen: dict[str, int] = {}
    for i, raw in enumerate(names, start=1):
        s = "" if raw is None or (isinstance(raw, float) and raw != raw) else str(raw)
        if re.match(r"^Unnamed: \d+", s):
            s = ""
        s = re.sub(r"[^\w]+", "_", s.strip().lower()).strip("_")
        if not s:
            s = f"col_{i}"
        if s in seen:
            seen[s] += 1
            candidate = f"{s}_{seen[s]}"
            while candidate in seen:
                seen[s] += 1
                candidate = f"{s}_{seen[s]}"
            seen[candidate] = 1
            s = candidate
        else:
            seen[s] = 1
        out.append(s)
    return out


def _clean_cell(v: Any) -> Any:
    if isinstance(v, str):
        v = v.strip()
        return v if v else None
    return v


def _is_date_like(s: str) -> bool:
    return any(r.search(s) for r in _DATE_LIKE_RES)


def _infer_column(s: pd.Series) -> tuple[pd.Series, str]:
    nn = s.dropna()
    if nn.empty:
        return s.astype(object), "string"
    if pdt.is_datetime64_any_dtype(s):
        return s, "datetime"
    if pdt.is_bool_dtype(s):
        return s.map(lambda v: None if pd.isna(v) else str(v)), "string"
    if pdt.is_numeric_dtype(s):
        integral = bool((nn % 1 == 0).all())
        return (s.astype("Int64"), "int") if integral else (s.astype(float), "float")
    if all(isinstance(v, (datetime, date)) and not isinstance(v, bool) for v in nn):
        return pd.to_datetime(s, errors="coerce"), "datetime"

    strs = nn.map(lambda v: str(v).strip())
    total = len(strs)

    matches = strs.map(lambda v: bool(_NUMERIC_RE.match(v)))
    if matches.sum() / total >= INFER_THRESHOLD and not strs[matches].map(lambda v: bool(_LEADING_ZERO_RE.match(v))).any():
        cleaned = s.map(lambda v: None if pd.isna(v) else str(v).strip().replace(",", ""))
        num = pd.to_numeric(cleaned, errors="coerce")
        if not strs[matches].str.contains(r"\.", regex=True).any():
            return num.astype("Int64"), "int"
        return num.astype(float), "float"

    candidates = strs.map(_is_date_like)
    if candidates.sum() / total >= INFER_THRESHOLD:
        text = s.map(lambda v: None if pd.isna(v) else str(v).strip())
        parsed = pd.to_datetime(text, format="mixed", dayfirst=True, errors="coerce")
        if parsed.notna().sum() / total >= INFER_THRESHOLD:
            return parsed, "datetime"

    return s.map(lambda v: None if pd.isna(v) else str(v).strip()), "string"


def normalize(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Nama kolom, buang baris/kolom kosong, inferensi tipe. Return (df, {kolom: tipe})."""
    df = raw.copy()
    df.columns = normalize_column_names(list(df.columns))
    df = df.apply(lambda col: col.map(_clean_cell) if col.dtype == object else col)
    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    types: dict[str, str] = {}
    cols = {}
    for name in df.columns:
        cols[name], types[name] = _infer_column(df[name])
    return pd.DataFrame(cols), types


def types_from_df(df: pd.DataFrame) -> dict[str, str]:
    out = {}
    for name in df.columns:
        dt = df[name].dtype
        if pdt.is_datetime64_any_dtype(dt):
            out[name] = "datetime"
        elif pdt.is_bool_dtype(dt):
            out[name] = "string"
        elif pdt.is_integer_dtype(dt):
            out[name] = "int"
        elif pdt.is_float_dtype(dt):
            out[name] = "float"
        else:
            out[name] = "string"
    return out


# ---- append ----

def check_append_schema(dataset_types: dict[str, str], file_types: dict[str, str]) -> SchemaDiff:
    """Nama kolom harus sama (urutan boleh beda); int <-> float boleh, selain itu tipe harus sama."""
    diff = SchemaDiff(
        missing=[c for c in dataset_types if c not in file_types],
        extra=[c for c in file_types if c not in dataset_types],
    )
    for c, t in dataset_types.items():
        ft = file_types.get(c)
        if ft is None or ft == t or {t, ft} == {"int", "float"}:
            continue
        diff.type_mismatch.append(f"{c} (dataset: {t}, file: {ft})")
    return diff


def _id_overlap_warnings(old: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    out = []
    for c in new.columns:
        if (c == "id" or c.endswith("_id")) and c in old.columns:
            ids = new[c].dropna()
            n = int(ids.isin(set(old[c].dropna())).sum())
            if n:
                out.append(f"Kolom {c}: {n} dari {len(ids)} ID di file ini sudah ada di data sebelumnya.")
    return out


# ---- MinIO ----

def _bucket() -> str:
    return get_settings().MINIO_BUCKET_DATASETS


def _path(key: str) -> str:
    return f"{_bucket()}/{key}"


def _key_of(path: str) -> str:
    prefix = _bucket() + "/"
    return path[len(prefix):] if path.startswith(prefix) else path


def _put(key: str, data: bytes, content_type: str) -> None:
    get_minio_client().put_object(_bucket(), key, io.BytesIO(data), length=len(data), content_type=content_type)


def _get(key: str) -> bytes:
    resp = get_minio_client().get_object(_bucket(), key)
    try:
        return resp.read()
    finally:
        resp.close()
        resp.release_conn()


def _read_parts(part_paths: list[str]) -> pd.DataFrame:
    frames = [pd.read_parquet(io.BytesIO(_get(_key_of(p)))) for p in part_paths]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


# ---- Step 3-6: prepare ----

def _get_uploads_source() -> sq.Source:
    return sq.get_source_by_name(UPLOADS_SOURCE_NAME) or sq.create_source(UPLOADS_SOURCE_NAME, "file")


def _next_part_seq(files: list[dict[str, Any]]) -> int:
    seqs = [int(m.group(1)) for f in files if (m := re.search(r"/parts/(\d+)\.parquet$", f["part"]))]
    return max(seqs, default=0) + 1


def prepare_upload(data: bytes, filename: str, config: ReadConfig, mode: str, dataset_name: str | None = None,
                   append_to: str | None = None, sensitive_override: set[str] | None = None) -> UploadBundle:
    """`mode`: "new" (butuh `dataset_name`) | "append" (butuh `append_to` = point id kartu dataset).

    Append dengan schema berbeda -> SchemaMismatchError sebelum menyentuh MinIO.
    """
    if mode not in ("new", "append"):
        raise ValueError("mode harus 'new' atau 'append'")
    filename = os.path.basename(filename)
    log.info("Upload file diproses: %s (%d byte, mode=%s)", filename, len(data), mode)
    validate_upload(filename, data)
    raw = read_raw(data, config)
    df, types = normalize(raw)
    if df.empty or df.shape[1] == 0:
        raise ValueError("File tidak berisi data")

    source = _get_uploads_source()
    existing: dict[str, Any] | None = None
    id_warnings: list[str] = []

    if mode == "new":
        if not dataset_name or not dataset_name.strip():
            raise ValueError("Nama dataset wajib diisi")
        name = slugify(dataset_name)
        if qi.get_hit(qi.file_dataset_id(source.id, name)) is not None:
            raise ValueError(f"Dataset '{name}' sudah ada; gunakan mode append atau nama lain")
        dataset_id = str(uuid.uuid4())
        merged = df
        files: list[dict[str, Any]] = []
    else:
        hit = qi.get_hit(append_to) if append_to else None
        if hit is None or hit.payload.get("kind") != "file_dataset":
            raise KeyError("Dataset untuk append tidak ditemukan")
        existing = hit.payload
        name = existing["dataset_name"]
        dataset_id = existing["dataset_id"]
        dataset_types = {c["name"]: c["type"] for c in existing["columns"]}
        diff = check_append_schema(dataset_types, types)
        if not diff.ok:
            raise SchemaMismatchError(diff)
        files = existing["files"]
        old_df = _read_parts([f["part"] for f in files])
        df = df[list(old_df.columns)]
        for c, t in dataset_types.items():     # selaraskan tipe (mis. int -> float)
            if t == "float" and types[c] == "int":
                df[c] = df[c].astype(float)
        id_warnings = _id_overlap_warnings(old_df, df)
        merged = pd.concat([old_df, df], ignore_index=True)
        types = types_from_df(merged)

    if sensitive_override is not None:
        sensitive = set(sensitive_override)
    elif existing:
        sensitive = {c["name"] for c in existing["columns"] if c.get("sensitive")}
    else:
        sensitive = {c for c in merged.columns if is_sensitive_name(c)}

    profile = profile_dataframe(merged, types_from_df(merged), sensitive)
    draft = None
    if mode == "new":
        draft = draft_table("dataset", name, profile.columns, profile.sample_rows)

    stamp = datetime.now(get_settings().timezone).strftime("%Y%m%d%H%M%S")
    seq = _next_part_seq(files)
    trigger = "upload" if mode == "new" else "append"
    run_id = sq.start_ingestion_run(source.id, trigger, "awaiting_description" if mode == "new" else "running")
    return UploadBundle(
        run_id=run_id, trigger=trigger, mode=mode, source_id=source.id, dataset_id=dataset_id,
        dataset_name=name, filename=filename, read_config=config,
        raw_key=f"{dataset_id}/raw/{stamp}_{filename}", part_key=f"{dataset_id}/parts/{seq:04d}.parquet",
        uploaded_at=utc_now_iso(), data=data, df=df, profile=profile, sensitive=sorted(sensitive),
        existing=existing, draft=draft, id_warnings=id_warnings)


def cancel_upload(bundle: UploadBundle) -> None:
    """Batal sebelum persetujuan: tidak ada file / kartu yang ditulis."""
    sq.update_ingestion_run(bundle.run_id, "cancelled")


# ---- Step 7-9: commit ----

def _build_card(source_id: str, dataset_id: str, dataset_name: str, files: list[dict[str, Any]], profile: TableProfile,
                description: str, description_source: str, updated_at: str,
                col_desc: dict[str, str], origin: dict[str, Any], read_config: dict[str, Any]) -> dict[str, Any]:
    columns = []
    for cp in profile.columns:
        col: dict[str, Any] = {"name": cp.name, "type": cp.type}
        if col_desc.get(cp.name):
            col["description"] = col_desc[cp.name]
        if cp.sensitive:
            col["sensitive"] = True
        else:
            for key in ("values", "range", "stats", "null_ratio"):
                if getattr(cp, key) is not None:
                    col[key] = getattr(cp, key)
        columns.append(col)
    payload = {
        "kind": "file_dataset",
        "source_id": source_id,
        "source_type": "file",
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "description": description,
        "description_source": description_source,
        "description_updated_at": updated_at,
        "origin": origin,
        "files": files,
        "row_count": profile.row_count,
        "columns": columns,
        "sample_rows": profile.sample_rows,
        "read_config": read_config,
        "profiled_at": utc_now_iso(),
    }
    payload["embed_hash"] = embed_hash(build_card_embed_text(payload))
    return payload


def commit_upload(bundle: UploadBundle, approval: ApprovedTable | None = None) -> FinalizeResult:
    """Simpan raw + Parquet ke MinIO lalu merge + upsert kartu.

    Dataset baru: `approval` wajib (deskripsi disetujui). Append: `approval` opsional (edit deskripsi).
    Idempoten: key MinIO ditetapkan di prepare_upload, sehingga memanggil ulang (retry) menimpa file yang sama.
    """
    old = bundle.existing
    warnings: dict[str, list[str]] = {}
    log.info("Commit upload: %s -> dataset %s (mode=%s)", bundle.filename, bundle.dataset_name, bundle.mode)
    if bundle.mode == "new" and approval is None:
        raise ValueError("Deskripsi wajib disetujui untuk dataset baru")
    if approval is not None:
        check = validate_description(approval.description, bundle.dataset_name, bundle.filename)
        if not check.ok:
            raise ValueError(" ".join(check.errors))
        if check.warnings:
            warnings[bundle.dataset_name] = check.warnings

    try:
        if old and approval is None:
            description, source, updated_at = old["description"], old["description_source"], old["description_updated_at"]
            col_desc = {c["name"]: c["description"] for c in old["columns"] if c.get("description")}
        elif old:  # append dengan edit deskripsi
            description, source = approval.description.strip(), approval.description_source
            updated_at = utc_now_iso()
            col_desc = {k: v for k, v in approval.column_descriptions.items() if v and v.strip()}
        else:
            description, source = approval.description.strip(), approval.description_source
            updated_at = utc_now_iso()
            col_desc = {k: v for k, v in approval.column_descriptions.items() if v and v.strip()}

        ensure_buckets()
        _put(bundle.raw_key, bundle.data, "application/octet-stream")
        _put(bundle.part_key, _to_parquet_bytes(bundle.df), "application/octet-stream")

        files = list(old["files"]) if old else []
        files.append({"raw": _path(bundle.raw_key), "part": _path(bundle.part_key), "rows": int(len(bundle.df)),
                      "uploaded_at": bundle.uploaded_at})
        fmt = bundle.read_config.format
        origin = old["origin"] if old else {"format": fmt, **({"sheet": bundle.read_config.sheet} if bundle.read_config.sheet else {})}
        read_config = old["read_config"] if old else bundle.read_config.model_dump(exclude_none=True, exclude={"format"})

        payload = _build_card(bundle.source_id, bundle.dataset_id, bundle.dataset_name, files, bundle.profile, description, source, updated_at, col_desc, origin, read_config)
        qi.ensure_collection()
        qi.upsert_card(qi.IndexItem(id=qi.file_dataset_id(bundle.source_id, bundle.dataset_name),
                                    embed_text=build_card_embed_text(payload), payload=payload))
    except Exception as e:
        sq.update_ingestion_run(bundle.run_id, "failed", error=type(e).__name__)
        raise

    stats = {"rows_added": int(len(bundle.df)), "row_count": int(bundle.profile.row_count or 0)}
    sq.update_ingestion_run(bundle.run_id, "success", stats=stats)
    sq.touch_source_ingested(bundle.source_id)
    return FinalizeResult(status="success", stats=stats, warnings=warnings)


# ---- Hapus ----

def _remove_keys(keys: list[str]) -> None:
    client = get_minio_client()
    for k in keys:
        client.remove_object(_bucket(), k)


def delete_dataset(point_id: str) -> None:
    """Hapus prefix datasets/{dataset_id}/ di MinIO + kartu Qdrant."""
    hit = qi.get_hit(point_id)
    if hit is None:
        return
    client = get_minio_client()
    objs = client.list_objects(_bucket(), prefix=f"{hit.payload['dataset_id']}/", recursive=True)
    keys = [o.object_name for o in objs]
    _remove_keys(keys)
    qi.delete_ids([point_id])
    log.info("Dataset dihapus: %s (%d objek MinIO)", hit.payload["dataset_id"], len(keys))


def delete_file(point_id: str, raw_path: str) -> None:
    """Hapus satu file (raw + part) -> profiling ulang -> upsert kartu (deskripsi tetap). File terakhir -> hapus dataset."""
    hit = qi.get_hit(point_id)
    if hit is None:
        raise KeyError("Dataset tidak ditemukan")
    card = hit.payload
    target = next((f for f in card["files"] if f["raw"] == raw_path), None)
    if target is None:
        raise KeyError("File tidak ditemukan di dataset")
    remaining = [f for f in card["files"] if f is not target]
    if not remaining:
        delete_dataset(point_id)
        return
    merged = _read_parts([f["part"] for f in remaining])
    sensitive = {c["name"] for c in card["columns"] if c.get("sensitive")}
    profile = profile_dataframe(merged, types_from_df(merged), sensitive)
    col_desc = {c["name"]: c["description"] for c in card["columns"] if c.get("description")}

    payload = _build_card(card["source_id"], card["dataset_id"], card["dataset_name"], remaining, profile,
                          card["description"], card["description_source"], card["description_updated_at"],
                          col_desc, card["origin"], card["read_config"])
    qi.upsert_card(qi.IndexItem(id=point_id, embed_text=build_card_embed_text(payload), payload=payload))
    _remove_keys([_key_of(target["raw"]), _key_of(target["part"])])
