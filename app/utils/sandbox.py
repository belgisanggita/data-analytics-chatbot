"""Eksekusi kode Data Agent di subprocess terpisah -> chat §7.3.

Perlindungan utama: proses terpisah (`python -I`), environment minimal tanpa credential, working dir sementara,
timeout, dan batas output. Cek statis hanya lapis tambahan. Batasan yang diketahui: proses masih punya akses jaringan.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.config.properties_setup import get_settings
from app.infra.minio_infra import get_minio_client
from app.utils.logger import get_logger

log = get_logger("sandbox")

PY_TIMEOUT = 30
PY_MAX_OUTPUT = 100 * 1024
RESULT_MARKER = "__RESULT__"
RESULT_MAX_ROWS = 50

_FORBIDDEN = (
    (re.compile(r"\bimport\s+os\b|\bfrom\s+os\b"), "import os"),
    (re.compile(r"\bsubprocess\b"), "subprocess"),
    (re.compile(r"\bsocket\b"), "socket"),
    (re.compile(r"\bopen\s*\("), "open("),
    (re.compile(r"__import__"), "__import__"),
    (re.compile(r"\beval\s*\("), "eval("),
    (re.compile(r"\bexec\s*\("), "exec("),
)

_TEMPLATE = '''import json, pandas as pd, numpy as np
DATASETS = json.loads({datasets_json!r})
dfs = {{name: pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) for name, parts in DATASETS.items()}}

# ---- kode LLM ----
{code}
# ---- akhir kode LLM ----

def _default(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return str(o)

if isinstance(result, pd.Series):
    result = result.reset_index()
if isinstance(result, pd.DataFrame):
    result = {{"columns": [str(c) for c in result.columns], "rows": result.head({max_rows}).values.tolist(), "row_count": len(result)}}
print("{marker}" + json.dumps(result, default=_default))
'''


class SandboxResult(BaseModel):
    ok: bool
    result: Any = None
    error: str | None = None   # pesan untuk LLM (stderr / alasan penolakan)


def static_check(code: str) -> str | None:
    """Return pesan penolakan, atau None jika lolos."""
    for pattern, label in _FORBIDDEN:
        if pattern.search(code):
            return f"Kode ditolak: tidak boleh memakai '{label}'. Gunakan hanya pandas/numpy pada `dfs`."
    return None


# ---- data: cache Parquet dengan ETag ----

def _cache_dir(dataset_id: str) -> Path:
    d = Path(tempfile.gettempdir()) / "data_analytics_cache" / dataset_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def download_dataset_parts(card: dict[str, Any]) -> list[Path]:
    """Unduh semua parts/*.parquet dataset ke cache lokal; tidak diunduh ulang jika ETag belum berubah."""
    bucket = get_settings().MINIO_BUCKET_DATASETS
    client = get_minio_client()
    cache = _cache_dir(card["dataset_id"])
    out: list[Path] = []
    for f in card["files"]:
        key = f["part"][len(bucket) + 1:] if f["part"].startswith(bucket + "/") else f["part"]
        local = cache / key.rsplit("/", 1)[-1]
        etag_file = local.with_suffix(".etag")
        etag = client.stat_object(bucket, key).etag
        if not (local.exists() and etag_file.exists() and etag_file.read_text() == etag):
            client.fget_object(bucket, key, str(local))
            etag_file.write_text(etag)
        out.append(local)
    return out


# ---- eksekusi ----

def _env() -> dict[str, str]:
    """Windows: hanya SYSTEMROOT (dibutuhkan interpreter). Linux/Docker: kosong."""
    if os.name == "nt":
        return {"SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows")}
    return {}


def run_code(code: str, dataset_files: dict[str, list[Path]]) -> SandboxResult:
    """`dataset_files`: dataset_name -> daftar file parquet lokal. Kode LLM wajib mengisi variabel `result`."""
    problem = static_check(code)
    if problem:
        return SandboxResult(ok=False, error=problem)

    run_dir = Path(tempfile.mkdtemp(prefix="run_"))
    try:
        datasets: dict[str, list[str]] = {}
        for name, files in dataset_files.items():
            target = run_dir / "data" / name
            target.mkdir(parents=True)
            rels = []
            for f in files:
                shutil.copy(f, target / f.name)
                rels.append(f"data/{name}/{f.name}")
            datasets[name] = rels
        script = run_dir / "main.py"
        script.write_text(_TEMPLATE.format(datasets_json=json.dumps(datasets), code=code,
                                           max_rows=RESULT_MAX_ROWS, marker=RESULT_MARKER), encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(script)], cwd=run_dir, env=_env(),
                                  capture_output=True, timeout=PY_TIMEOUT)
        except subprocess.TimeoutExpired:
            return SandboxResult(ok=False, error=f"Eksekusi melebihi batas waktu {PY_TIMEOUT} detik.")
        stdout = proc.stdout.decode("utf-8", errors="replace")
        stderr = proc.stderr.decode("utf-8", errors="replace")
        if len(proc.stdout) > PY_MAX_OUTPUT:
            return SandboxResult(ok=False, error="Output melebihi 100 KB; kecilkan hasil (agregasi / head).")
        if proc.returncode != 0:
            return SandboxResult(ok=False, error=stderr.strip()[-1500:] or f"Proses berhenti dengan kode {proc.returncode}")
        for line in reversed(stdout.splitlines()):
            if line.startswith(RESULT_MARKER):
                try:
                    return SandboxResult(ok=True, result=json.loads(line[len(RESULT_MARKER):]))
                except json.JSONDecodeError:
                    break
        return SandboxResult(ok=False, error="Hasil tidak dapat dibaca; pastikan `result` berisi dict/list/angka/DataFrame.")
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
