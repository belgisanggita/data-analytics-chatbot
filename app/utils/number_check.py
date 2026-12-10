"""Verifikasi angka jawaban (pengaman di kode) -> chat §9.

- `eval_expression`: evaluasi aritmetika murni (+ - * / dan tanda kurung) lewat AST; tanpa nama, panggilan, atau pangkat.
- `result_numbers`: kumpulan angka dari hasil tool (nilai sel/hasil, row_count, dan angka di teks passage dokumen).
- `extract_numbers`: angka dari teks jawaban, mengabaikan tahun, tanggal, jam, nomor ID, dan penomoran daftar.
- `matches`: kecocokan dengan toleransi pembulatan sesuai cara angka itu ditulis (mis. "Rp1,97 miliar").
"""
from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any, Iterable

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
# Konstanta netral yang boleh muncul di expression (mis. x100 untuk persen) tanpa harus ada di hasil tool.
NEUTRAL_CONSTANTS = (1.0, 100.0)

_SKIP_KEYS = {"step_id", "passage_id", "doc_id", "version", "sql", "code", "executed_at", "tables", "source",
              "datasets", "error", "searched", "status", "type", "doc_title", "file_type", "section_path"}
_UNITS = {"triliun": 1e12, "miliar": 1e9, "milyar": 1e9, "juta": 1e6, "ribu": 1e3}
_MONTHS = ("januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember|"
           "jan|feb|mar|apr|jun|jul|agu|agt|sep|okt|nov|des")

_SP = "[   ]"      # spasi / NBSP / narrow NBSP sebagai pemisah ribuan
_NUM = rf"\d{{1,3}}(?:{_SP}\d{{3}})+(?:,\d+)?|\d{{1,3}}(?:\.\d{{3}})+(?:,\d+)?|\d+(?:,\d+)?|\d+\.\d+"
_NUMBER_RE = re.compile(rf"(?<![\w.,])({_NUM})(?:\s*(%|{'|'.join(_UNITS)}))?(?![\w])", re.IGNORECASE)
_STRIP = [
    re.compile(r"\b(?:Rp|IDR)\.?[ \t]*", re.IGNORECASE),                   # awalan mata uang: Rp3.161.000.000
    re.compile(r"\b[A-Za-z]+(?:-[A-Za-z0-9]+)+\b"),                       # ID: INC-2026-0023
    re.compile(r"\bstep_\d+(?:\.p\d+)?\b|\bp\d+\b", re.IGNORECASE),        # step_5, step_3.p1
    re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?\b"),   # tanggal ISO
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b"),                           # jam
    re.compile(r"\b(?:pukul\s+)?\d{1,2}\.\d{2}(?:\.\d{2})?\s*(?:WIB|WITA|WIT)\b|\bpukul\s+\d{1,2}\.\d{2}(?:\.\d{2})?\b",
               re.IGNORECASE),                                              # jam gaya Indonesia: pukul 23.52.25 WIB
    re.compile(rf"\b\d{{1,2}}(?:\s*[–-]\s*\d{{1,2}})?\s+(?:{_MONTHS})\.?(?:\s+\d{{4}})?\b", re.IGNORECASE),  # 10–30 November 2026
    re.compile(rf"\b(?:{_MONTHS})\.?\s+\d{{4}}\b", re.IGNORECASE),         # November 2026
    re.compile(r"\bhal(?:aman|\.)?\s*\d+(?:\s*[–-]\s*\d+)?", re.IGNORECASE),   # hal. 3–4
    re.compile(r"(?m)^\s*\d+[.)]\s+"),                                     # penomoran daftar
]


def eval_expression(expr: str) -> tuple[float, list[float]]:
    """Return (hasil, daftar angka literal). ValueError jika bukan aritmetika murni."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"sintaks tidak valid: {e.msg}") from None
    literals: list[float] = []

    def ev(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            literals.append(float(n.value))
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            return _BIN[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UNARY:
            return _UNARY[type(n.op)](ev(n.operand))
        raise ValueError("hanya angka dan operator + - * / ( ) yang diizinkan")

    try:
        value = ev(tree)
    except ZeroDivisionError:
        raise ValueError("pembagian dengan nol") from None
    if not math.isfinite(value):
        raise ValueError("hasil tidak terhingga")
    return value, literals


def _parse_id_number(raw: str) -> float | None:
    """'3.161.000.000' / '2,3' / '1973.44' -> float."""
    raw = re.sub(r"[   ]", "", raw)
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", raw):
        return float(raw.replace(".", "").replace(",", "."))
    if re.fullmatch(r"\d+,\d+", raw):
        return float(raw.replace(",", "."))
    try:
        return float(raw)
    except ValueError:
        return None


def _unit_of(raw: str, mult: float) -> float:
    """Satuan pembulatan angka sebagaimana ditulis: desimal -> 10^-d; bilangan bulat besar dengan nol di ujung -> 10^nol."""
    raw = re.sub(r"[   ]", "", raw)
    dec = re.search(r"[,.](\d+)$", raw)
    if dec and not re.fullmatch(r"\d{1,3}(?:\.\d{3})+", raw):
        return 10.0 ** -len(dec.group(1)) * mult
    digits = re.sub(r"\D", "", raw.split(",")[0])
    if len(digits) >= 6:
        return 10.0 ** (len(digits) - len(digits.rstrip("0"))) * mult
    return mult


def extract_numbers(text: str) -> list[tuple[str, float, float]]:
    """Angka dari teks jawaban -> [(teks, nilai, satuan_pembulatan)], tanpa tahun/tanggal/jam/ID/penomoran."""
    text = text.replace("‑", "-").replace("‐", "-")      # tanda hubung non-ASCII (ID seperti INC‑2026‑0023)
    for rx in _STRIP:
        text = rx.sub(" ", text)
    out: list[tuple[str, float, float]] = []
    for m in _NUMBER_RE.finditer(text):
        raw, unit = m.group(1), (m.group(2) or "").lower()
        val = _parse_id_number(raw)
        if val is None:
            continue
        if re.fullmatch(r"(19|20)\d{2}", raw):      # tahun
            continue
        mult = _UNITS.get(unit, 1.0)
        out.append((m.group(0).strip(), val * mult, _unit_of(raw, mult)))
    return out


def _walk(v: Any, acc: list[float]) -> None:
    if isinstance(v, bool) or v is None:
        return
    if isinstance(v, (int, float)):
        if math.isfinite(v):
            acc.append(float(v))
    elif isinstance(v, str):
        try:
            f = float(v)
            if math.isfinite(f):
                acc.append(f)
        except ValueError:
            pass
    elif isinstance(v, dict):
        for k, x in v.items():
            if k not in _SKIP_KEYS:
                _walk(x, acc)
    elif isinstance(v, (list, tuple)):
        for x in v:
            _walk(x, acc)


def result_numbers(results: Iterable[dict[str, Any]]) -> list[float]:
    """Angka dari hasil tool (sql/data: nilai; doc: angka di teks passage)."""
    acc: list[float] = []
    for r in results:
        _walk({k: v for k, v in r.items() if k != "passages"}, acc)
        for p in r.get("passages", []) or []:
            for _, val, _u in extract_numbers(p.get("text", "")):
                acc.append(val)
            for m in re.finditer(r"(?<![\w.,])\d+(?:[.,]\d+)*", p.get("text", "")):
                v = _parse_id_number(m.group(0))
                if v is not None:
                    acc.append(v)
    return acc


def matches(value: float, unit: float, sources: Iterable[float]) -> bool:
    """Angka cocok dengan salah satu sumber dalam toleransi pembulatan (setengah satuan penulisan)."""
    tol = 0.5 * unit + 1e-9
    return any(abs(value - s) <= tol + 1e-9 * abs(s) for s in sources)
