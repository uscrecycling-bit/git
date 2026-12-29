"""Pack one UTC day of Binance crypto runtime files into compact Parquet shards.

Matches OCIM / private-repo conventions: zstd Parquet, <day>.parquet or
<day>.partNNN.parquet, each shard strictly under 50 MB (target 45 MB), plus a
manifest. Home PC uploads to uscrecycling-bit/sqrc-data. No GitHub Actions job
talks to Binance.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path

from quant_lab.crypto_live import (
    PRODUCTION_WEIGHT,
    default_crypto_dir,
    iter_jsonl_zst,
    list_runtime_files,
    utc_day,
)

assert PRODUCTION_WEIGHT == 0.0

SCHEMA_VERSION = "sqrc-crypto-binance-archive-v1"
DEFAULT_MAX_SHARD_BYTES = 45 * 1024 * 1024
HARD_MAX_SHARD_BYTES = 50 * 1024 * 1024
PARQUET_COMPRESSION = "zstd"
PARQUET_COMPRESSION_LEVEL = 9
TABLES = ("crypto_trades", "crypto_book")
PREFIXES = {
    "crypto_trades": (
        "trades-spot-BTCUSDT",
        "trades-spot-ETHUSDT",
        "trades-um-BTCUSDT",
        "trades-um-ETHUSDT",
    ),
    "crypto_book": (
        "book-spot-BTCUSDT",
        "book-spot-ETHUSDT",
        "book-um-BTCUSDT",
        "book-um-ETHUSDT",
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_pyarrow():
    import pyarrow as pa
    import pyarrow.parquet as pq
    return pa, pq


def _json_default(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value


def flatten_row(row: dict) -> dict:
    out = {}
    for key, value in row.items():
        out[key] = _json_default(value)
    return out


def load_day_rows(day_dir: Path, table: str) -> list[dict]:
    rows: list[dict] = []
    for prefix in PREFIXES[table]:
        for path in list_runtime_files(day_dir, prefix):
            rows.extend(iter_jsonl_zst(path))
    return rows


def _write_parquet(path: Path, rows: list[dict]) -> None:
    pa, pq = require_pyarrow()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = [flatten_row(r) for r in rows]
    tmp = path.with_name(path.name + ".tmp")
    if not flat:
        table = pa.Table.from_pylist([])
    else:
        table = pa.Table.from_pylist(flat)
    pq.write_table(
        table,
        tmp,
        compression=PARQUET_COMPRESSION,
        compression_level=PARQUET_COMPRESSION_LEVEL,
    )
    os.replace(tmp, path)


def _shard_rows(rows: list[dict], max_bytes: int) -> list[list[dict]]:
    if not rows:
        return [[]]
    shards: list[list[dict]] = []
    start = 0
    n = len(rows)
    while start < n:
        lo, hi = start + 1, n
        best = start + 1
        # Grow until the measured parquet blob would exceed the cap.
        while lo <= hi:
            mid = (lo + hi) // 2
            blob = _parquet_bytes(rows[start:mid])
            if len(blob) <= max_bytes or mid == start + 1:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        shards.append(rows[start:best])
        start = best
    return shards


def _parquet_bytes(rows: list[dict]) -> bytes:
    pa, pq = require_pyarrow()
    import io
    flat = [flatten_row(r) for r in rows]
    table = pa.Table.from_pylist(flat) if flat else pa.Table.from_pylist([])
    buf = io.BytesIO()
    pq.write_table(
        table,
        buf,
        compression=PARQUET_COMPRESSION,
        compression_level=PARQUET_COMPRESSION_LEVEL,
    )
    return buf.getvalue()


def list_day_archive_paths(directory: Path, day: str) -> list[Path]:
    directory = Path(directory)
    single = directory / f"{day}.parquet"
    parts = sorted(directory.glob(f"{day}.part*.parquet"))
    if parts:
        return parts
    return [single] if single.is_file() else []


def write_day_table(directory: Path, day: str, rows: list[dict], *, max_shard_bytes: int) -> dict:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cap = min(int(max_shard_bytes), HARD_MAX_SHARD_BYTES - 1)
    for old in list_day_archive_paths(directory, day):
        old.unlink()
    shards = _shard_rows(rows, cap)
    files = []
    if len(shards) == 1:
        path = directory / f"{day}.parquet"
        _write_parquet(path, shards[0])
        size = path.stat().st_size
        if size >= HARD_MAX_SHARD_BYTES:
            raise RuntimeError(f"{path} is {size} bytes; shards must stay under 50 MB")
        files.append({"path": path.name, "sha256": sha256_file(path), "rows": len(shards[0]), "bytes": size})
    else:
        for i, shard in enumerate(shards, start=1):
            path = directory / f"{day}.part{i:03d}.parquet"
            _write_parquet(path, shard)
            size = path.stat().st_size
            if size >= HARD_MAX_SHARD_BYTES:
                raise RuntimeError(f"{path} is {size} bytes; shards must stay under 50 MB")
            files.append({"path": path.name, "sha256": sha256_file(path), "rows": len(shard), "bytes": size})
    return {"files": files, "rows": len(rows)}


def archive_day(day: str | None = None, *, runtime_root: Path | str | None = None,
                out_root: Path | str, max_shard_bytes: int | None = None) -> dict:
    day = str(day or utc_day())[:10]
    runtime = Path(runtime_root) if runtime_root is not None else default_crypto_dir()
    day_dir = runtime / day
    out = Path(out_root)
    cap = DEFAULT_MAX_SHARD_BYTES if max_shard_bytes is None else int(max_shard_bytes)
    files = {}
    for table in TABLES:
        rows = load_day_rows(day_dir, table) if day_dir.is_dir() else []
        files[table] = write_day_table(out / table, day, rows, max_shard_bytes=cap)
        del rows
        gc.collect()
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "day": day,
        "source": "binance",
        "production_weight": PRODUCTION_WEIGHT,
        "format": "parquet",
        "compression": PARQUET_COMPRESSION,
        "max_shard_bytes": cap,
        "hard_max_shard_bytes": HARD_MAX_SHARD_BYTES,
        "files": files,
        "runtime_dir": str(day_dir),
    }
    man_dir = out / "crypto_quality"
    man_dir.mkdir(parents=True, exist_ok=True)
    man_path = man_dir / f"{day}.manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
