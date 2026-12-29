"""Versioned OCIM-01 private archive tables. Never overwrites the 19-col CSV."""
from __future__ import annotations

import gc
import gzip
import hashlib
import io
import json
import os
import re
import tempfile
from pathlib import Path

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

SCHEMA_VERSION = "sqrc-ocim-01-archive-v1"
TABLES = (
    "option_ocim_trades",
    "option_ocim_quotes",
    "option_ocim_match",
    "option_ocim_combos",
    "option_ocim_quality",
)
JSONL_TABLES = (
    "option_ocim_trades",
    "option_ocim_quotes",
    "option_ocim_match",
    "option_ocim_combos",
)
# Target well below GitHub's 100 MB blob limit. Every written shard is measured
# after compression; a guessed line count is never treated as a size guarantee.
DEFAULT_MAX_SHARD_BYTES = 45 * 1024 * 1024
HARD_MAX_SHARD_BYTES = 50 * 1024 * 1024  # files must stay strictly below 50 MB
PARQUET_COMPRESSION = "zstd"
PARQUET_COMPRESSION_LEVEL = 9
PARQUET_ROW_CHUNK = 75_000  # stream row groups; keeps peak RAM to one chunk, not 1.2M rows
_JSONL_PART_NAME = re.compile(r"^(?P<day>\d{4}-\d{2}-\d{2})\.part(?P<n>\d+)\.jsonl\.gz$")
_PARQUET_PART_NAME = re.compile(r"^(?P<day>\d{4}-\d{2}-\d{2})\.part(?P<n>\d+)\.parquet$")
_PART_NAME = _JSONL_PART_NAME  # backward-compatible alias used by jsonl helpers
_OCIM_KEYS_COL = "_ocim_row_keys"
_OCIM_JSON_META = b"ocim_json_columns"
_OCIM_SCHEMA_META = b"ocim_schema_version"
_OCIM_ROW_KEYS_META = b"ocim_row_keys"
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_concat_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        with Path(path).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _row_line(row: dict) -> bytes:
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def _gzip_lines(lines: list[bytes]) -> bytes:
    return gzip.compress(b"".join(lines), compresslevel=6, mtime=0)


def _json_dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def pyarrow_available() -> bool:
    try:
        import pyarrow  # noqa: F401
        import pyarrow.parquet  # noqa: F401
    except ImportError:
        return False
    return True


def require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required to write or read OCIM Parquet archives; "
            "install pyarrow or pass format='jsonl.gz'"
        ) from exc
    return pa, pq


def normalize_max_shard_bytes(max_shard_bytes: int | None = None) -> int:
    cap = DEFAULT_MAX_SHARD_BYTES if max_shard_bytes is None else int(max_shard_bytes)
    if cap <= 0:
        raise ValueError("max_shard_bytes must be positive")
    # Keep a 1-byte margin so a shard is never written at exactly 50 MB.
    return min(cap, HARD_MAX_SHARD_BYTES - 1)


def resolve_archive_format(fmt: str | None = None) -> str:
    """Default to Parquet. jsonl.gz is used only when explicitly requested."""
    if fmt is None or fmt == "":
        chosen = "parquet"
    else:
        chosen = str(fmt).strip().lower()
    if chosen in {"jsonl.gz", "jsonl", "gz"}:
        return "jsonl.gz"
    if chosen in {"parquet", "pq"}:
        if not pyarrow_available():
            raise RuntimeError(
                "pyarrow is required to write OCIM Parquet archives; "
                "install pyarrow or pass format='jsonl.gz'"
            )
        return "parquet"
    raise ValueError(f"unsupported OCIM archive format: {fmt!r}")


def write_jsonl_gz(path: Path, rows: list[dict]) -> str:
    blob = _gzip_lines([_row_line(row) for row in rows])
    _atomic_write(path, blob)
    return sha256_bytes(blob)


def write_json(path: Path, obj: dict) -> str:
    blob = (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write(path, blob)
    return sha256_bytes(blob)


def read_jsonl_gz(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    raw = gzip.decompress(path.read_bytes()).decode("utf-8")
    out = []
    for line in raw.splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def _list_named_paths(directory: Path, day: str, single_name: str, part_re: re.Pattern) -> list[Path]:
    if not directory.is_dir():
        return []
    single = directory / single_name
    parts: list[tuple[int, Path]] = []
    for path in directory.iterdir():
        match = part_re.match(path.name)
        if match and match.group("day") == day and path.is_file():
            parts.append((int(match.group("n")), path))
    parts.sort(key=lambda item: item[0])
    out: list[Path] = []
    if single.is_file():
        out.append(single)
    out.extend(path for _, path in parts)
    return out


def list_day_jsonl_paths(directory: str | Path, day: str) -> list[Path]:
    """Return `<day>.jsonl.gz` then `<day>.partNNN.jsonl.gz` in numeric order."""
    directory = Path(directory)
    day = str(day)[:10]
    return _list_named_paths(directory, day, f"{day}.jsonl.gz", _JSONL_PART_NAME)


def list_day_parquet_paths(directory: str | Path, day: str) -> list[Path]:
    """Return `<day>.parquet` then `<day>.partNNN.parquet` in numeric order."""
    directory = Path(directory)
    day = str(day)[:10]
    return _list_named_paths(directory, day, f"{day}.parquet", _PARQUET_PART_NAME)


def list_day_archive_paths(directory: str | Path, day: str) -> list[Path]:
    """Return legacy jsonl.gz paths. Kept for callers that still inspect gzip shards."""
    return list_day_jsonl_paths(directory, day)


def list_day_table_paths(directory: str | Path, day: str) -> list[Path]:
    """Parquet single/parts first, then legacy jsonl.gz single/parts."""
    return [*list_day_parquet_paths(directory, day), *list_day_jsonl_paths(directory, day)]


def read_day_jsonl(directory: str | Path, day: str) -> list[dict]:
    """Read a daily table from the legacy single file and/or shard files."""
    rows: list[dict] = []
    for path in list_day_jsonl_paths(directory, day):
        rows.extend(read_jsonl_gz(path))
    return rows


def _scalar_kind(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        if value < _INT64_MIN or value > _INT64_MAX:
            return "json"
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    return "json"


def _column_storage(values: list) -> str:
    kinds = {kind for kind in (_scalar_kind(v) for v in values) if kind is not None}
    if not kinds:
        return "null"
    if kinds == {"bool"}:
        return "bool"
    if kinds == {"int"}:
        return "int"
    if kinds == {"float"}:
        return "float"
    if kinds == {"str"}:
        return "str"
    return "json"


def _ordered_keys(rows: list[dict]) -> list[str]:
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    return keys


def _infer_row_schema(rows: list[dict]) -> dict:
    """Scan rows once for column order, storage kinds, and whether keys are uniform."""
    keys: list[str] = []
    seen: set[str] = set()
    kinds: dict[str, set[str]] = {}
    uniform_keys = True
    first_keys: list[str] | None = None
    for row in rows:
        row_keys = list(row.keys())
        if first_keys is None:
            first_keys = row_keys
        elif row_keys != first_keys:
            uniform_keys = False
        for key, value in row.items():
            if key not in seen:
                seen.add(key)
                keys.append(key)
            kind = _scalar_kind(value)
            if kind is not None:
                kinds.setdefault(key, set()).add(kind)
    json_columns: list[str] = []
    storage: dict[str, str] = {}
    for key in keys:
        present = kinds.get(key) or set()
        if not present:
            storage[key] = "null"
        elif present == {"bool"}:
            storage[key] = "bool"
        elif present == {"int"}:
            storage[key] = "int"
        elif present == {"float"}:
            storage[key] = "float"
        elif present == {"str"}:
            storage[key] = "str"
        else:
            storage[key] = "json"
            json_columns.append(key)
    if not rows:
        uniform_keys = True
    return {
        "keys": keys,
        "storage": storage,
        "json_columns": json_columns,
        "uniform_keys": uniform_keys,
    }


def _rows_chunk_to_table(rows: list[dict], schema_info: dict):
    """Encode one row chunk with a schema inferred from the full table."""
    pa, _pq = require_pyarrow()
    keys: list[str] = list(schema_info["keys"])
    json_columns: list[str] = list(schema_info["json_columns"])
    storage: dict[str, str] = schema_info["storage"]
    arrays = []
    names = []
    for key in keys:
        values = [row[key] if key in row else None for row in rows]
        kind = storage.get(key) or "null"
        names.append(key)
        if kind == "json":
            encoded = [None if key not in row or row[key] is None else _json_dumps(row[key]) for row in rows]
            arrays.append(pa.array(encoded, type=pa.string()))
        elif kind == "bool":
            arrays.append(pa.array(values, type=pa.bool_()))
        elif kind == "int":
            arrays.append(pa.array(values, type=pa.int64()))
        elif kind == "float":
            arrays.append(pa.array(values, type=pa.float64()))
        else:
            arrays.append(pa.array(values, type=pa.string()))
    if rows and not schema_info["uniform_keys"]:
        names.append(_OCIM_KEYS_COL)
        arrays.append(pa.array([_json_dumps(list(row.keys())) for row in rows], type=pa.string()))
    table = pa.Table.from_arrays(arrays, names=names) if names else pa.table({})
    meta = dict(table.schema.metadata or {})
    meta[_OCIM_JSON_META] = _json_dumps(json_columns).encode("utf-8")
    meta[_OCIM_SCHEMA_META] = SCHEMA_VERSION.encode("utf-8")
    meta[_OCIM_ROW_KEYS_META] = _json_dumps(keys).encode("utf-8")
    return table.replace_schema_metadata(meta)


def rows_to_arrow_table(rows: list[dict]):
    """Encode OCIM rows as Arrow. Nested / mixed columns become JSON strings."""
    return _rows_chunk_to_table(rows, _infer_row_schema(rows))


def arrow_table_to_rows(table) -> list[dict]:
    meta = table.schema.metadata or {}
    raw_json_cols = meta.get(_OCIM_JSON_META)
    json_columns = set(json.loads(raw_json_cols.decode("utf-8"))) if raw_json_cols else set()
    payload = table.to_pylist()
    default_keys_blob = meta.get(_OCIM_ROW_KEYS_META)
    default_keys = json.loads(default_keys_blob.decode("utf-8")) if default_keys_blob else [
        name for name in table.column_names if name != _OCIM_KEYS_COL
    ]
    out: list[dict] = []
    for raw in payload:
        keys_blob = raw.get(_OCIM_KEYS_COL)
        keys = json.loads(keys_blob) if keys_blob else default_keys
        row = {}
        for key in keys:
            value = raw.get(key)
            if key in json_columns and value is not None:
                value = json.loads(value)
            row[key] = value
        out.append(row)
    return out


def _column_encodings(schema) -> dict:
    pa, _pq = require_pyarrow()
    encodings = {}
    for field in schema:
        if pa.types.is_integer(field.type):
            encodings[field.name] = "DELTA_BINARY_PACKED"
        elif pa.types.is_floating(field.type):
            encodings[field.name] = "BYTE_STREAM_SPLIT"
    return encodings


def _parquet_write_kwargs(schema) -> dict:
    encodings = _column_encodings(schema)
    return {
        "compression": PARQUET_COMPRESSION,
        "compression_level": PARQUET_COMPRESSION_LEVEL,
        "use_dictionary": False,
        "write_statistics": True,
        "column_encoding": encodings or None,
    }


def _parquet_blob(rows: list[dict]) -> bytes:
    pa, pq = require_pyarrow()
    table = rows_to_arrow_table(rows)
    buf = io.BytesIO()
    pq.write_table(table, buf, **_parquet_write_kwargs(table.schema))
    return buf.getvalue()


def iter_parquet_rows(path: Path, *, batch_size: int | None = None):
    """Yield OCIM rows from a Parquet file without materializing the full Arrow table."""
    path = Path(path)
    if not path.is_file():
        return
    pa, pq = require_pyarrow()
    size = PARQUET_ROW_CHUNK if batch_size is None else int(batch_size)
    reader = pq.ParquetFile(path)
    for batch in reader.iter_batches(batch_size=max(1, size)):
        table = pa.Table.from_batches([batch])
        yield from arrow_table_to_rows(table)
        del table


def read_parquet_file(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    return list(iter_parquet_rows(path))


def write_parquet_rows(path: Path, rows: list[dict], *, chunk_size: int | None = None) -> None:
    """Stream row-group chunks to a Parquet file on disk. Does not keep a full table or blob in RAM."""
    pa, pq = require_pyarrow()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    chunk = PARQUET_ROW_CHUNK if chunk_size is None else max(1, int(chunk_size))
    tmp = path.with_name(path.name + ".tmp")
    schema_info = _infer_row_schema(rows)
    writer = None
    try:
        if not rows:
            table = _rows_chunk_to_table([], schema_info)
            pq.write_table(table, tmp, **_parquet_write_kwargs(table.schema))
        else:
            for start in range(0, len(rows), chunk):
                table = _rows_chunk_to_table(rows[start:start + chunk], schema_info)
                if writer is None:
                    writer = pq.ParquetWriter(str(tmp), table.schema, **_parquet_write_kwargs(table.schema))
                writer.write_table(table)
                del table
            if writer is not None:
                writer.close()
                writer = None
        os.replace(tmp, path)
    except Exception:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        if tmp.exists():
            tmp.unlink()
        raise


def write_parquet_file(path: Path, rows: list[dict]) -> str:
    write_parquet_rows(path, rows)
    return sha256_file(path)


def read_day_parquet(directory: str | Path, day: str) -> list[dict]:
    rows: list[dict] = []
    for path in list_day_parquet_paths(directory, day):
        rows.extend(read_parquet_file(path))
    return rows


def read_day_table(directory: str | Path, day: str) -> list[dict]:
    """Read `.parquet`, `.partNNN.parquet`, `.jsonl.gz`, then `.partNNN.jsonl.gz`."""
    rows: list[dict] = []
    for path in list_day_table_paths(directory, day):
        if path.name.endswith(".parquet"):
            rows.extend(read_parquet_file(path))
        else:
            rows.extend(read_jsonl_gz(path))
    return rows


def _largest_fit_end(rows: list[dict], start: int, max_bytes: int, blob_fn) -> tuple[int, bytes]:
    """Largest end index whose compressed payload is <= max_bytes, measuring real size."""
    n = len(rows)
    one = blob_fn(rows[start:start + 1])
    if len(one) > max_bytes:
        # A single record cannot be split; keep it rather than drop fields.
        return start + 1, one
    fit = start + 1
    blob = one
    step = 1
    while fit < n:
        trial = min(n, fit + step)
        trial_blob = blob_fn(rows[start:trial])
        if len(trial_blob) <= max_bytes:
            fit = trial
            blob = trial_blob
            if fit == n:
                return n, blob
            step *= 2
            continue
        lo, hi = fit, trial
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            mid_blob = blob_fn(rows[start:mid])
            if len(mid_blob) <= max_bytes:
                lo = mid
                blob = mid_blob
            else:
                hi = mid
        return lo, blob
    return n, blob


def _shard_blobs(rows: list[dict], blob_fn, empty_blob: bytes, max_shard_bytes: int | None = None) -> list[tuple[list[dict], bytes]]:
    cap = normalize_max_shard_bytes(max_shard_bytes)
    if not rows:
        return [([], empty_blob)]
    full = blob_fn(rows)
    if len(full) <= cap:
        return [(rows, full)]
    out: list[tuple[list[dict], bytes]] = []
    start = 0
    n = len(rows)
    while start < n:
        end, blob = _largest_fit_end(rows, start, cap, blob_fn)
        if end <= start:
            raise RuntimeError("shard packer made no progress")
        if len(blob) >= HARD_MAX_SHARD_BYTES:
            raise RuntimeError(f"compressed shard is {len(blob)} bytes; hard limit is < {HARD_MAX_SHARD_BYTES}")
        out.append((rows[start:end], blob))
        start = end
    return out


def shard_jsonl_blobs(rows: list[dict], max_shard_bytes: int | None = None) -> list[tuple[list[dict], bytes]]:
    """Split rows so each gzip blob is <= max_shard_bytes, except an oversized singleton."""
    def blob_fn(chunk: list[dict]) -> bytes:
        return _gzip_lines([_row_line(row) for row in chunk])

    return _shard_blobs(rows, blob_fn, _gzip_lines([]), max_shard_bytes)


def shard_parquet_blobs(rows: list[dict], max_shard_bytes: int | None = None) -> list[tuple[list[dict], bytes]]:
    """Split rows so each Parquet blob is <= max_shard_bytes, except an oversized singleton."""
    return _shard_blobs(rows, _parquet_blob, _parquet_blob([]), max_shard_bytes)


def _parquet_payload_size(rows: list[dict]) -> int:
    """Measure compressed Parquet size of a candidate shard without retaining the blob."""
    fd, name = tempfile.mkstemp(prefix="ocim-shard-", suffix=".parquet")
    os.close(fd)
    path = Path(name)
    try:
        write_parquet_rows(path, rows)
        return path.stat().st_size
    finally:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def _largest_fit_end_measured(rows: list[dict], start: int, max_bytes: int) -> int:
    """Largest end index whose on-disk Parquet payload is <= max_bytes."""
    n = len(rows)
    one = _parquet_payload_size(rows[start:start + 1])
    if one > max_bytes:
        return start + 1
    fit = start + 1
    step = 1
    while fit < n:
        trial = min(n, fit + step)
        if _parquet_payload_size(rows[start:trial]) <= max_bytes:
            fit = trial
            if fit == n:
                return n
            step *= 2
            continue
        lo, hi = fit, trial
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if _parquet_payload_size(rows[start:mid]) <= max_bytes:
                lo = mid
            else:
                hi = mid
        return lo
    return n


def _write_parquet_shards_from_rows(
    directory: Path,
    day: str,
    rows: list[dict],
    cap: int,
) -> list[Path]:
    """Pack already-decoded rows into .partNNN.parquet files, measuring real compressed size."""
    written: list[Path] = []
    start = 0
    n = len(rows)
    parts: list[Path] = []
    tmp_dir = Path(tempfile.mkdtemp(prefix="ocim-parts-", dir=str(directory)))
    try:
        index = 1
        while start < n:
            end = _largest_fit_end_measured(rows, start, cap)
            if end <= start:
                raise RuntimeError("shard packer made no progress")
            tmp_path = tmp_dir / f"part{index:03d}.parquet"
            write_parquet_rows(tmp_path, rows[start:end])
            size = tmp_path.stat().st_size
            if size >= HARD_MAX_SHARD_BYTES:
                raise RuntimeError(f"compressed shard is {size} bytes; hard limit is < {HARD_MAX_SHARD_BYTES}")
            parts.append(tmp_path)
            start = end
            index += 1
        width = max(3, len(str(len(parts))))
        for i, tmp_path in enumerate(parts, start=1):
            path = _part_path(directory, day, i, width, "parquet")
            os.replace(tmp_path, path)
            written.append(path)
        return written
    finally:
        for leftover in tmp_dir.glob("*"):
            try:
                leftover.unlink()
            except FileNotFoundError:
                pass
        try:
            tmp_dir.rmdir()
        except OSError:
            pass


def _split_parquet_file_if_needed(src: Path, directory: Path, day: str, rows: list[dict], cap: int) -> list[Path]:
    """Keep a single `<day>.parquet` when it fits; otherwise write measured shards."""
    src = Path(src)
    size = src.stat().st_size
    if size <= cap:
        dest = directory / f"{day}.parquet"
        os.replace(src, dest)
        return [dest]
    src.unlink()
    return _write_parquet_shards_from_rows(directory, day, rows, cap)


def _part_path(directory: Path, day: str, index: int, width: int, suffix: str) -> Path:
    return directory / f"{day}.part{index:0{width}d}.{suffix}"


def _write_day_groups(
    directory: Path,
    day: str,
    rows: list[dict],
    groups: list[tuple[list[dict], bytes]],
    *,
    single_name: str,
    suffix: str,
    stale_paths: list[Path],
) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    shards_meta = []
    if len(groups) == 1:
        path = directory / single_name
        _atomic_write(path, groups[0][1])
        written.append(path)
        shards_meta.append({
            "path": path.name,
            "sha256": sha256_bytes(groups[0][1]),
            "bytes": len(groups[0][1]),
            "rows": len(groups[0][0]),
        })
    else:
        width = max(3, len(str(len(groups))))
        for i, (chunk, blob) in enumerate(groups, start=1):
            path = _part_path(directory, day, i, width, suffix)
            _atomic_write(path, blob)
            written.append(path)
            shards_meta.append({
                "path": path.name,
                "sha256": sha256_bytes(blob),
                "bytes": len(blob),
                "rows": len(chunk),
            })
    keep = {path.name for path in written}
    for stale in stale_paths:
        if stale.name not in keep and stale.is_file():
            stale.unlink()
    rel_paths = [str(path.relative_to(directory.parent)) for path in written]
    return {
        "path": rel_paths[0],
        "paths": rel_paths,
        "sha256": sha256_concat_files(written) if len(written) > 1 else shards_meta[0]["sha256"],
        "rows": len(rows),
        "bytes": sum(item["bytes"] for item in shards_meta),
        "sharded": len(written) > 1,
        "shards": shards_meta,
    }


def write_day_jsonl(
    directory: str | Path,
    day: str,
    rows: list[dict],
    *,
    max_shard_bytes: int | None = None,
) -> dict:
    """Write a daily table as one jsonl.gz file or shards; remove obsolete jsonl names afterwards."""
    directory = Path(directory)
    day = str(day)[:10]
    groups = shard_jsonl_blobs(rows, max_shard_bytes)
    meta = _write_day_groups(
        directory,
        day,
        rows,
        groups,
        single_name=f"{day}.jsonl.gz",
        suffix="jsonl.gz",
        stale_paths=list_day_jsonl_paths(directory, day),
    )
    meta["format"] = "jsonl.gz"
    return meta


def _parquet_row_count(path: Path) -> int:
    _pa, pq = require_pyarrow()
    return int(pq.ParquetFile(path).metadata.num_rows)


def _archive_row_count(path: Path) -> int:
    if path.name.endswith(".parquet"):
        return _parquet_row_count(path)
    return len(read_jsonl_gz(path))


def _day_table_meta(directory: Path, day: str, written: list[Path], rows: list[dict]) -> dict:
    shards_meta = []
    for path in written:
        shards_meta.append({
            "path": path.name,
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "rows": _archive_row_count(path),
        })
    rel_paths = [str(path.relative_to(directory.parent)) for path in written]
    return {
        "path": rel_paths[0],
        "paths": rel_paths,
        "sha256": sha256_concat_files(written) if len(written) > 1 else shards_meta[0]["sha256"],
        "rows": len(rows),
        "bytes": sum(item["bytes"] for item in shards_meta),
        "sharded": len(written) > 1,
        "shards": shards_meta,
        "format": "parquet",
    }


def write_day_parquet(
    directory: str | Path,
    day: str,
    rows: list[dict],
    *,
    max_shard_bytes: int | None = None,
) -> dict:
    """Write a daily table as Parquet; drop obsolete Parquet and legacy jsonl.gz names."""
    directory = Path(directory)
    day = str(day)[:10]
    cap = normalize_max_shard_bytes(max_shard_bytes)
    directory.mkdir(parents=True, exist_ok=True)
    stale = [*list_day_parquet_paths(directory, day), *list_day_jsonl_paths(directory, day)]
    tmp = directory / f".{day}.parquet.writing"
    if tmp.exists():
        tmp.unlink()
    try:
        write_parquet_rows(tmp, rows)
        written = _split_parquet_file_if_needed(tmp, directory, day, rows, cap)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    keep = {path.name for path in written}
    for stale_path in stale:
        if stale_path.name not in keep and stale_path.is_file():
            stale_path.unlink()
    return _day_table_meta(directory, day, written, rows)


def quality_summary(trades: list[dict], quotes: list[dict], matches: list[dict], coverage: dict | None = None) -> dict:
    n = len(trades)
    causal = sum(1 for t in trades if t.get("quote_quality") == "CAUSAL_OK")
    ages = sorted(t["quote_age_ms"] for t in trades if t.get("quote_quality") == "CAUSAL_OK" and t.get("quote_age_ms") is not None)
    def pct(p):
        if not ages:
            return None
        i = min(len(ages) - 1, max(0, int(round((p / 100) * (len(ages) - 1)))))
        return ages[i]
    depth = sum(1 for t in trades if t.get("bid_size") is not None and t.get("ask_size") is not None)
    multi = [t for t in trades if (t.get("condition_flags") or {}).get("multi_leg")]
    small = [t for t in multi if t.get("below_display_threshold")]
    missing_reasons: dict[str, int] = {}
    for t in trades:
        if t.get("quote_quality") != "CAUSAL_OK":
            missing_reasons[t.get("quote_quality") or "MISSING"] = missing_reasons.get(t.get("quote_quality") or "MISSING", 0) + 1
        for flag in t.get("data_quality") or []:
            missing_reasons[flag] = missing_reasons.get(flag, 0) + 1
    return {
        "schema_version": SCHEMA_VERSION,
        "production_weight": PRODUCTION_WEIGHT,
        "trade_count": n,
        "quote_event_count": len(quotes),
        "match_count": len(matches),
        "underlyings": sorted({t.get("underlying") for t in trades if t.get("underlying")}),
        "contracts": len({t.get("symbol") for t in trades if t.get("symbol")}),
        "causal_quote_rate": None if n == 0 else round(causal / n, 4),
        "quote_age_ms_p50": pct(50),
        "quote_age_ms_p90": pct(90),
        "depth_complete_rate": None if n == 0 else round(depth / n, 4),
        "timestamp_precision": "nanosecond",
        "multileg_count": len(multi),
        "multileg_small_leg_count": len(small),
        "missing_reasons": missing_reasons,
        "coverage": coverage or {},
        "accuracy": "N/A",
        "notes": "Coverage is not accuracy. Native complex id and Level2/COB are unavailable from Alpaca.",
    }


_QUOTE_RANK = {"CAUSAL_OK": 5, "LOCKED": 3, "CROSSED": 3, "STALE": 2, "FUTURE": 1, "MISSING": 0}


def _trade_merge_key(row: dict) -> str:
    if row.get("event_key"):
        return str(row["event_key"])
    return "|".join(str(row.get(k) or "") for k in ("symbol", "execution_ts", "price", "size", "trade_id", "occurrence_index"))


def _quote_merge_key(row: dict) -> tuple:
    return (row.get("symbol"), row.get("quote_ts"), row.get("bid"), row.get("ask"), row.get("received_at"), row.get("window"))


def _match_merge_key(row: dict) -> str:
    return str(row.get("event_key") or "")


def _combo_merge_key(row: dict) -> tuple:
    return (row.get("underlying"), row.get("ms"))


def _prefer_trade(old: dict, new: dict) -> dict:
    old_rank = _QUOTE_RANK.get(old.get("quote_quality") or "MISSING", 0)
    new_rank = _QUOTE_RANK.get(new.get("quote_quality") or "MISSING", 0)
    if new_rank > old_rank:
        return new
    if old_rank > new_rank:
        return old
    if old.get("record_status") == "final" and new.get("record_status") != "final":
        return old
    return new


def _prefer_match(old: dict, new: dict) -> dict:
    old_rank = _QUOTE_RANK.get(old.get("quote_quality") or "MISSING", 0)
    new_rank = _QUOTE_RANK.get(new.get("quote_quality") or "MISSING", 0)
    return new if new_rank > old_rank else old


def _prefer_combo(old: dict, new: dict) -> dict:
    old_keys = list(old.get("leg_event_keys") or [])
    new_keys = list(new.get("leg_event_keys") or [])
    keys = list(dict.fromkeys([*old_keys, *new_keys]))
    if keys == old_keys:
        return old
    out = dict(old)
    out.update(new)
    out["leg_event_keys"] = keys
    out["leg_count"] = len(keys)
    out["complete"] = len(keys) >= 2
    return out


def merge_rows(old: list[dict], new: list[dict], key_fn, prefer) -> list[dict]:
    """Keep prior same-day rows; append unseen keys; upgrade a key only when the new row is better."""
    out: list[dict] = []
    index: dict = {}
    for row in old:
        key = key_fn(row)
        index[key] = len(out)
        out.append(row)
    for row in new:
        key = key_fn(row)
        if key in index:
            out[index[key]] = prefer(out[index[key]], row)
        else:
            index[key] = len(out)
            out.append(row)
    return out


def _iter_archive_rows(path: Path):
    if path.name.endswith(".parquet"):
        yield from iter_parquet_rows(path)
        return
    yield from read_jsonl_gz(path)


def _read_archive_path(path: Path) -> list[dict]:
    if path.name.endswith(".parquet"):
        return read_parquet_file(path)
    return read_jsonl_gz(path)


def _archive_rows_equal(paths: list[Path], rows: list[dict]) -> bool:
    idx = 0
    n = len(rows)
    for path in paths:
        for row in _iter_archive_rows(path):
            if idx >= n or row != rows[idx]:
                return False
            idx += 1
    return idx == n


def _load_merged_day(directory: Path, day: str, key_fn, prefer) -> list[dict]:
    rows: list[dict] = []
    for path in list_day_table_paths(directory, day):
        rows = merge_rows(rows, _read_archive_path(path), key_fn, prefer)
    return rows


def _day_has_table(root: Path, table: str, day: str) -> bool:
    return bool(list_day_table_paths(root / table, day))


def _assert_shard_sizes(root: Path, day: str, max_shard_bytes: int) -> None:
    cap = normalize_max_shard_bytes(max_shard_bytes)
    for table in JSONL_TABLES:
        for path in list_day_table_paths(root / table, day):
            size = path.stat().st_size
            if size >= HARD_MAX_SHARD_BYTES:
                raise RuntimeError(f"{path} is {size} bytes; OCIM shards must stay < {HARD_MAX_SHARD_BYTES}")
            n_rows = _archive_row_count(path)
            if size > cap and n_rows > 1:
                raise RuntimeError(f"{path} is {size} bytes; exceeds shard cap {cap}")


def _existing_matches_plan(root: Path, name: str, day: str, rows: list[dict], fmt: str, cap: int) -> bool:
    parquet_paths = list_day_parquet_paths(root / name, day)
    jsonl_paths = list_day_jsonl_paths(root / name, day)
    if fmt == "parquet":
        existing = parquet_paths
        if jsonl_paths:
            return False
        single_name = f"{day}.parquet"
    else:
        existing = jsonl_paths
        if parquet_paths:
            return False
        single_name = f"{day}.jsonl.gz"
    if not existing:
        return False
    if not _archive_rows_equal(existing, rows):
        return False
    if any(path.stat().st_size > cap and _archive_row_count(path) > 1 for path in existing):
        return False
    if (root / name / single_name).is_file() and any(path.name != single_name for path in existing):
        return False
    return True


def write_archive(
    folder: str | Path,
    day: str,
    *,
    trades: list[dict],
    quotes: list[dict],
    matches: list[dict],
    combos: list[dict],
    coverage: dict | None = None,
    max_shard_bytes: int | None = None,
    format: str | None = None,
) -> dict:
    """Write compressed daily tables + manifest. Same-day re-runs merge; identical payloads stay idempotent."""
    root = Path(folder)
    day = str(day)[:10]
    cap = normalize_max_shard_bytes(max_shard_bytes)
    fmt = resolve_archive_format(format)
    trades_dir = root / "option_ocim_trades"
    quotes_dir = root / "option_ocim_quotes"
    match_dir = root / "option_ocim_match"
    combos_dir = root / "option_ocim_combos"
    if any(_day_has_table(root, table, day) for table in JSONL_TABLES):
        trades = merge_rows(_load_merged_day(trades_dir, day, _trade_merge_key, _prefer_trade), trades, _trade_merge_key, _prefer_trade)
        gc.collect()
        quotes = merge_rows(_load_merged_day(quotes_dir, day, _quote_merge_key, lambda old, new: new), quotes, _quote_merge_key, lambda old, new: new)
        gc.collect()
        matches = merge_rows(_load_merged_day(match_dir, day, _match_merge_key, _prefer_match), matches, _match_merge_key, _prefer_match)
        gc.collect()
        combos = merge_rows(_load_merged_day(combos_dir, day, _combo_merge_key, _prefer_combo), combos, _combo_merge_key, _prefer_combo)
        gc.collect()
    quality = quality_summary(trades, quotes, matches, coverage)
    planned = {
        "option_ocim_trades": trades,
        "option_ocim_quotes": quotes,
        "option_ocim_match": matches,
        "option_ocim_combos": combos,
    }
    manifest_path = root / "option_ocim_quality" / f"{day}.manifest.json"
    quality_path = root / "option_ocim_quality" / f"{day}.json"
    quality_obj = quality | {"day": day}
    writer = write_day_parquet if fmt == "parquet" else write_day_jsonl
    if manifest_path.is_file() and quality_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            same = old.get("schema_version") == SCHEMA_VERSION and old.get("day") == day
            if same:
                for name, rows in planned.items():
                    if not _existing_matches_plan(root, name, day, rows, fmt, cap):
                        same = False
                        break
                if same and json.loads(quality_path.read_text(encoding="utf-8")) == quality_obj:
                    _assert_shard_sizes(root, day, cap)
                    return {"idempotent": True, "manifest": old, "day": day}
        except Exception:
            pass

    files = {}
    for name in JSONL_TABLES:
        rows = planned.pop(name)
        files[name] = writer(root / name, day, rows, max_shard_bytes=cap)
        del rows
        gc.collect()
    q_sum = write_json(quality_path, quality_obj)
    files["option_ocim_quality"] = {"path": str(quality_path.relative_to(root)), "sha256": q_sum, "rows": 1}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "day": day,
        "production_weight": PRODUCTION_WEIGHT,
        "format": fmt,
        "max_shard_bytes": cap,
        "files": files,
        "csv_compat": {"option_trades": "19-col unchanged", "option_tickets": "unchanged"},
    }
    write_json(manifest_path, manifest)
    _assert_shard_sizes(root, day, cap)
    return {"idempotent": False, "manifest": manifest, "day": day}


def matches_from_trades(trades: list[dict]) -> list[dict]:
    out = []
    for t in trades:
        out.append({
            "schema_version": SCHEMA_VERSION,
            "event_key": t.get("event_key"),
            "symbol": t.get("symbol"),
            "execution_ts": t.get("execution_ts"),
            "quote_ts": t.get("quote_ts"),
            "quote_quality": t.get("quote_quality"),
            "legacy_key": None,
        })
    return out


def quote_window(events: list[dict], trade: dict, window_ns: int = 2_000_000_000) -> list[dict]:
    """Keep quote events in [-2s, +2s] around the trade for review. Post-trade stays diagnostic."""
    ts = trade.get("execution_ts")
    symbol = trade.get("symbol")
    if ts is None:
        return []
    out = []
    for ev in events:
        if ev.get("symbol") != symbol or ev.get("quote_ts") is None:
            continue
        if abs(int(ev["quote_ts"]) - int(ts)) <= int(window_ns) or abs(int(ev.get("received_at") or ev["quote_ts"]) - int(ts)) <= int(window_ns):
            row = dict(ev)
            row["window"] = "pre" if int(ev["quote_ts"]) <= int(ts) else "post_diagnostic"
            out.append(row)
    return out


def index_quotes_by_symbol(events: list[dict]) -> dict[str, list[dict]]:
    indexed: dict[str, list[dict]] = {}
    for ev in events:
        indexed.setdefault(ev.get("symbol"), []).append(ev)
    return indexed


def trade_keeps_quote_window(trade: dict) -> bool:
    """Quote windows are for direction review of large orders. Causal bid/ask stay on the trade."""
    if trade.get("below_display_threshold") is True:
        return False
    premium = trade.get("premium")
    if premium is None:
        return True
    try:
        return float(premium) >= 200_000
    except (TypeError, ValueError):
        return True


def quote_windows(
    events: list[dict],
    trades: list[dict],
    window_ns: int = 2_000_000_000,
    *,
    large_only: bool = False,
) -> list[dict]:
    """Same rows as calling quote_window per trade, indexed by symbol so 1.2M trades stay linear."""
    indexed = index_quotes_by_symbol(events)
    out: list[dict] = []
    for trade in trades:
        if large_only and not trade_keeps_quote_window(trade):
            continue
        symbol = trade.get("symbol")
        out.extend(quote_window(indexed.get(symbol, []), trade, window_ns))
    return out
