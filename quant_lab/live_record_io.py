"""Local live-window sidecar I/O: hourly ET shards, background zstd, legacy readers.

Observation only. Never drops record fields. New writes go to
``<stream>/<day>/<HH>.jsonl`` (America/New_York hour). The current hour stays
plain. After the hour closes, a background worker compresses the finished shard
to ``<HH>.jsonl.zst`` (gzip if zstandard is missing). If a compressed shard
already exists, compress merges those rows with any later plain appends and
replaces the shard only when the merged unique count is at least both inputs.
If any existing shard cannot be read completely, compress and rewrite leave
every file untouched. The plain file is removed only after a verified
decompress match. A crash leaves the plain shard; startup sweep retries
leftover finished hours. Rewrites never drop hour files that are missing from
the incoming list, and refuse to shrink unique row counts unless
``allow_shrink=True``.

Readers accept:
- legacy ``<day>.jsonl`` / ``<day>.jsonl.zst`` / ``.partNNN`` / ``.live.jsonl``
- hourly ``<day>/<HH>.jsonl`` and ``<day>/<HH>.jsonl.zst`` / ``.jsonl.gz``
"""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import queue
import re
import threading
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

MAX_FILE_BYTES = 100 * 1024 * 1024
ZSTD_LEVEL = 3
ET = ZoneInfo("America/New_York")
_LOCK = threading.Lock()
_COMPRESS_Q: queue.Queue = queue.Queue()
_COMPRESS_THREAD: threading.Thread | None = None
_COMPRESS_PENDING = 0
_COMPRESS_CV = threading.Condition()
_COMPRESS_LOCK = threading.Lock()
_NOW_ET: datetime | None = None
_SWEPT: set[str] = set()

_PART_RE = re.compile(
    r"^(?P<day>\d{4}-\d{2}-\d{2})(?:\.part(?P<n>\d+))?\.jsonl(?P<zst>\.zst)?$"
)
_LIVE_RE = re.compile(
    r"^(?P<day>\d{4}-\d{2}-\d{2})\.live(?:\.part(?P<n>\d+))?\.jsonl$"
)
_HOUR_RE = re.compile(
    r"^(?P<hour>\d{2})(?:\.part(?P<n>\d+))?\.jsonl(?:\.(?P<codec>zst|gz))?$"
)
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FULL_MARK = ".full"
_LOG = logging.getLogger(__name__)


def zstd_available() -> bool:
    try:
        import zstandard  # noqa: F401
        return True
    except Exception:
        return False


def override_now_et(stamp: datetime | None) -> None:
    """Test hook. Pass None to restore the real clock."""
    global _NOW_ET
    _NOW_ET = stamp


def now_et() -> datetime:
    if _NOW_ET is not None:
        stamp = _NOW_ET
        if stamp.tzinfo is None:
            return stamp.replace(tzinfo=ET)
        return stamp.astimezone(ET)
    return datetime.now(tz=ET)


def _day_of(day: str) -> str:
    return str(day)[:10]


def current_et_hour(now: datetime | None = None) -> tuple[str, str]:
    stamp = now_et() if now is None else (now if now.tzinfo else now.replace(tzinfo=ET)).astimezone(ET)
    return stamp.date().isoformat(), f"{stamp.hour:02d}"


def hour_is_open(day: str, hour: str, now: datetime | None = None) -> bool:
    today, current = current_et_hour(now)
    return _day_of(day) == today and str(hour).zfill(2) == current


def shard_is_finished(day: str, hour: str, now: datetime | None = None) -> bool:
    today, current = current_et_hour(now)
    day = _day_of(day)
    hour = str(hour).zfill(2)
    if day < today:
        return True
    if day > today:
        return False
    return hour < current


def record_ns(rec: dict) -> int | None:
    for key in ("execution_ts", "ns", "quote_ts", "received_at", "trade_received_at"):
        value = rec.get(key) if isinstance(rec, dict) else None
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def record_et_hour(rec: dict, day: str) -> str:
    ns = record_ns(rec)
    if ns is None:
        today, hour = current_et_hour()
        return hour if _day_of(day) == today else "00"
    stamp = datetime.fromtimestamp(ns / 1_000_000_000, tz=ET)
    return f"{stamp.hour:02d}"


def hour_dir(directory: str | Path, day: str) -> Path:
    return Path(directory) / _day_of(day)


def current_hour_shard_path(directory: str | Path, day: str | None = None) -> Path:
    """Plain shard the watchdog should watch for recording growth."""
    today, hour = current_et_hour()
    day = _day_of(day or today)
    folder = hour_dir(directory, day)
    parts = _hour_plain_parts(folder, hour)
    return parts[-1] if parts else folder / f"{hour}.jsonl"


def _hour_plain_parts(folder: Path, hour: str) -> list[Path]:
    if not folder.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    hour = str(hour).zfill(2)
    for path in folder.iterdir():
        if not path.is_file():
            continue
        match = _HOUR_RE.match(path.name)
        if not match or match.group("hour") != hour or match.group("codec"):
            continue
        found.append((int(match.group("n") or 0), path))
    found.sort()
    return [path for _, path in found]


def _legacy_files(folder: Path, day: str) -> list[Path]:
    if not folder.is_dir():
        return []
    found: list[tuple[int, int, Path]] = []
    for path in folder.iterdir():
        if not path.is_file():
            continue
        match = _PART_RE.match(path.name)
        live = _LIVE_RE.match(path.name)
        if match and match.group("day") == day:
            part = int(match.group("n") or 0)
            kind = 2 if match.group("zst") else 0
            found.append((part, kind, path))
        elif live and live.group("day") == day:
            part = int(live.group("n") or 0)
            found.append((part, 1, path))
    found.sort(key=lambda x: (x[0], x[1], x[2].name))
    return [path for _, _, path in found]


def _pick_hour_file(folder: Path, hour: str, part: int) -> Path | None:
    stem = f"{hour}.jsonl" if part == 0 else f"{hour}.part{part:03d}.jsonl"
    plain = folder / stem
    zst = folder / f"{stem}.zst"
    gz = folder / f"{stem}.gz"
    # Prefer the plain file while compress is in flight or after a crash that
    # left a bad compressed sibling. The plain file is removed only after verify.
    if plain.is_file():
        return plain
    if zst.is_file():
        return zst
    if gz.is_file():
        return gz
    return None


def _hourly_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    keys: set[tuple[str, int]] = set()
    for path in folder.iterdir():
        if not path.is_file():
            continue
        match = _HOUR_RE.match(path.name)
        if match:
            keys.add((match.group("hour"), int(match.group("n") or 0)))
    out: list[Path] = []
    for hour, part in sorted(keys):
        chosen = _pick_hour_file(folder, hour, part)
        if chosen is not None:
            out.append(chosen)
    return out


def list_day_files(directory: str | Path, day: str) -> list[Path]:
    """Legacy files first, then hourly shards. Missing dir → []."""
    folder = Path(directory)
    day = _day_of(day)
    hourly = hour_dir(folder, day)
    files: list[Path] = []
    full = hourly / _FULL_MARK
    if not full.is_file():
        files.extend(_legacy_files(folder, day))
    files.extend(_hourly_files(hourly))
    return files


def list_closed_hour_files(directory: str | Path, day: str, now: datetime | None = None) -> list[Path]:
    """Finished hourly shards only (compressed or leftover plain)."""
    folder = hour_dir(directory, day)
    out: list[Path] = []
    for path in _hourly_files(folder):
        match = _HOUR_RE.match(path.name)
        if not match:
            continue
        if shard_is_finished(day, match.group("hour"), now):
            out.append(path)
    return out


def list_day_storage_files(directory: str | Path, day: str) -> list[Path]:
    """Every on-disk shard for a day, including leftover plain+compressed pairs."""
    folder = Path(directory)
    day = _day_of(day)
    files = list(_legacy_files(folder, day))
    hourly = hour_dir(folder, day)
    if hourly.is_dir():
        for path in sorted(hourly.iterdir()):
            if path.is_file() and (_HOUR_RE.match(path.name) or path.name == _FULL_MARK):
                files.append(path)
    index = folder / f"{day}.index.sqlite"
    if index.is_file():
        files.append(index)
    return files


def day_has_files(directory: str | Path, day: str) -> bool:
    return bool(list_day_files(directory, day))


def _decode_jsonl_line(line: str) -> dict | None:
    line = line.strip()
    if not line:
        return None
    try:
        row = json.loads(line)
    except Exception:
        return None
    return row if isinstance(row, dict) else None


def _decode_jsonl_text(text: str) -> list[dict]:
    out: list[dict] = []
    for line in text.splitlines():
        row = _decode_jsonl_line(line)
        if row is not None:
            out.append(row)
    return out


def _iter_plain_records(path: Path):
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                row = _decode_jsonl_line(line)
                if row is not None:
                    yield row
    except Exception:
        return


def _iter_zst_records(path: Path):
    """Stream-decompress JSONL. Never holds the whole day file as one string."""
    try:
        import zstandard
    except Exception:
        return
    try:
        fh = path.open("rb")
    except Exception:
        return
    dctx = zstandard.ZstdDecompressor()
    buf = ""
    seen = 0
    try:
        with fh:
            with dctx.stream_reader(fh, read_across_frames=True) as reader:
                while True:
                    try:
                        chunk = reader.read(1 << 16)
                    except Exception:
                        break
                    if not chunk:
                        break
                    buf += chunk.decode("utf-8", errors="ignore")
                    while True:
                        nl = buf.find("\n")
                        if nl < 0:
                            break
                        line, buf = buf[:nl], buf[nl + 1 :]
                        row = _decode_jsonl_line(line)
                        if row is not None:
                            seen += 1
                            yield row
    except Exception:
        pass
    if buf.strip():
        row = _decode_jsonl_line(buf)
        if row is not None:
            seen += 1
            yield row
    if seen:
        return
    # Stream reader can miss a just-written shard; fall back to one-hour bytes.
    try:
        if path.is_file() and path.stat().st_size > 0:
            blob = path.read_bytes()
            text = dctx.decompress(blob, max_output_size=512 * 1024 * 1024).decode("utf-8")
            for row in _decode_jsonl_text(text):
                yield row
    except Exception:
        return


def _iter_gz_records(path: Path):
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                row = _decode_jsonl_line(line)
                if row is not None:
                    yield row
    except Exception:
        return


def _read_plain(path: Path) -> list[dict]:
    try:
        return _decode_jsonl_text(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def _read_zst(path: Path) -> list[dict]:
    rows = list(_iter_zst_records(path))
    if rows:
        return rows
    try:
        if path.is_file() and path.stat().st_size > 0:
            import zstandard
            blob = path.read_bytes()
            dctx = zstandard.ZstdDecompressor()
            text = dctx.decompress(blob, max_output_size=512 * 1024 * 1024).decode("utf-8")
            return _decode_jsonl_text(text)
    except Exception:
        pass
    return rows


def _resolve_readable(path: Path) -> Path:
    """If a plain shard vanished during compress, read the verified compressed sibling."""
    if path.is_file():
        return path
    if path.name.endswith(".jsonl"):
        for suffix in (".zst", ".gz"):
            alt = path.with_name(path.name + suffix)
            if alt.is_file():
                return alt
    return path


def _load_existing(path: Path) -> list[dict]:
    name = path.name
    if name.endswith(".jsonl.zst"):
        return _read_zst(path)
    if name.endswith(".jsonl.gz"):
        return list(_iter_gz_records(path))
    return _read_plain(path)


def _load_hourly_union(path: Path) -> list[dict] | None:
    paths = _hourly_union_paths(path)
    if not paths or len(paths) == 1:
        return None
    rows: list[dict] = []
    seen: set[str] = set()
    for item in paths:
        for rec in _load_existing(item):
            key = _record_fingerprint(rec)
            if key in seen:
                continue
            seen.add(key)
            rows.append(rec)
    return rows


def load_path(path: str | Path) -> list[dict]:
    path = Path(path)
    union = _load_hourly_union(path)
    if union is not None:
        return union
    rows: list[dict] = []
    for _ in range(3):
        resolved = _resolve_readable(path)
        rows = _load_existing(resolved) if resolved.is_file() else []
        if rows:
            return rows
        # Compress may delete the plain file after we resolved it.
        if path.name.endswith(".jsonl") and not path.is_file():
            alt = _resolve_readable(path)
            if alt.is_file():
                rows = _load_existing(alt)
                if rows:
                    return rows
        if not resolved.is_file() and not path.is_file():
            alt = _resolve_readable(path)
            if not alt.is_file():
                union = _load_hourly_union(path)
                if union is not None:
                    return union
                return []
    union = _load_hourly_union(path)
    if union is not None:
        return union
    return rows


def iter_path_records(path: str | Path):
    """Yield records from one sidecar file without loading the whole file."""
    path = Path(path)
    union_paths = _hourly_union_paths(path)
    if union_paths and len(union_paths) > 1:
        seen: set[str] = set()
        for item in union_paths:
            for rec in _load_existing(item):
                key = _record_fingerprint(rec)
                if key in seen:
                    continue
                seen.add(key)
                yield rec
        return
    resolved = _resolve_readable(path)
    if path.name.endswith(".jsonl") and not path.is_file():
        resolved = _resolve_readable(path)
    if not resolved.is_file():
        return
    name = resolved.name
    if name.endswith(".jsonl.zst"):
        yield from _iter_zst_records(resolved)
        return
    if name.endswith(".jsonl.gz"):
        yield from _iter_gz_records(resolved)
        return
    seen = 0
    try:
        with resolved.open("r", encoding="utf-8") as fh:
            for line in fh:
                row = _decode_jsonl_line(line)
                if row is not None:
                    seen += 1
                    yield row
    except Exception:
        pass
    if not path.is_file():
        alt = _resolve_readable(path)
        if alt.is_file() and alt != resolved:
            skip = 0
            for row in iter_path_records(alt):
                if skip < seen:
                    skip += 1
                    continue
                yield row



def load_day_records(directory: str | Path, day: str, collapse: bool = True) -> list[dict]:
    rows: list[dict] = []
    for path in list_day_files(directory, day):
        rows.extend(load_path(path))
    if not rows:
        # A compress swap can land between listing and reading. Retry once.
        files = list_day_files(directory, day)
        if files:
            retry: list[dict] = []
            for path in files:
                retry.extend(load_path(path))
            rows = retry
    return collapse_record_versions(rows) if collapse else rows


def iter_day_records(directory: str | Path, day: str):
    """Yield a day's records file by file, line by line."""
    files = list_day_files(directory, day)
    seen = 0
    for path in files:
        for rec in iter_path_records(path):
            seen += 1
            yield rec
    if seen:
        return
    # Compress may have swapped every listed plain shard before the stream opened.
    for path in list_day_files(directory, day):
        yield from iter_path_records(path)


def iter_closed_hour_records(directory: str | Path, day: str):
    for path in list_closed_hour_files(directory, day):
        yield from iter_path_records(path)


def load_closed_hour_records(directory: str | Path, day: str, collapse: bool = True) -> list[dict]:
    rows: list[dict] = []
    for path in list_closed_hour_files(directory, day):
        rows.extend(load_path(path))
    return collapse_record_versions(rows) if collapse else rows


def _sidecar_day(path: Path) -> str | None:
    name = path.name
    match = _PART_RE.match(name) or re.match(r"^(?P<day>\d{4}-\d{2}-\d{2})\.jsonl$", name)
    if match:
        return match.group("day")
    live = _LIVE_RE.match(name)
    if live:
        return live.group("day")
    hour = _HOUR_RE.match(name)
    if hour and _DAY_RE.fullmatch(path.parent.name):
        return path.parent.name
    if _DAY_RE.fullmatch(name) and path.is_dir():
        return name
    return None


def load_sidecar(path: str | Path, collapse: bool = True) -> list[dict]:
    """Load a sidecar given the legacy ``<day>.jsonl`` path or an hourly file."""
    path = Path(path)
    day = _sidecar_day(path)
    rows: list[dict] = []
    if day:
        directory = path.parent.parent if _HOUR_RE.match(path.name) else path.parent
        if path.is_dir() and _DAY_RE.fullmatch(path.name):
            directory = path.parent
        files = list_day_files(directory, day)
        if files:
            for item in files:
                rows.extend(load_path(item))
            return collapse_record_versions(rows) if collapse else rows
    rows = load_path(path)
    return collapse_record_versions(rows) if collapse else rows


def iter_sidecar(path: str | Path):
    """Stream a sidecar given the legacy ``<day>.jsonl`` path or an hourly file."""
    path = Path(path)
    day = _sidecar_day(path)
    if day:
        directory = path.parent.parent if _HOUR_RE.match(path.name) else path.parent
        if path.is_dir() and _DAY_RE.fullmatch(path.name):
            directory = path.parent
        files = list_day_files(directory, day)
        if files:
            for item in files:
                yield from iter_path_records(item)
            return
    yield from iter_path_records(path)


def day_fingerprint(directory: str | Path, day: str) -> str:
    parts = []
    for path in list_day_files(directory, day):
        try:
            st = path.stat()
        except OSError:
            continue
        parts.append(f"{path.name}:{st.st_size}:{int(st.st_mtime)}")
    hourly = hour_dir(directory, day)
    if hourly.is_dir():
        parts.append(f"hourly:{hourly}")
    return "|".join(parts)


def _encode_lines(records: list[dict]) -> bytes:
    lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in records]
    if not lines:
        return b""
    return ("\n".join(lines) + "\n").encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compress_bytes(payload: bytes) -> tuple[bytes, str]:
    if zstd_available():
        try:
            import zstandard

            return zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(payload), "zst"
        except Exception:
            pass
    return gzip.compress(payload, compresslevel=6, mtime=0), "gz"


def _decompress_bytes(blob: bytes, codec: str) -> bytes:
    if codec == "zst":
        import zstandard

        dctx = zstandard.ZstdDecompressor()
        raw = bytearray()
        with dctx.stream_reader(blob, read_across_frames=True) as reader:
            while True:
                chunk = reader.read(1 << 20)
                if not chunk:
                    break
                raw.extend(chunk)
        return bytes(raw)
    return gzip.decompress(blob)


def _codec_suffix() -> str:
    return "zst" if zstd_available() else "gz"


def _jsonl_lines(payload: bytes) -> list[str]:
    if not payload:
        return []
    return [line for line in payload.decode("utf-8").splitlines() if line.strip()]


def _strict_jsonl_lines(payload: bytes) -> list[str] | None:
    """Decode every non-empty JSON object line. None means the payload is incomplete."""
    try:
        text = payload.decode("utf-8")
    except Exception:
        return None
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            return None
        if not isinstance(row, dict):
            return None
        lines.append(line)
    return lines


def _unique_lines(lines: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for line in lines:
        if line in seen:
            continue
        seen.add(line)
        out.append(line)
    return out


def _lines_payload(lines: list[str]) -> bytes:
    if not lines:
        return b""
    return ("\n".join(lines) + "\n").encode("utf-8")


def _merge_jsonl_lines(first: list[str], second: list[str]) -> list[str]:
    """Keep order, drop exact duplicate lines."""
    seen: set[str] = set()
    out: list[str] = []
    for line in first + second:
        if line in seen:
            continue
        seen.add(line)
        out.append(line)
    return out


def _record_line(rec: dict) -> str:
    return json.dumps(rec, ensure_ascii=False, separators=(",", ":"))


_VOLATILE_FIELDS = {
    "received_at",
    "trade_received_at",
    "quote_received_at",
    "receive_ts",
    "updated_at",
    "quote_age_ms",
    "quote_age_s",
}


def _record_fingerprint(rec: dict) -> str:
    return json.dumps(rec, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _stable_fingerprint(rec: dict) -> str:
    """Canonical JSON ignoring receive/update timestamps that change on every persist."""
    stable = {key: value for key, value in rec.items() if key not in _VOLATILE_FIELDS}
    return json.dumps(stable, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _record_symbol(rec: dict) -> str:
    for key in ("symbol", "ticker"):
        value = rec.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


def _record_identity(rec: dict) -> tuple | None:
    if not isinstance(rec, dict):
        return None
    symbol = _record_symbol(rec)
    for key in ("trade_id", "id"):
        value = rec.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return ("id", symbol, key, text)
    return None


def _record_natural_key(rec: dict) -> tuple | None:
    """Stable key when no trade id exists: symbol + time + price + size + exchange."""
    if not isinstance(rec, dict):
        return None
    symbol = _record_symbol(rec)
    stamp = None
    for key in ("ns", "ts", "execution_ts", "quote_ts"):
        value = rec.get(key)
        if value not in (None, ""):
            stamp = value
            break
    price = rec.get("price")
    size = rec.get("size")
    if not symbol or stamp in (None, "") or price is None or size is None:
        return None
    exchange = rec.get("exchange")
    occurrence = rec.get("occurrence_index")
    return (
        "nat",
        symbol,
        str(stamp),
        str(price),
        str(size),
        "" if exchange in (None,) else str(exchange),
        "" if occurrence in (None, "") else str(occurrence),
    )


def _record_merge_key(rec: dict) -> tuple:
    event_key = rec.get("event_key") if isinstance(rec, dict) else None
    if event_key not in (None, ""):
        return ("event", str(event_key))
    ident = _record_identity(rec)
    if ident is not None:
        return ident
    natural = _record_natural_key(rec)
    if natural is not None:
        return natural
    return ("line", _record_fingerprint(rec))


def unique_record_count(rows: list[dict]) -> int:
    """Count distinct stored versions. Volatile timestamp differences count as the same row."""
    return len({_stable_fingerprint(rec) for rec in rows if isinstance(rec, dict)})


def merge_hour_records(existing: list[dict], incoming: list[dict]) -> list[dict]:
    """Union disk rows with new rows.

    Rows that differ only in volatile receive/update fields are the same version.
    Different directions or quote fields stay on disk. Readers collapse with
    ``collapse_record_versions`` before counting.
    """
    out: list[dict] = []
    index: dict[str, int] = {}
    for rec in list(existing) + list(incoming):
        if not isinstance(rec, dict):
            continue
        key = _stable_fingerprint(rec)
        prev = index.get(key)
        if prev is None:
            index[key] = len(out)
            out.append(rec)
            continue
        out[prev] = prefer_record(out[prev], rec)
    return out


_KNOWN_DIRECTIONS = {"BULL", "BEAR", "NEUT", "BUY", "SELL"}
_BLANK_DIRECTIONS = {"", "UNKNOWN", "UNK", "?", "NONE", "NULL"}


def _direction_text(rec: dict) -> str:
    for key in ("ocim_direction", "direction", "side", "dir"):
        value = rec.get(key)
        if value in (None, ""):
            continue
        return str(value).strip().upper()
    return ""


def _direction_rank(rec: dict) -> int:
    text = _direction_text(rec)
    if text in _KNOWN_DIRECTIONS:
        return 2
    if text in _BLANK_DIRECTIONS:
        return 0
    return 1


def _quote_rank(rec: dict) -> int:
    score = 0
    for key in ("bid", "ask", "quote_ts", "bid_size", "ask_size"):
        if rec.get(key) not in (None, ""):
            score += 1
    quote = rec.get("q")
    if isinstance(quote, (list, tuple)) and len(quote) >= 2 and quote[0] is not None and quote[1] is not None:
        score += 2
    return score


def _trade_ns(rec: dict):
    for key in ("ns", "execution_ts"):
        value = rec.get(key)
        if value not in (None, ""):
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
    return None


def _causal_quote(rec: dict) -> bool:
    trade_ns = _trade_ns(rec)
    quote_ts = rec.get("quote_ts")
    if trade_ns is None or quote_ts in (None, ""):
        return False
    try:
        return int(quote_ts) <= trade_ns and rec.get("bid") is not None and rec.get("ask") is not None
    except (TypeError, ValueError):
        return False


def prefer_record(prev: dict | None, cur: dict) -> dict:
    """Pick the more informative version. UNKNOWN never replaces a known direction."""
    if not prev:
        return cur
    prev_dir, cur_dir = _direction_rank(prev), _direction_rank(cur)
    if cur_dir != prev_dir:
        return cur if cur_dir > prev_dir else prev
    prev_causal, cur_causal = _causal_quote(prev), _causal_quote(cur)
    if prev_causal != cur_causal:
        return cur if cur_causal else prev
    prev_quote, cur_quote = _quote_rank(prev), _quote_rank(cur)
    if cur_quote != prev_quote:
        return cur if cur_quote > prev_quote else prev
    return cur


def pick_preferred_records(rows: list[dict], key_fn) -> dict:
    chosen: dict = {}
    for rec in rows:
        if not isinstance(rec, dict):
            continue
        key = key_fn(rec)
        if key is None:
            continue
        chosen[key] = prefer_record(chosen.get(key), rec)
    return chosen


def trade_collapse_key(rec: dict):
    """One key per real trade. Occurrence and event_key keep distinct prints apart."""
    if not isinstance(rec, dict):
        return None
    event_key = rec.get("event_key")
    if event_key not in (None, ""):
        return ("event", str(event_key))
    ident = _record_identity(rec)
    if ident is not None:
        return ident
    natural = _record_natural_key(rec)
    if natural is not None:
        return natural
    symbol = _record_symbol(rec)
    stamp = rec.get("ns", rec.get("execution_ts", rec.get("quote_ts")))
    if symbol and stamp not in (None, ""):
        return ("quote", symbol, str(stamp), str(rec.get("bid")), str(rec.get("ask")))
    return ("line", _stable_fingerprint(rec))


def collapse_record_versions(rows: list[dict]) -> list[dict]:
    """Keep one preferred row per trade key. Known direction beats UNKNOWN or blank."""
    chosen = pick_preferred_records(rows, trade_collapse_key)
    return list(chosen.values())


def refuse_row_shrink(label: str, old_count: int, new_count: int, allow_shrink: bool = False) -> bool:
    """True when a rewrite must be refused because it would drop rows."""
    if allow_shrink or int(new_count) >= int(old_count):
        return False
    _LOG.warning(
        "refusing rewrite that would shrink %s from %s to %s rows",
        label,
        old_count,
        new_count,
    )
    return True


def _hour_stem(hour: str, part: int) -> str:
    hour = str(hour).zfill(2)
    return f"{hour}.jsonl" if int(part) == 0 else f"{hour}.part{int(part):03d}.jsonl"


def _hour_part_ids(folder: Path, hour: str) -> list[int]:
    if not folder.is_dir():
        return []
    hour = str(hour).zfill(2)
    found: set[int] = set()
    for path in folder.iterdir():
        if not path.is_file():
            continue
        match = _HOUR_RE.match(path.name)
        if match and match.group("hour") == hour:
            found.add(int(match.group("n") or 0))
    return sorted(found)


def _hour_part_paths(folder: Path, hour: str, part: int) -> list[Path]:
    stem = _hour_stem(hour, part)
    out: list[Path] = []
    for name in (f"{stem}.zst", f"{stem}.gz", stem):
        path = folder / name
        if path.is_file():
            out.append(path)
    return out


def _quarantine_trailing_partial_line(path: Path) -> bool:
    """Move a trailing half line to ``<name>.bad`` and keep every complete row.

    Returns False only when the file cannot be repaired safely.
    """
    if not path.is_file() or path.name.endswith((".zst", ".gz", ".bad")):
        return True
    try:
        blob = path.read_bytes()
    except Exception:
        return False
    if not blob:
        return True
    try:
        text = blob.decode("utf-8")
    except Exception:
        return False
    if text.endswith("\n"):
        body, trailing = text, ""
    else:
        cut = text.rfind("\n")
        body, trailing = (text[: cut + 1], text[cut + 1 :]) if cut >= 0 else ("", text)
    if not trailing.strip():
        return True
    try:
        row = json.loads(trailing)
        if isinstance(row, dict):
            return True
    except Exception:
        pass
    complete = _strict_jsonl_lines(body.encode("utf-8")) if body else []
    if complete is None:
        return False
    bad = path.with_name(path.name + ".bad")
    fragment = trailing.encode("utf-8")
    if not fragment.endswith(b"\n"):
        fragment += b"\n"
    try:
        # Save the partial line first. Append so an earlier quarantine is kept.
        with bad.open("ab") as fh:
            fh.write(fragment)
            fh.flush()
            os.fsync(fh.fileno())
        # Replace the hour file only after the .bad copy is durable.
        _atomic_write_bytes(path, _lines_payload(complete))
    except Exception:
        return False
    _LOG.warning("moved trailing partial line from %s to %s", path, bad)
    return True


def _strict_read_path_lines(path: Path) -> list[str] | None:
    """Read one shard completely. None means the file could not be read in full."""
    if not _quarantine_trailing_partial_line(path):
        return None
    name = path.name
    try:
        blob = path.read_bytes()
    except Exception:
        return None
    if name.endswith(".jsonl.zst") or name.endswith(".jsonl.gz"):
        if not blob:
            return None
        try:
            codec = "zst" if name.endswith(".zst") else "gz"
            if codec == "zst":
                import zstandard

                payload = zstandard.ZstdDecompressor().decompress(
                    blob, max_output_size=512 * 1024 * 1024
                )
            else:
                payload = gzip.decompress(blob)
        except Exception:
            return None
        return _strict_jsonl_lines(payload)
    return _strict_jsonl_lines(blob)


def _strict_load_hour_disk_rows(folder: Path, hour: str) -> list[dict] | None:
    """Load every on-disk shard for one hour. None if any file is incomplete."""
    rows: list[dict] = []
    seen: set[str] = set()
    for part in _hour_part_ids(folder, hour):
        for path in _hour_part_paths(folder, hour, part):
            lines = _strict_read_path_lines(path)
            if lines is None:
                return None
            for line in lines:
                rec = json.loads(line)
                key = _record_fingerprint(rec)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(rec)
    return rows


def _load_hour_disk_rows(folder: Path, hour: str) -> list[dict]:
    """Load every on-disk shard for one hour, compressed first, then plain."""
    strict = _strict_load_hour_disk_rows(folder, hour)
    if strict is not None:
        return strict
    rows: list[dict] = []
    seen: set[str] = set()
    for part in _hour_part_ids(folder, hour):
        for path in _hour_part_paths(folder, hour, part):
            for rec in _load_existing(path):
                key = _record_fingerprint(rec)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(rec)
    return rows


def _hourly_union_paths(path: Path) -> list[Path] | None:
    match = _HOUR_RE.match(path.name)
    if not match or not _DAY_RE.fullmatch(path.parent.name):
        return None
    hour = match.group("hour")
    part = int(match.group("n") or 0)
    found = _hour_part_paths(path.parent, hour, part)
    return found or None


def _remove_hour_part_files(folder: Path, hour: str) -> None:
    for part in _hour_part_ids(folder, hour):
        if part == 0:
            continue
        stem = _hour_stem(hour, part)
        for name in (stem, f"{stem}.zst", f"{stem}.gz", f"{stem}.zst.tmp", f"{stem}.gz.tmp"):
            path = folder / name
            if path.is_file():
                try:
                    path.unlink()
                except Exception:
                    pass


def _read_compressed_lines(path: Path) -> list[str] | None:
    return _strict_read_path_lines(path)


def _ensure_compress_worker() -> None:
    global _COMPRESS_THREAD
    if _COMPRESS_THREAD is not None and _COMPRESS_THREAD.is_alive():
        return
    thread = threading.Thread(target=_compress_worker, name="sqrc-hour-compress", daemon=True)
    _COMPRESS_THREAD = thread
    thread.start()


def _compress_worker() -> None:
    global _COMPRESS_PENDING
    while True:
        job = _COMPRESS_Q.get()
        try:
            if job is None:
                return
            directory, day, hour, part = job
            compress_finished_shard(directory, day, hour, part)
        except Exception:
            pass
        finally:
            with _COMPRESS_CV:
                _COMPRESS_PENDING = max(0, _COMPRESS_PENDING - 1)
                _COMPRESS_CV.notify_all()
            _COMPRESS_Q.task_done()


def queue_compress(directory: str | Path, day: str, hour: str, part: int = 0) -> None:
    global _COMPRESS_PENDING
    _ensure_compress_worker()
    with _COMPRESS_CV:
        _COMPRESS_PENDING += 1
    _COMPRESS_Q.put((str(directory), _day_of(day), str(hour).zfill(2), int(part)))


def wait_compress(timeout: float = 10.0) -> bool:
    """Block until queued compress jobs finish. Tests and shutdown only."""
    _ensure_compress_worker()
    deadline = datetime.now().timestamp() + float(timeout)
    with _COMPRESS_CV:
        while _COMPRESS_PENDING > 0:
            remaining = deadline - datetime.now().timestamp()
            if remaining <= 0:
                return False
            _COMPRESS_CV.wait(timeout=remaining)
    return True


def compress_finished_shard(directory: str | Path, day: str, hour: str, part: int = 0) -> bool:
    """Compress one finished plain shard. Plain stays if verify fails.

    If a compressed shard already exists, merge those rows with the plain
    appends. Replace only when the merged count is at least both inputs.
    """
    folder = hour_dir(directory, day)
    hour = str(hour).zfill(2)
    stem = f"{hour}.jsonl" if int(part) == 0 else f"{hour}.part{int(part):03d}.jsonl"
    plain = folder / stem
    with _COMPRESS_LOCK:
        if not plain.is_file():
            return False
        if not shard_is_finished(day, hour):
            return False
        plain_lines = _strict_read_path_lines(plain)
        if plain_lines is None:
            _LOG.warning("keeping %s: plain shard could not be read completely", plain)
            return False
        plain_unique = _unique_lines(plain_lines)
        existing_lines: list[str] = []
        existing_dest: Path | None = None
        for suffix in (".zst", ".gz"):
            candidate = folder / f"{stem}{suffix}"
            if candidate.is_file():
                existing_dest = candidate
                loaded = _read_compressed_lines(candidate)
                if loaded is None:
                    _LOG.warning(
                        "keeping %s and %s: existing compressed shard could not be read completely",
                        candidate,
                        plain,
                    )
                    return False
                existing_lines = loaded
                break
        if existing_dest is not None:
            existing_unique = _unique_lines(existing_lines)
            merged_lines = _merge_jsonl_lines(existing_unique, plain_unique)
            if (
                refuse_row_shrink(str(existing_dest), len(existing_unique), len(merged_lines))
                or refuse_row_shrink(str(plain), len(plain_unique), len(merged_lines))
            ):
                return False
            payload = _lines_payload(merged_lines)
        else:
            payload = _lines_payload(plain_unique) if len(plain_unique) != len(plain_lines) else plain.read_bytes()
        blob, codec = _compress_bytes(payload)
        dest = folder / f"{stem}.{codec}"
        tmp = folder / f"{stem}.{codec}.tmp"
        try:
            with tmp.open("wb") as fh:
                fh.write(blob)
                fh.flush()
                os.fsync(fh.fileno())
            restored = _decompress_bytes(tmp.read_bytes(), codec)
            if _sha256(restored) != _sha256(payload):
                tmp.unlink(missing_ok=True)
                return False
            # Replace dest in place. Never unlink the previous .zst/.gz first.
            _fsync_replace(tmp, dest)
            # Re-read dest and verify again before deleting the plain shard.
            check = _decompress_bytes(dest.read_bytes(), codec)
            if _sha256(check) != _sha256(payload):
                return False
            check_lines = _strict_jsonl_lines(check)
            if check_lines is None:
                _LOG.warning("keeping %s: rewritten shard could not be read completely", dest)
                return False
            check_unique = _unique_lines(check_lines)
            if existing_dest is not None:
                if (
                    refuse_row_shrink(str(dest), len(_unique_lines(existing_lines)), len(check_unique))
                    or refuse_row_shrink(str(plain), len(plain_unique), len(check_unique))
                ):
                    return False
            elif refuse_row_shrink(str(plain), len(plain_unique), len(check_unique)):
                return False
            plain.unlink()
            other = folder / f"{stem}.{'gz' if codec == 'zst' else 'zst'}"
            if other.is_file():
                other.unlink()
            return True
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            return False


def sweep_finished_shards(directory: str | Path, now: datetime | None = None) -> int:
    """Compress leftover finished plain shards. Safe to call at startup."""
    folder = Path(directory)
    if not folder.is_dir():
        return 0
    n = 0
    days: set[str] = set()
    for child in folder.iterdir():
        if child.is_dir() and _DAY_RE.fullmatch(child.name):
            days.add(child.name)
    for day in sorted(days):
        hour_folder = folder / day
        seen: set[tuple[str, int]] = set()
        for path in list(hour_folder.iterdir()) if hour_folder.is_dir() else []:
            if path.name.endswith(".tmp"):
                try:
                    path.unlink()
                except Exception:
                    pass
                continue
            match = _HOUR_RE.match(path.name)
            if not match or match.group("codec"):
                continue
            hour = match.group("hour")
            part = int(match.group("n") or 0)
            if (hour, part) in seen:
                continue
            seen.add((hour, part))
            if shard_is_finished(day, hour, now):
                queue_compress(folder, day, hour, part)
                n += 1
    return n


def sweep_recording_dirs(root: str | Path) -> int:
    base = Path(root)
    n = 0
    for kind in ("ocim01", "nbbo", "nbbo_quotes", "dark"):
        n += sweep_finished_shards(base / kind)
    return n


def _maybe_sweep(directory: Path) -> None:
    key = str(directory.resolve()) if directory.exists() else str(directory)
    if key in _SWEPT:
        return
    _SWEPT.add(key)
    try:
        sweep_finished_shards(directory)
    except Exception:
        pass


def _append_target(folder: Path, day: str, hour: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    parts = _hour_plain_parts(folder, hour)
    current = parts[-1] if parts else folder / f"{hour}.jsonl"
    if current.is_file() and current.stat().st_size >= MAX_FILE_BYTES:
        n = 1
        match = _HOUR_RE.match(current.name)
        if match and match.group("n"):
            n = int(match.group("n")) + 1
        return folder / f"{hour}.part{n:03d}.jsonl"
    return current


def _rotate_if_needed(directory: Path, day: str, hour: str) -> None:
    folder = hour_dir(directory, day)
    if not folder.is_dir():
        return
    for path in list(folder.iterdir()):
        match = _HOUR_RE.match(path.name)
        if not match or match.group("codec"):
            continue
        old_hour = match.group("hour")
        if old_hour == hour:
            continue
        if shard_is_finished(day, old_hour):
            queue_compress(directory, day, old_hour, int(match.group("n") or 0))


def append_day_records(directory: str | Path, day: str, records: list[dict]) -> int:
    """Append records to the current ET hour shard. Never truncates. Never blocks on compress."""
    if not records:
        return 0
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    day = _day_of(day)
    _maybe_sweep(folder)
    today, wall_hour = current_et_hour()
    payload_by_hour: dict[str, list[dict]] = {}
    if day == today:
        payload_by_hour[wall_hour] = list(records)
    else:
        for rec in records:
            payload_by_hour.setdefault(record_et_hour(rec, day), []).append(rec)
    written = 0
    with _LOCK:
        for hour, rows in payload_by_hour.items():
            payload = _encode_lines(rows)
            if not payload:
                continue
            if day == today:
                _rotate_if_needed(folder, day, wall_hour)
            path = _append_target(hour_dir(folder, day), day, hour)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(payload.decode("utf-8"))
                fh.flush()
                os.fsync(fh.fileno())
            written += len(rows)
            if shard_is_finished(day, hour):
                match = _HOUR_RE.match(path.name)
                queue_compress(folder, day, hour, int(match.group("n") or 0) if match else 0)
    return written


def _fsync_replace(tmp: Path, dest: Path) -> None:
    """Flush tmp to disk, then atomically replace dest. Never delete dest first.

    Windows rejects fsync on a read-only handle (Errno 9). Reopen the temp
    file for writing so the flush is allowed; the payload was already written.
    """
    with tmp.open("r+b") as fh:
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, dest)
    try:
        dirfd = os.open(str(dest.parent), os.O_RDONLY)
        try:
            os.fsync(dirfd)
        finally:
            os.close(dirfd)
    except OSError:
        pass


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    _fsync_replace(tmp, path)


def _write_hour_plain(path: Path, payload: bytes) -> None:
    _atomic_write_bytes(path, payload)


def _write_hour_compressed(folder: Path, hour: str, payload: bytes) -> None:
    plain = folder / f"{hour}.jsonl"
    _write_hour_plain(plain, payload)
    # The plain file already holds the merged snapshot. Drop the previous
    # compressed copy only after that plain write is durable, then recompress.
    for suffix in (".zst", ".gz"):
        stale = folder / f"{hour}.jsonl{suffix}"
        if stale.is_file():
            stale.unlink()
    compress_finished_shard(folder.parent, folder.name, hour, 0)


def write_day_records(
    directory: str | Path,
    day: str,
    records: list[dict],
    allow_shrink: bool = False,
) -> int:
    """Rewrite a day's snapshot into hourly shards. Leaves legacy ``.jsonl`` untouched.

    Hour files missing from ``records`` stay on disk. Each hour is merged with
    rows already stored for that hour. A rewrite that would shrink the hour is
    refused unless ``allow_shrink=True``.
    """
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    day = _day_of(day)
    grouped: dict[str, list[dict]] = {}
    for rec in records:
        grouped.setdefault(record_et_hour(rec, day), []).append(rec)
    hourly = hour_dir(folder, day)
    hourly.mkdir(parents=True, exist_ok=True)
    if not records:
        return 0
    incomplete = False
    with _LOCK:
        # Never delete hour files that are absent from the incoming list.
        for hour, rows in grouped.items():
            existing = _strict_load_hour_disk_rows(hourly, hour)
            if existing is None:
                _LOG.warning(
                    "keeping %s hour %s: existing shard could not be read completely",
                    hourly,
                    hour,
                )
                incomplete = True
                continue
            merged = list(rows) if allow_shrink else merge_hour_records(existing, rows)
            if refuse_row_shrink(
                f"{hourly}/{hour}",
                unique_record_count(existing),
                unique_record_count(merged),
                allow_shrink=allow_shrink,
            ):
                incomplete = True
                continue
            payload = _encode_lines(merged)
            if hour_is_open(day, hour):
                _write_hour_plain(hourly / f"{hour}.jsonl", payload)
                # Drop a stale compressed copy only after the merged plain file is durable.
                for suffix in (".jsonl.zst", ".jsonl.gz"):
                    stale = hourly / f"{hour}{suffix}"
                    if stale.is_file():
                        stale.unlink()
            else:
                _write_hour_compressed(hourly, hour, payload)
            _remove_hour_part_files(hourly, hour)
            stored = _strict_load_hour_disk_rows(hourly, hour)
            if stored is None or refuse_row_shrink(
                f"{hourly}/{hour}",
                unique_record_count(existing),
                0 if stored is None else unique_record_count(stored),
                allow_shrink=allow_shrink,
            ):
                _LOG.warning("hour %s rewrite landed short; leaving current files in place", hour)
                incomplete = True
        # .full hides the legacy <day>.jsonl. Write it only after every hour landed.
        quarantined = any(hourly.glob("*.bad")) if hourly.is_dir() else False
        if incomplete or quarantined:
            _LOG.warning("day %s rewrite incomplete; not writing %s", day, hourly / _FULL_MARK)
            return -1 if incomplete else len(records)
        (hourly / _FULL_MARK).write_text("1\n", encoding="utf-8")
    return len(records)


def quote_unchanged(prev: dict | None, cur: dict) -> bool:
    """True when bid/ask/size did not change. Timestamps alone do not keep a copy."""
    if not prev:
        return False
    keys = ("symbol", "bid", "ask", "bid_size", "ask_size")
    return all(prev.get(k) == cur.get(k) for k in keys)


def dedupe_consecutive_quotes(events: list[dict]) -> list[dict]:
    out: list[dict] = []
    last_by_symbol: dict[str, dict] = {}
    for ev in events:
        symbol = str(ev.get("symbol") or "")
        if quote_unchanged(last_by_symbol.get(symbol), ev):
            continue
        out.append(ev)
        last_by_symbol[symbol] = ev
    return out
