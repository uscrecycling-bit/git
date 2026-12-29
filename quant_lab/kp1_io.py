"""KP1 append-only hourly JSONL I/O. Observation only. PRODUCTION_WEIGHT stays 0.0.

Layout matches the live window: ``<stream>/<YYYY-MM-DD>/<HH>.jsonl`` (America/New_York).
Writes never rewrite a finished hour in place. Late rows go to a new part file.
A finished shard is sealed and compressed only after a quiescent period, and the
plaintext is removed only after the compressed copy is verified to contain at
least as many valid lines as the plaintext. Torn tails are quarantined; valid
line counts never shrink.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import queue
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

ET = ZoneInfo("America/New_York")
MAX_FILE_BYTES = 100 * 1024 * 1024
ZSTD_LEVEL = 3
DEFAULT_QUIESCE_S = 2.0
HOUR_RE = re.compile(
    r"^(?P<hour>\d{2})(?:\.part(?P<n>\d+))?\.jsonl(?:\.(?P<codec>zst|gz))?$"
)
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
STREAMS = ("ocim01", "nbbo_quotes", "dark")
_NOW_ET: datetime | None = None
_HOUR_CACHE: dict[int, tuple[str, str]] = {}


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


def et_day_hour(ns: int | None, fallback: datetime | None = None) -> tuple[str, str]:
    if ns is None:
        stamp = fallback or now_et()
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=ET)
        else:
            stamp = stamp.astimezone(ET)
        return stamp.date().isoformat(), f"{stamp.hour:02d}"
    sec = int(ns) // 1_000_000_000
    cached = _HOUR_CACHE.get(sec)
    if cached is not None:
        return cached
    stamp = datetime.fromtimestamp(sec, tz=ET)
    got = (stamp.date().isoformat(), f"{stamp.hour:02d}")
    if len(_HOUR_CACHE) > 4096:
        _HOUR_CACHE.clear()
    _HOUR_CACHE[sec] = got
    return got


def hour_dir(root: Path, stream: str, day: str) -> Path:
    return Path(root) / stream / str(day)[:10]


def shard_name(hour: str, part: int) -> str:
    hour = str(hour).zfill(2)
    return f"{hour}.jsonl" if int(part) == 0 else f"{hour}.part{int(part):03d}.jsonl"


def parse_shard_name(name: str) -> tuple[str, int, str | None] | None:
    match = HOUR_RE.match(name)
    if not match:
        return None
    return match.group("hour"), int(match.group("n") or 0), match.group("codec")


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _fsync_replace(tmp: Path, dest: Path) -> None:
    with tmp.open("r+b") as fh:
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, dest)
    _fsync_dir(dest.parent)


def encode_line(rec: dict) -> bytes:
    return (json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def valid_json_line(raw: bytes) -> dict | None:
    text = raw.strip()
    if not text:
        return None
    try:
        row = json.loads(text.decode("utf-8"))
    except Exception:
        return None
    return row if isinstance(row, dict) else None


def count_valid_lines_bytes(data: bytes) -> int:
    n = 0
    for raw in data.splitlines():
        if valid_json_line(raw) is not None:
            n += 1
    return n


def _compress_bytes(payload: bytes) -> tuple[bytes, str]:
    try:
        import zstandard

        blob = zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(payload)
        return blob, "zst"
    except Exception:
        return gzip.compress(payload, compresslevel=6), "gz"


def _decompress_bytes(blob: bytes, codec: str) -> bytes:
    if codec == "zst":
        import zstandard

        return zstandard.ZstdDecompressor().decompress(blob)
    return gzip.decompress(blob)


def read_shard_bytes(path: Path) -> bytes | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    name = path.name
    try:
        if name.endswith(".zst"):
            return _decompress_bytes(data, "zst")
        if name.endswith(".gz"):
            return _decompress_bytes(data, "gz")
        return data
    except Exception:
        return None


def quarantine_torn_tail(path: Path) -> dict:
    """Move only a torn/partial last line aside. Never drop a valid complete line.

    Returns ``{"kept": n, "quarantined": bool, "truncated": bool}``.
    """
    path = Path(path)
    result = {"kept": 0, "quarantined": False, "truncated": False}
    if not path.is_file():
        return result
    data = path.read_bytes()
    if not data:
        return result

    keep_upto = len(data)
    torn = b""
    if not data.endswith(b"\n"):
        last_nl = data.rfind(b"\n")
        torn = data[last_nl + 1 :]
        keep_upto = last_nl + 1 if last_nl >= 0 else 0
    else:
        # Complete newline-terminated file: if the last line is not JSON, it is
        # treated as a torn tail only when it is the last line. Earlier valid
        # lines stay untouched.
        body = data[:-1] if data.endswith(b"\n") else data
        last_nl = body.rfind(b"\n")
        last_line = body[last_nl + 1 :]
        if last_line and valid_json_line(last_line) is None:
            torn = last_line + b"\n"
            keep_upto = last_nl + 1 if last_nl >= 0 else 0

    kept_data = data[:keep_upto]
    kept = count_valid_lines_bytes(kept_data)
    result["kept"] = kept
    if not torn:
        return result

    bad = path.with_name(path.name + ".bad")
    with bad.open("ab") as fh:
        fh.write(torn if torn.endswith(b"\n") else torn + b"\n")
        fh.flush()
        os.fsync(fh.fileno())
    result["quarantined"] = True

    # Truncate only the torn tail. Valid prefix stays byte-identical.
    with path.open("r+b") as fh:
        fh.truncate(keep_upto)
        fh.flush()
        os.fsync(fh.fileno())
    result["truncated"] = True
    after = path.read_bytes()
    after_kept = count_valid_lines_bytes(after)
    if after_kept < kept:
        # Refuse a rewrite that would shrink valid data: restore prefix.
        with path.open("r+b") as fh:
            fh.seek(0)
            fh.write(kept_data)
            fh.truncate(len(kept_data))
            fh.flush()
            os.fsync(fh.fileno())
        result["kept"] = kept
        result["truncated"] = False
    else:
        result["kept"] = after_kept
    return result


class HourlyAppender:
    """One append-only writer for ocim01 / nbbo_quotes / dark hourly shards."""

    def __init__(
        self,
        root: str | Path,
        *,
        quiesce_s: float = DEFAULT_QUIESCE_S,
        fsync_every: int = 1,
        max_file_bytes: int = MAX_FILE_BYTES,
    ):
        self.root = Path(root)
        self.quiesce_s = float(quiesce_s)
        self.fsync_every = max(1, int(fsync_every))
        self.max_file_bytes = int(max_file_bytes)
        self._lock = threading.Lock()
        self._handles: dict[tuple[str, str, str, int], object] = {}
        self._active: dict[tuple[str, str, str], int] = {}
        self._frozen: set[tuple[str, str, str, int]] = set()
        self._sealed: set[tuple[str, str, str, int]] = set()
        self._last_write: dict[tuple[str, str, str, int], float] = {}
        self._pending_fsync = 0
        self._writes_since_fsync = 0
        self._bytes: dict[tuple[str, str, str, int], int] = {}
        self._paths: dict[tuple[str, str, str, int], Path] = {}
        self.lines_written = 0
        self.collect_latencies = False
        self.write_latencies_ms: list[float] = []
        self._q: queue.Queue = queue.Queue()
        self._writer_stop = threading.Event()
        self._durable = 0
        self._disk_lines = 0
        self._durable_cv = threading.Condition()
        self._writer = threading.Thread(target=self._writer_loop, name="kp1-writer", daemon=True)
        self._writer.start()

    def recover_all(self) -> dict:
        stats = {"files": 0, "quarantined": 0, "kept": 0}
        today, current = et_day_hour(None, now_et())
        for stream in STREAMS:
            folder = self.root / stream
            if not folder.is_dir():
                continue
            for day_dir in folder.iterdir():
                if not day_dir.is_dir() or not DAY_RE.fullmatch(day_dir.name):
                    continue
                for path in list(day_dir.iterdir()):
                    parsed = parse_shard_name(path.name)
                    if not parsed or parsed[2] is not None:
                        continue
                    stats["files"] += 1
                    got = quarantine_torn_tail(path)
                    stats["kept"] += got["kept"]
                    if got["quarantined"]:
                        stats["quarantined"] += 1
                    key = (stream, day_dir.name, parsed[0], parsed[1])
                    compressed = path.with_name(path.name + ".zst")
                    compressed_gz = path.with_name(path.name + ".gz")
                    if compressed.is_file() or compressed_gz.is_file():
                        # Compressed sibling exists: never append to this plain
                        # name again. Late rows go to a new part file.
                        self._sealed.add(key)
                        self._frozen.add(key)
                    elif day_dir.name < today or (day_dir.name == today and parsed[0] < current):
                        self._frozen.add(key)
                    else:
                        # Current hour stays appendable after restart.
                        handle = path.open("ab")
                        self._handles[key] = handle
                        self._paths[key] = path
                        try:
                            self._bytes[key] = path.stat().st_size
                        except OSError:
                            self._bytes[key] = 0
                        slot = (stream, day_dir.name, parsed[0])
                        prev = self._active.get(slot)
                        if prev is None or parsed[1] >= prev:
                            self._active[slot] = parsed[1]
        return stats

    def _next_part(self, stream: str, day: str, hour: str) -> int:
        folder = hour_dir(self.root, stream, day)
        used: set[int] = set()
        if folder.is_dir():
            for path in folder.iterdir():
                parsed = parse_shard_name(path.name)
                if parsed and parsed[0] == hour:
                    used.add(parsed[1])
        for key in list(self._handles) + list(self._frozen) + list(self._sealed):
            if key[0] == stream and key[1] == day and key[2] == hour:
                used.add(key[3])
        part = 0
        while part in used:
            part += 1
        return part

    def _open_target(self, stream: str, day: str, hour: str):
        slot = (stream, day, hour)
        part = self._active.get(slot)
        if part is not None:
            key = (stream, day, hour, part)
            if key not in self._frozen and key not in self._sealed:
                handle = self._handles.get(key)
                path = self._paths.get(key) or (hour_dir(self.root, stream, day) / shard_name(hour, part))
                if handle is not None and self._bytes.get(key, 0) >= self.max_file_bytes:
                    self._freeze_key(key)
                elif handle is not None:
                    return key, handle, path
        part = self._next_part(stream, day, hour)
        folder = hour_dir(self.root, stream, day)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / shard_name(hour, part)
        handle = path.open("ab")
        key = (stream, day, hour, part)
        self._handles[key] = handle
        self._paths[key] = path
        try:
            self._bytes[key] = path.stat().st_size
        except OSError:
            self._bytes[key] = 0
        self._active[slot] = part
        return key, handle, path

    def _freeze_key(self, key: tuple[str, str, str, int]) -> None:
        handle = self._handles.pop(key, None)
        if handle is not None:
            try:
                handle.flush()
                os.fsync(handle.fileno())
            except Exception:
                pass
            try:
                handle.close()
            except Exception:
                pass
        self._frozen.add(key)
        self._paths.pop(key, None)
        slot = (key[0], key[1], key[2])
        if self._active.get(slot) == key[3]:
            self._active.pop(slot, None)

    def freeze_finished_hours(self, now: datetime | None = None) -> None:
        with self._lock:
            self.freeze_finished_hours_unlocked(now)

    def append(self, stream: str, rec: dict, ns: int | None) -> Path:
        day, hour = et_day_hour(ns)
        line = encode_line(rec)
        self.lines_written += 1
        self._q.put((stream, day, hour, line, time.perf_counter()))
        return hour_dir(self.root, stream, day) / shard_name(hour, 0)

    def _write_one(self, stream: str, day: str, hour: str, line: bytes) -> None:
        key, handle, path = self._open_target(stream, day, hour)
        if key in self._sealed or key in self._frozen or handle is None:
            if key in self._handles:
                self._freeze_key(key)
            key, handle, path = self._open_target(stream, day, hour)
        handle.write(line)
        self._bytes[key] = self._bytes.get(key, 0) + len(line)
        self._last_write[key] = time.monotonic()
        self._writes_since_fsync += 1
        self._disk_lines += 1

    def _fsync_open(self) -> None:
        for handle in list(self._handles.values()):
            try:
                handle.flush()
                os.fsync(handle.fileno())
            except Exception:
                pass
        self._writes_since_fsync = 0

    def _writer_loop(self) -> None:
        pending = 0
        pending_enqueued: list[float] = []
        last_sync = time.monotonic()
        while not self._writer_stop.is_set() or not self._q.empty() or pending:
            try:
                item = self._q.get(timeout=0.005)
            except queue.Empty:
                item = None
            with self._lock:
                drained = 0
                while item is not None and drained < 512:
                    stream, day, hour, line, enqueued = item
                    self._write_one(stream, day, hour, line)
                    pending += 1
                    pending_enqueued.append(enqueued)
                    self._q.task_done()
                    drained += 1
                    item = None
                    if drained < 512:
                        try:
                            item = self._q.get_nowait()
                        except queue.Empty:
                            item = None
                # If the batch limit left a fetched item, write it too. Never drop a dequeued line.
                if item is not None:
                    stream, day, hour, line, enqueued = item
                    self._write_one(stream, day, hour, line)
                    pending += 1
                    pending_enqueued.append(enqueued)
                    self._q.task_done()
                    item = None
                now = time.monotonic()
                if pending and (self._writes_since_fsync >= self.fsync_every or now - last_sync >= 0.008 or self._q.empty()):
                    self._fsync_open()
                    done = time.perf_counter()
                    if self.collect_latencies and len(self.write_latencies_ms) < 200_000:
                        for enqueued in pending_enqueued:
                            self.write_latencies_ms.append((done - enqueued) * 1000.0)
                    pending_enqueued = []
                    with self._durable_cv:
                        self._durable += pending
                        self._durable_cv.notify_all()
                    pending = 0
                    last_sync = now
            if item is None and self._writer_stop.is_set() and self._q.empty() and pending == 0:
                break

    def freeze_finished_hours_unlocked(self, now: datetime | None = None) -> None:
        stamp = now or now_et()
        today, current = et_day_hour(None, stamp)
        for key in list(self._handles):
            stream, day, hour, part = key
            if day < today or (day == today and hour < current):
                self._freeze_key(key)

    def flush(self) -> None:
        target = self.lines_written
        deadline = time.time() + 180
        while time.time() < deadline:
            if self._disk_lines >= target and self._q.empty():
                break
            time.sleep(0.001)
        with self._lock:
            # Drain anything the writer has not yet taken. Never drop a queued line.
            while True:
                try:
                    item = self._q.get_nowait()
                except queue.Empty:
                    break
                stream, day, hour, line, _enqueued = item
                self._write_one(stream, day, hour, line)
                self._q.task_done()
            self._fsync_open()
            with self._durable_cv:
                self._durable = self._disk_lines
                self._durable_cv.notify_all()

    def close(self) -> None:
        self.flush()
        self._writer_stop.set()
        self._writer.join(timeout=30.0)
        self.flush()
        with self._lock:
            for key in list(self._handles):
                self._freeze_key(key)

    def seal_ready(self, now: float | None = None) -> list[Path]:
        """Compress frozen shards that have been quiet. Never shrinks line counts."""
        stamp = time.monotonic() if now is None else now
        sealed: list[Path] = []
        with self._lock:
            candidates = list(self._frozen)
        for key in candidates:
            dest = self._seal_one(key, stamp)
            if dest is not None:
                sealed.append(dest)
        return sealed

    def _seal_one(self, key: tuple[str, str, str, int], now: float) -> Path | None:
        stream, day, hour, part = key
        folder = hour_dir(self.root, stream, day)
        plain = folder / shard_name(hour, part)
        with self._lock:
            if key in self._sealed:
                return None
            if key in self._handles:
                return None
            last = self._last_write.get(key)
            if last is not None and (now - last) < self.quiesce_s:
                return None
        if not plain.is_file():
            with self._lock:
                self._sealed.add(key)
                self._frozen.discard(key)
            return None
        # Re-check size/mtime after quiesce so a late append cannot be deleted.
        try:
            before_stat = plain.stat()
        except OSError:
            return None
        if last is None and (time.time() - before_stat.st_mtime) < self.quiesce_s:
            return None
        quarantine_torn_tail(plain)
        payload = plain.read_bytes()
        plain_lines = count_valid_lines_bytes(payload)
        blob, codec = _compress_bytes(payload)
        dest = folder / f"{plain.name}.{codec}"
        tmp = folder / f"{plain.name}.{codec}.tmp"
        try:
            with tmp.open("wb") as fh:
                fh.write(blob)
                fh.flush()
                os.fsync(fh.fileno())
            restored = _decompress_bytes(tmp.read_bytes(), codec)
            if hashlib.sha256(restored).digest() != hashlib.sha256(payload).digest():
                tmp.unlink(missing_ok=True)
                return None
            if count_valid_lines_bytes(restored) < plain_lines:
                tmp.unlink(missing_ok=True)
                return None
            _fsync_replace(tmp, dest)
            check = _decompress_bytes(dest.read_bytes(), codec)
            check_lines = count_valid_lines_bytes(check)
            if check_lines < plain_lines:
                return None
            # If plaintext grew while we compressed, keep both copies.
            try:
                after_stat = plain.stat()
            except OSError:
                after_stat = None
            if after_stat is None or after_stat.st_size != before_stat.st_size:
                return None
            after_lines = count_valid_lines_bytes(plain.read_bytes())
            if after_lines < plain_lines or check_lines < after_lines:
                return None
            plain.unlink()
            other = folder / f"{plain.name}.{'gz' if codec == 'zst' else 'zst'}"
            if other.is_file() and other != dest:
                other.unlink()
            with self._lock:
                self._sealed.add(key)
                self._frozen.discard(key)
            return dest
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            return None


def iter_stream_records(root: str | Path, stream: str, day: str | None = None):
    base = Path(root) / stream
    if not base.is_dir():
        return
    days = [base / day] if day else sorted(p for p in base.iterdir() if p.is_dir() and DAY_RE.fullmatch(p.name))
    for day_dir in days:
        if not day_dir.is_dir():
            continue
        chosen: dict[tuple[str, int], Path] = {}
        for path in day_dir.iterdir():
            parsed = parse_shard_name(path.name)
            if not parsed:
                continue
            hour, part, codec = parsed
            slot = (hour, part)
            current = chosen.get(slot)
            if codec is None:
                chosen[slot] = path
            elif current is None:
                chosen[slot] = path
        for slot in sorted(chosen):
            path = chosen[slot]
            data = read_shard_bytes(path)
            if data is None:
                continue
            if not data.endswith(b"\n") and data:
                data = data[: data.rfind(b"\n") + 1]
            for raw in data.splitlines():
                row = valid_json_line(raw)
                if row is not None:
                    yield row


def count_stream_lines(root: str | Path, stream: str, day: str | None = None) -> int:
    return sum(1 for _ in iter_stream_records(root, stream, day))


def load_event_keys(root: str | Path, stream: str, day: str | None = None) -> set[str]:
    keys: set[str] = set()
    for row in iter_stream_records(root, stream, day):
        key = row.get("event_key")
        if key:
            keys.add(str(key))
            continue
        if stream == "dark":
            keys.add(dark_event_key(row))
        elif stream == "nbbo_quotes":
            symbol, q_ns = row.get("symbol"), row.get("quote_ts")
            if symbol and q_ns is not None:
                keys.add(f"{symbol}|{int(q_ns)}")
    return keys


def dark_event_key(row: dict) -> str:
    trade_id = row.get("trade_id")
    ticker = str(row.get("ticker") or row.get("symbol") or "")
    if trade_id not in (None, ""):
        return f"id|{ticker}|{trade_id}"
    return (
        f"{ticker}|{int(row.get('ns') or 0)}|{float(row.get('price') or 0):g}|"
        f"{int(float(row.get('size') or 0))}|{row.get('exchange') or ''}"
    )
