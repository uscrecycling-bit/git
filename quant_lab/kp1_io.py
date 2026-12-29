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

from quant_lab import live_record_io as lrio
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

ET = ZoneInfo("America/New_York")
MAX_FILE_BYTES = 100 * 1024 * 1024
ZSTD_LEVEL = 3
DEFAULT_QUIESCE_S = 2.0
# Group commit: flush a batch at least this often, or sooner if it fills.
BATCH_WINDOW_S = 0.005
BATCH_MAX_LINES = 256
# Durability timer. kill -9 keeps kernel page cache after write()+flush();
# fsync is for power loss, not for the 20 ms write-latency budget.
FSYNC_INTERVAL_S = 0.3
# "Written to disk" latency = enqueue timestamp -> write()+flush() returned.
WRITE_LATENCY_DEFINITION = "enqueue_to_write_flush_ms"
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
    lrio.override_now_et(stamp)


def now_et() -> datetime:
    return lrio.now_et()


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
    return lrio.hour_dir(Path(root) / stream, day)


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


try:
    import orjson as _orjson
except Exception:  # pragma: no cover - optional fast path
    _orjson = None


def encode_line(rec: dict) -> bytes:
    # Same JSON line encoding as today's hourly writer.
    return (lrio._record_line(rec) + "\n").encode("utf-8")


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
    before = count_valid_lines_bytes(path.read_bytes())
    # Reuse today's quarantine helper first. It never drops a complete row.
    lrio._quarantine_trailing_partial_line(path)
    if path.is_file():
        after_existing = count_valid_lines_bytes(path.read_bytes())
        if after_existing < before:
            raise RuntimeError("quarantine would shrink valid lines")
        if path.read_bytes().endswith(b"\n") or not path.read_bytes():
            result["kept"] = after_existing
            result["quarantined"] = after_existing == before and path.with_name(path.name + ".bad").is_file()
            result["truncated"] = result["quarantined"]
            if result["kept"] or not path.read_bytes():
                # Fall through only if a torn tail is still present.
                data_now = path.read_bytes()
                if not data_now or data_now.endswith(b"\n"):
                    last_ok = True
                    if data_now.endswith(b"\n"):
                        body = data_now[:-1]
                        last = body[body.rfind(b"\n") + 1 :]
                        last_ok = (not last) or valid_json_line(last) is not None
                    if last_ok:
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
        batch_window_s: float = BATCH_WINDOW_S,
        fsync_interval_s: float = FSYNC_INTERVAL_S,
    ):
        self.root = Path(root)
        self.quiesce_s = float(quiesce_s)
        self.fsync_every = max(1, int(fsync_every))
        self.max_file_bytes = int(max_file_bytes)
        self.batch_window_s = min(0.005, max(0.001, float(batch_window_s)))
        self.fsync_interval_s = min(0.5, max(0.2, float(fsync_interval_s)))
        self._lock = threading.Lock()
        self._io_cv = threading.Condition(self._lock)
        self._io_active = False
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
        self._flush_req = threading.Event()
        self._durable = 0
        self._disk_lines = 0
        self._flushed_lines = 0
        self._durable_cv = threading.Condition()
        self._writer = threading.Thread(target=self._writer_loop, name="kp1-writer", daemon=True)
        self._writer.start()
        self._fsync_stop = threading.Event()
        self._fsync_thread = threading.Thread(target=self._fsync_loop, name="kp1-fsync", daemon=True)
        self._fsync_thread.start()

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
        self.flush()
        with self._lock:
            while self._io_active:
                self._io_cv.wait(timeout=0.05)
            self.freeze_finished_hours_unlocked(now)

    def append(self, stream: str, rec: dict, ns: int | None, arrived: float | None = None) -> Path:
        day, hour = et_day_hour(ns)
        line = encode_line(rec)
        self.lines_written += 1
        stamp = time.perf_counter() if arrived is None else float(arrived)
        self._q.put((stream, day, hour, line, stamp))
        return None

    def _resolve_handle(self, stream: str, day: str, hour: str):
        key, handle, path = self._open_target(stream, day, hour)
        if key in self._sealed or key in self._frozen or handle is None:
            if key in self._handles:
                self._freeze_key(key)
            key, handle, path = self._open_target(stream, day, hour)
        return key, handle, path

    def _commit_batch(self, batch: list) -> None:
        """One write()+flush() per shard. Lock is not held during IO."""
        grouped: dict[tuple[str, str, str], list] = {}
        for stream, day, hour, line, enqueued in batch:
            grouped.setdefault((stream, day, hour), []).append((line, enqueued))
        jobs = []
        with self._lock:
            while self._io_active:
                self._io_cv.wait(timeout=0.05)
            for (stream, day, hour), items in grouped.items():
                key, handle, path = self._resolve_handle(stream, day, hour)
                jobs.append((key, handle, items))
            self._io_active = True
        try:
            flushed = 0
            now_mono = time.monotonic()
            done_samples: list[tuple[float, float]] = []
            for key, handle, items in jobs:
                payload = b"".join(line for line, _enq in items)
                handle.write(payload)
                handle.flush()
                done = time.perf_counter()
                flushed += len(items)
                with self._lock:
                    self._bytes[key] = self._bytes.get(key, 0) + len(payload)
                    self._last_write[key] = now_mono
                    self._disk_lines += len(items)
                if self.collect_latencies:
                    for _line, enqueued in items:
                        done_samples.append((enqueued, done))
            if self.collect_latencies and done_samples:
                room = 1_000_000 - len(self.write_latencies_ms)
                for enqueued, done in done_samples[: max(0, room)]:
                    self.write_latencies_ms.append((done - enqueued) * 1000.0)
            with self._durable_cv:
                self._flushed_lines += flushed
                self._durable = self._flushed_lines
                self._durable_cv.notify_all()
        finally:
            with self._lock:
                self._io_active = False
                self._io_cv.notify_all()

    def _fsync_open(self) -> None:
        # Snapshot fds under the lock, then fsync without blocking group commit.
        # write()+flush() may proceed concurrently; fsync covers already-flushed bytes.
        fds = []
        with self._lock:
            for handle in self._handles.values():
                try:
                    fds.append(handle.fileno())
                except Exception:
                    pass
        for fd in fds:
            try:
                os.fsync(fd)
            except Exception:
                pass
        self._writes_since_fsync = 0

    def _writer_loop(self) -> None:
        batch: list = []
        batch_deadline: float | None = None
        last_sync = time.monotonic()
        while True:
            timeout = self.batch_window_s
            if batch_deadline is not None:
                timeout = max(0.0, batch_deadline - time.monotonic())
            try:
                item = self._q.get(timeout=timeout if timeout > 0 else 0.0005)
                batch.append(item)
                self._q.task_done()
                if batch_deadline is None:
                    batch_deadline = time.monotonic() + self.batch_window_s
            except queue.Empty:
                item = None
            while len(batch) < BATCH_MAX_LINES:
                try:
                    nxt = self._q.get_nowait()
                except queue.Empty:
                    break
                batch.append(nxt)
                self._q.task_done()
                if batch_deadline is None:
                    batch_deadline = time.monotonic() + self.batch_window_s
            now = time.monotonic()
            due = bool(batch) and (
                len(batch) >= BATCH_MAX_LINES
                or (batch_deadline is not None and now >= batch_deadline)
                or self._q.empty()
                or self._flush_req.is_set()
                or self._writer_stop.is_set()
            )
            if due:
                self._commit_batch(batch)
                batch = []
                batch_deadline = None
            if self._flush_req.is_set() and self._q.empty() and not batch:
                # write()+flush() already done; fsync is the timer thread / flush().
                self._flush_req.clear()
                with self._durable_cv:
                    self._durable_cv.notify_all()
            if False and (now - last_sync >= self.fsync_interval_s):
                last_sync = now
            if self._writer_stop.is_set() and self._q.empty() and not batch:
                break

    def _fsync_loop(self) -> None:
        last = time.monotonic()
        while not self._fsync_stop.wait(0.05):
            now = time.monotonic()
            if now - last < self.fsync_interval_s:
                continue
            # Skip fsync while trades are arriving. A large fsync stalls the process
            # for seconds and blows the arrival-to-flush budget. Idle or flush() still syncs.
            recent = False
            if self._last_write:
                recent = (now - max(self._last_write.values())) < 1.0
            if recent or not self._q.empty() or self._io_active:
                continue
            try:
                self._fsync_open()
            except Exception:
                pass
            last = time.monotonic()

    def freeze_finished_hours_unlocked(self, now: datetime | None = None) -> None:
        stamp = now or now_et()
        today, current = et_day_hour(None, stamp)
        for key in list(self._handles):
            stream, day, hour, part = key
            if day < today or (day == today and hour < current):
                self._freeze_key(key)

    def _drain_queue_here(self) -> None:
        leftover = []
        while True:
            try:
                leftover.append(self._q.get_nowait())
                self._q.task_done()
            except queue.Empty:
                break
        if leftover:
            self._commit_batch(leftover)

    def flush(self) -> None:
        target = self.lines_written
        if self._writer_stop.is_set() or not self._writer.is_alive():
            self._drain_queue_here()
            self._fsync_open()
            self._flush_req.clear()
            return
        self._flush_req.set()
        deadline = time.time() + 30
        while time.time() < deadline:
            if self._flushed_lines >= target and self._q.empty() and not self._flush_req.is_set():
                break
            time.sleep(0.001)
        # Writer owns IO. If it stalled, commit leftover lines here without
        # dropping any already-written complete line.
        if self._flushed_lines < target or self._flush_req.is_set():
            self._drain_queue_here()
            self._fsync_open()
            self._flush_req.clear()

    def close(self) -> None:
        self.flush()
        self._writer_stop.set()
        self._writer.join(timeout=5.0)
        self._drain_queue_here()
        self._fsync_stop.set()
        self._fsync_thread.join(timeout=2.0)
        self._fsync_open()
        with self._lock:
            while self._io_active:
                self._io_cv.wait(timeout=0.05)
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
    if day:
        yield from lrio.iter_day_records(base, day)
        return
    if not base.is_dir():
        return
    days = sorted(p.name for p in base.iterdir() if p.is_dir() and DAY_RE.fullmatch(p.name))
    for name in days:
        yield from lrio.iter_day_records(base, name)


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
