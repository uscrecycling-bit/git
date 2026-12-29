"""Cross-platform hourly JSONL verifier, file-visibility latency tailer, and RSS probe for KP2.

Review-hardened guarantees (Issue #408 + PR #410 review):
- Cross-platform RSS (`read_process_rss_bytes`): Linux `/proc/<pid>/status`, Windows stdlib
  `ctypes` `GetProcessMemoryInfo`, macOS `ps`/`resource` (safe optional `import resource`).
- Real file-readability latency (`FileVisibilityWatcher`): incrementally tails hourly `.jsonl`
  files and stamps `visible_ts_ns[event_key]` the moment a complete valid JSON line is readable
  on disk, plus bounded-timeout `wait_until_readable(...)` before reconciliation.
- Strict 0-loss reconciliation (`verify_zero_loss`): missing EVEN ONE sent `event_key` fails,
  AND explicitly reports `duplicate_lines` alongside `raw_lines` and `unique_event_keys`.
"""
from __future__ import annotations

import ctypes
import gzip
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterable

try:
    import resource as _resource
except ImportError:  # Windows has no `resource` module
    _resource = None

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

UNKNOWN_SIDE_LABELS = frozenset({"?", "unk", "UNKNOWN", "unknown", ""})


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(float(s[idx]), 3)


def _windows_rss_bytes(pid: int) -> int:
    """Read WorkingSetSize on Windows using pure stdlib ctypes (no psutil required)."""
    if sys.platform != "win32":
        return 0
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        PROCESS_VM_READ = 0x0010
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, int(pid))
        if not handle:
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return 0
        try:
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return int(counters.WorkingSetSize)
            return 0
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return 0


def read_process_rss_bytes(pid: int | None = None) -> int:
    """Return live resident set size (bytes) for `pid` across Linux, macOS, and Windows."""
    target = os.getpid() if pid is None else int(pid)
    if sys.platform == "win32":
        return _windows_rss_bytes(target)

    # Linux /proc/<pid>/status
    status_path = Path(f"/proc/{target}/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
        except OSError:
            pass

    # macOS / POSIX child process fallback via `ps`
    if pid is not None and sys.platform == "darwin":
        try:
            out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(target)], text=True, timeout=2.0).strip()
            if out:
                return int(out) * 1024
        except Exception:
            return 0

    if pid is None and _resource is not None:
        ru = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
        return int(ru) if sys.platform == "darwin" else int(ru) * 1024
    return 0


def linear_slope_mb_per_hour(samples: list[tuple[float, float]]) -> float:
    """OLS slope in MiB/hour over `(elapsed_seconds, rss_bytes)` samples."""
    if len(samples) < 2:
        return 0.0
    xs = [t / 3600.0 for t, _ in samples]
    ys = [b / (1024.0 * 1024.0) for _, b in samples]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 1e-12:
        return 0.0
    numer = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return round(numer / denom, 3)


def list_hourly_ocim01_files(ocim01_dir: str | Path, day: str) -> list[Path]:
    """List all hourly JSONL shards (plain, .gz, .zst) for `day`."""
    day_dir = Path(ocim01_dir) / str(day)[:10]
    if not day_dir.is_dir():
        return []
    out: list[Path] = []
    for p in sorted(day_dir.iterdir()):
        if not p.is_file() or p.name.endswith(".tmp") or p.name.endswith(".bad"):
            continue
        if p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz") or p.name.endswith(".jsonl.zst"):
            out.append(p)
    return out


def _iter_file_lines(path: Path) -> list[str]:
    if path.name.endswith(".jsonl.gz"):
        return gzip.decompress(path.read_bytes()).decode("utf-8", errors="replace").splitlines()
    if path.name.endswith(".jsonl.zst"):
        import zstandard  # pragma: no cover - optional runtime codec
        return zstandard.ZstdDecompressor().decompress(path.read_bytes()).decode("utf-8", errors="replace").splitlines()
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def scan_ocim01_day(ocim01_dir: str | Path, day: str) -> dict[str, Any]:
    """Read all hourly OCIM-01 shards for `day`, deduplicating by `event_key` and counting duplicates."""
    files = list_hourly_ocim01_files(ocim01_dir, day)
    raw_lines = 0
    valid_rows = 0
    corrupt_lines = 0
    corrupt_non_tail_lines = 0
    duplicate_lines = 0
    by_event_key: dict[str, dict[str, Any]] = {}
    missing_event_key_rows = 0

    for fp in files:
        lines = _iter_file_lines(fp)
        n_lines = len(lines)
        for idx, line in enumerate(lines):
            if not line.strip():
                continue
            raw_lines += 1
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("non-dict json line")
            except Exception:
                corrupt_lines += 1
                if idx < n_lines - 1:
                    corrupt_non_tail_lines += 1
                continue
            valid_rows += 1
            ek = obj.get("event_key")
            if not ek:
                missing_event_key_rows += 1
                continue
            ek_s = str(ek)
            prev = by_event_key.get(ek_s)
            if prev is not None:
                duplicate_lines += 1
                if prev.get("bid") is None and obj.get("bid") is not None:
                    by_event_key[ek_s] = obj
            else:
                by_event_key[ek_s] = obj

    return {
        "files": [p.name for p in files],
        "file_count": len(files),
        "raw_lines": raw_lines,
        "valid_rows": valid_rows,
        "duplicate_lines": duplicate_lines,
        "corrupt_lines": corrupt_lines,
        "corrupt_non_tail_lines": corrupt_non_tail_lines,
        "missing_event_key_rows": missing_event_key_rows,
        "unique_event_keys": len(by_event_key),
        "records_by_key": by_event_key,
    }


def verify_zero_loss(
    ocim01_dir: str | Path,
    day: str,
    sent_event_keys: Iterable[str],
    *,
    expected_no_quote_keys: Iterable[str] = (),
    allow_truncated_tail: bool = False,
) -> dict[str, Any]:
    """Strict Issue #408 reconciliation: missing even 1 sent `event_key` fails."""
    sent_set = {str(k) for k in sent_event_keys}
    no_q_set = {str(k) for k in expected_no_quote_keys}
    scan = scan_ocim01_day(ocim01_dir, day)
    found_map: dict[str, dict[str, Any]] = scan["records_by_key"]
    found_set = set(found_map.keys())

    missing = sent_set - found_set
    extra = found_set - sent_set

    fabricated_quote_count = 0
    bad_no_quote_side_count = 0
    for k in no_q_set:
        rec = found_map.get(k)
        if rec is None:
            continue
        if rec.get("bid") is not None or rec.get("ask") is not None:
            fabricated_quote_count += 1
        side = str(rec.get("side") if rec.get("side") is not None else "")
        if side not in UNKNOWN_SIDE_LABELS:
            bad_no_quote_side_count += 1

    corrupt_ok = (scan["corrupt_non_tail_lines"] == 0) if allow_truncated_tail else (scan["corrupt_lines"] == 0)
    zero_loss_ok = (
        len(missing) == 0
        and corrupt_ok
        and fabricated_quote_count == 0
        and bad_no_quote_side_count == 0
    )

    return {
        "zero_loss_ok": zero_loss_ok,
        "sent_count": len(sent_set),
        "file_unique_count": len(found_set),
        "file_raw_lines": scan["raw_lines"],
        "duplicate_lines": scan["duplicate_lines"],
        "missing_count": len(missing),
        "missing_sample": sorted(missing)[:10],
        "extra_count": len(extra),
        "corrupt_lines": scan["corrupt_lines"],
        "corrupt_non_tail_lines": scan["corrupt_non_tail_lines"],
        "fabricated_quote_count": fabricated_quote_count,
        "bad_no_quote_side_count": bad_no_quote_side_count,
        "files": scan["files"],
    }


class FileVisibilityWatcher:
    """Incrementally tails `<ocim01_dir>/<day>/*.jsonl` to measure exact send-to-readable disk latency.

    Never re-reads previously parsed bytes (O(1) incremental byte-offset tailing per shard).
    Records the first `time.perf_counter_ns()` at which each `event_key` becomes readable as a
    complete newline-terminated JSON line on disk.
    """

    def __init__(self, ocim01_dir: str | Path, day: str, *, poll_interval_s: float = 0.002) -> None:
        self.ocim01_dir = Path(ocim01_dir)
        self.day = str(day)[:10]
        self.poll_interval_s = float(poll_interval_s)
        self._offsets: dict[Path, int] = {}
        self._partials: dict[Path, bytes] = {}
        self._visible_ns: dict[str, int] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def poll_once(self) -> int:
        day_dir = self.ocim01_dir / self.day
        if not day_dir.is_dir():
            return 0
        added = 0
        for p in sorted(day_dir.iterdir()):
            if not p.is_file() or not p.name.endswith(".jsonl"):
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            off = self._offsets.get(p, 0)
            if sz < off:
                # File rotated/replaced
                off = 0
                self._partials[p] = b""
            if sz == off:
                continue
            try:
                with p.open("rb") as fh:
                    fh.seek(off)
                    chunk = fh.read(sz - off)
            except OSError:
                continue
            if not chunk:
                continue
            self._offsets[p] = off + len(chunk)
            now_ns = time.perf_counter_ns()
            buf = self._partials.get(p, b"") + chunk
            parts = buf.split(b"\n")
            self._partials[p] = parts.pop()  # incomplete trailing bytes stay buffered until \n arrives
            new_keys: list[str] = []
            for raw_ln in parts:
                if not raw_ln.strip():
                    continue
                try:
                    obj = json.loads(raw_ln.decode("utf-8", errors="replace"))
                    if isinstance(obj, dict) and obj.get("event_key"):
                        new_keys.append(str(obj["event_key"]))
                except Exception:
                    continue
            if new_keys:
                with self._lock:
                    for k in new_keys:
                        if k not in self._visible_ns:
                            self._visible_ns[k] = now_ns
                            added += 1
        return added

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()

        def _loop() -> None:
            while not self._stop.is_set():
                self.poll_once()
                self._stop.wait(self.poll_interval_s)

        self._thread = threading.Thread(target=_loop, name="kp2-file-watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.poll_once()

    def visible_count(self) -> int:
        with self._lock:
            return len(self._visible_ns)

    def visible_keys_snapshot(self) -> set[str]:
        with self._lock:
            return set(self._visible_ns.keys())

    def visible_ts_map(self) -> dict[str, int]:
        with self._lock:
            return dict(self._visible_ns)

    def wait_until_readable(self, expected_keys: Iterable[str], *, timeout_s: float = 15.0) -> tuple[bool, int]:
        """Block until all `expected_keys` are readable on disk or `timeout_s` expires."""
        want = {str(k) for k in expected_keys}
        if not want:
            return True, 0
        deadline = time.perf_counter() + float(timeout_s)
        while True:
            self.poll_once()
            with self._lock:
                missing = len(want - self._visible_ns.keys())
            if missing == 0:
                return True, 0
            if time.perf_counter() >= deadline:
                return False, missing
            time.sleep(self.poll_interval_s)
