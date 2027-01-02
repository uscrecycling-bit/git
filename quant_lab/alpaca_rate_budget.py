"""Central Alpaca REST token bucket for SQRC看盘.

Free-tier default stays at or below 180 requests/minute so the process does
not self-inflict HTTP 429. A reserved share is held for dark-pool backfill.
Observation only. PRODUCTION_WEIGHT stays 0.0. Keys are never logged.
"""
from __future__ import annotations

import os
import threading
import time

PRODUCTION_WEIGHT = 0.0

DEFAULT_PER_MIN = 180.0
DEFAULT_DARK_RESERVE = 0.25
KIND_LIVE = "live"
KIND_DARK_BACKFILL = "dark_backfill"
KIND_RECONCILE = "reconcile"

_LOCK = threading.Lock()
_BUCKET: "AlpacaRateBudget | None" = None
_KIND = threading.local()
_STATUS = {
    "http_429": 0,
    "http_409": 0,
    "last_429_at": 0.0,
    "last_409_at": 0.0,
    "last_error": "",
}


def rest_per_min() -> float:
    raw = os.environ.get("APCA_REST_PER_MIN", "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return DEFAULT_PER_MIN


def dark_reserve_share() -> float:
    raw = os.environ.get("APCA_DARK_RESERVE_SHARE", "").strip()
    if raw:
        try:
            return min(0.9, max(0.0, float(raw)))
        except ValueError:
            pass
    return DEFAULT_DARK_RESERVE


class AlpacaRateBudget:
    """Token bucket. Live traffic cannot consume the dark-pool reserve."""

    def __init__(
        self,
        per_min: float | None = None,
        reserve_share: float | None = None,
        *,
        clock=time.monotonic,
        sleeper=time.sleep,
    ):
        self.clock = clock
        self.sleeper = sleeper
        self.per_min = float(DEFAULT_PER_MIN if per_min is None else per_min)
        self.reserve_share = float(DEFAULT_DARK_RESERVE if reserve_share is None else reserve_share)
        self.rate = max(0.0, self.per_min) / 60.0
        # Small burst only. A rolling 60s window is the hard cap so the first
        # minute cannot spend capacity + one minute of refill (that was 210).
        self.capacity = max(1.0, min(8.0, self.per_min / 20.0)) if self.per_min > 0 else 0.0
        self.tokens = self.capacity
        self.reserve_n = max(0.0, self.per_min * min(0.9, max(0.0, self.reserve_share)))
        self.reserve = self.reserve_n
        self.updated = self.clock()
        self.lock = threading.Lock()
        self.acquired = 0
        self.waited_s = 0.0
        self._recent: list[tuple[float, str]] = []

    def _refill_unlocked(self) -> None:
        now = self.clock()
        elapsed = max(0.0, now - self.updated)
        self.updated = now
        cutoff = now - 60.0
        self._recent = [(t, k) for t, k in self._recent if t > cutoff]
        if self.rate <= 0:
            return
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)

    def _window_count_unlocked(self, kind: str | None = None) -> int:
        if kind is None:
            return len(self._recent)
        return sum(1 for _, k in self._recent if k == kind)

    def acquire(self, kind: str = KIND_LIVE, timeout: float | None = None) -> bool:
        if self.per_min <= 0:
            return True
        deadline = None if timeout is None else self.clock() + max(0.0, float(timeout))
        waited = 0.0
        while True:
            with self.lock:
                self._refill_unlocked()
                used = self._window_count_unlocked()
                live_cap = max(0.0, self.per_min - self.reserve_n)
                room = used < self.per_min and (kind != KIND_LIVE or self._window_count_unlocked(KIND_LIVE) < live_cap)
                if room and self.tokens >= 1.0 - 1e-9:
                    self.tokens -= 1.0
                    self.acquired += 1
                    self.waited_s += waited
                    self._recent.append((self.clock(), kind))
                    return True
                wait = 0.05
                if self._recent:
                    wait = max(0.05, 60.0 - (self.clock() - self._recent[0][0]) + 0.01)
                elif self.rate > 0:
                    wait = max(0.05, (1.0 - self.tokens) / self.rate)
            if deadline is not None and self.clock() >= deadline:
                return False
            step = min(max(wait, 0.001), 1.0)
            self.sleeper(step)
            waited += step

    def snapshot(self) -> dict:
        with self.lock:
            self._refill_unlocked()
            return {
                "per_min": self.per_min,
                "capacity": self.capacity,
                "tokens": round(self.tokens, 3),
                "reserve": self.reserve,
                "reserve_share": self.reserve_share,
                "acquired": self.acquired,
                "waited_s": round(self.waited_s, 3),
            }


def budget() -> AlpacaRateBudget:
    global _BUCKET
    with _LOCK:
        if _BUCKET is None:
            _BUCKET = AlpacaRateBudget(rest_per_min(), dark_reserve_share())
        return _BUCKET


def reset_budget_for_tests(bucket: AlpacaRateBudget | None = None) -> None:
    global _BUCKET
    with _LOCK:
        _BUCKET = bucket
        _STATUS.update(http_429=0, http_409=0, last_429_at=0.0, last_409_at=0.0, last_error="")


def current_kind() -> str:
    return str(getattr(_KIND, "kind", "") or KIND_LIVE)


def set_request_kind(kind: str | None) -> None:
    _KIND.kind = kind


class using_kind:
    def __init__(self, kind: str):
        self.kind = kind
        self.prev = None

    def __enter__(self):
        self.prev = getattr(_KIND, "kind", None)
        _KIND.kind = self.kind
        return self

    def __exit__(self, *exc):
        _KIND.kind = self.prev
        return False


def Path_read(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _shared_budget_path() -> str:
    raw = os.environ.get("SQRC_RATE_BUDGET_PATH", "").strip()
    if raw:
        return raw
    if os.environ.get("SQRC_SHARED_RATE_BUDGET", "").strip().lower() in {"1", "true", "yes", "on"}:
        home = os.environ.get("SQRC_HOME") or str(__import__("pathlib").Path.home() / "sqrc")
        return str(__import__("pathlib").Path(home) / "logs" / "alpaca-rate-budget.json")
    return ""


class _ExclusiveFileLock:
    """Cross-process exclusive lock. Windows uses msvcrt; elsewhere fcntl. Never continues unlocked."""

    def __init__(self, path: str):
        self.path = path
        self.fh = None
        self._excl_fd = None

    def __enter__(self):
        Path = __import__("pathlib").Path
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        deadline = time.time() + 30.0
        unsupported = False
        while True:
            try:
                self.fh = open(self.path, "a+b")
                if os.name == "nt":
                    import msvcrt
                    self.fh.seek(0)
                    # LK_LOCK retries for about 10 seconds, then raises. Contention is not "unsupported".
                    msvcrt.locking(self.fh.fileno(), msvcrt.LK_LOCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX)
                return self
            except ImportError:
                unsupported = True
                break
            except OSError as exc:
                if self.fh is not None:
                    try:
                        self.fh.close()
                    except Exception:
                        pass
                    self.fh = None
                err = getattr(exc, "errno", None)
                # Contention: EACCES, EAGAIN, EDEADLK, EWOULDBLOCK. Retry until the deadline.
                if err in {11, 13, 35, 36} or os.name == "nt":
                    if time.time() > deadline:
                        raise TimeoutError("rate budget lock timeout") from exc
                    time.sleep(0.02)
                    continue
                unsupported = True
                break
        if not unsupported:
            raise TimeoutError("rate budget lock timeout")
        return self._enter_excl(deadline)

    def _enter_excl(self, deadline: float):
        """Fallback only when the platform lock call itself is unavailable."""
        excl = self.path + ".excl"
        while True:
            try:
                self._excl_fd = os.open(excl, os.O_CREAT | os.O_EXCL | os.O_RDWR)
                os.write(self._excl_fd, f"{os.getpid()} {time.time()}".encode())
                return self
            except FileExistsError:
                if self._excl_stale(excl):
                    try:
                        os.unlink(excl)
                    except OSError:
                        pass
                    continue
                if time.time() > deadline:
                    raise TimeoutError("rate budget lock timeout")
                time.sleep(0.02)

    def _excl_stale(self, excl: str) -> bool:
        try:
            raw = Path_read(excl)
            pid = int(str(raw).split()[0])
            age = time.time() - os.path.getmtime(excl)
        except Exception:
            try:
                return (time.time() - os.path.getmtime(excl)) > 30
            except OSError:
                return False
        if age <= 30:
            return False
        try:
            os.kill(pid, 0)
            return False
        except OSError:
            return True

    def __exit__(self, *exc):
        if self.fh is not None:
            try:
                if os.name == "nt":
                    import msvcrt
                    self.fh.seek(0)
                    msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                self.fh.close()
            except Exception:
                pass
        if self._excl_fd is not None:
            try:
                os.close(self._excl_fd)
            except Exception:
                pass
            try:
                os.unlink(self.path + ".excl")
            except OSError:
                pass
        return False


def _shared_acquire(kind: str) -> None:
    """Cross-process sliding window. All processes together stay at or below the cap."""
    path = _shared_budget_path()
    if not path:
        return
    import json
    cap = rest_per_min()
    lock_path = path + ".lock"
    Path = __import__("pathlib").Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    while True:
        with _ExclusiveFileLock(lock_path):
            now = time.time()
            try:
                recent = json.loads(Path(path).read_text(encoding="utf-8"))
            except Exception:
                recent = []
            recent = [t for t in recent if isinstance(t, (int, float)) and t > now - 60.0]
            if len(recent) < cap:
                recent.append(now)
                tmp = f"{path}.{os.getpid()}.tmp"
                Path(tmp).write_text(json.dumps(recent), encoding="utf-8")
                os.replace(tmp, path)
                return
            wait = max(0.05, 60.0 - (now - recent[0]) + 0.01)
        time.sleep(min(wait, 1.0))


def acquire(kind: str = KIND_LIVE, timeout: float | None = None) -> bool:
    ok = budget().acquire(kind, timeout=timeout)
    if ok:
        _shared_acquire(kind)
    return ok


def note_http_status(status: int, detail: str = "") -> None:
    now = time.time()
    text = str(detail or "")[:160]
    with _LOCK:
        if int(status) == 429:
            _STATUS["http_429"] = int(_STATUS["http_429"]) + 1
            _STATUS["last_429_at"] = now
            _STATUS["last_error"] = text or "HTTP 429"
        elif int(status) == 409:
            _STATUS["http_409"] = int(_STATUS["http_409"]) + 1
            _STATUS["last_409_at"] = now
            _STATUS["last_error"] = text or "HTTP 409"


def status_snapshot() -> dict:
    with _LOCK:
        out = dict(_STATUS)
    out["budget"] = budget().snapshot()
    out["production_weight"] = PRODUCTION_WEIGHT
    return out
