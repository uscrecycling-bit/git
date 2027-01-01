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
        # Ten seconds of burst, never above the per-minute cap.
        self.capacity = max(1.0, min(self.per_min, self.per_min / 6.0)) if self.per_min > 0 else 0.0
        self.tokens = self.capacity
        self.reserve = self.capacity * min(0.9, max(0.0, self.reserve_share))
        self.updated = self.clock()
        self.lock = threading.Lock()
        self.acquired = 0
        self.waited_s = 0.0

    def _refill_unlocked(self) -> None:
        now = self.clock()
        elapsed = max(0.0, now - self.updated)
        self.updated = now
        if self.rate <= 0:
            return
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)

    def acquire(self, kind: str = KIND_LIVE, timeout: float | None = None) -> bool:
        if self.per_min <= 0:
            return True
        deadline = None if timeout is None else self.clock() + max(0.0, float(timeout))
        waited = 0.0
        while True:
            with self.lock:
                self._refill_unlocked()
                floor = self.reserve if kind == KIND_LIVE else 0.0
                if self.tokens >= 1.0 + floor - 1e-9:
                    self.tokens -= 1.0
                    self.acquired += 1
                    self.waited_s += waited
                    return True
                need = (1.0 + floor) - self.tokens
                wait = need / self.rate if self.rate > 0 else 0.05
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


def acquire(kind: str = KIND_LIVE, timeout: float | None = None) -> bool:
    return budget().acquire(kind, timeout=timeout)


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
