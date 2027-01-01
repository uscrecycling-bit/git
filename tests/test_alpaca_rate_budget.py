"""Central Alpaca REST token bucket: free-tier default, dark-pool reserve."""
from __future__ import annotations

from quant_lab.alpaca_rate_budget import (
    KIND_DARK_BACKFILL,
    KIND_LIVE,
    AlpacaRateBudget,
    acquire,
    reset_budget_for_tests,
    rest_per_min,
    status_snapshot,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT


def test_default_rate_is_safe_for_free_tier(monkeypatch):
    monkeypatch.delenv("APCA_REST_PER_MIN", raising=False)
    assert rest_per_min() <= 180
    assert PRODUCTION_WEIGHT == 0.0


def test_live_cannot_consume_dark_pool_reserve():
    clock = {"t": 0.0}
    bucket = AlpacaRateBudget(60, 0.5, clock=lambda: clock["t"], sleeper=lambda s: clock.__setitem__("t", clock["t"] + s))
    taken = 0
    while bucket.acquire(KIND_LIVE, timeout=0):
        taken += 1
        if taken > 80:
            break
    assert taken <= 30
    clock["t"] += 1.0
    assert bucket.acquire(KIND_DARK_BACKFILL, timeout=0) is True


def test_any_sixty_second_window_stays_at_or_under_cap():
    clock = {"t": 0.0}
    bucket = AlpacaRateBudget(180, 0.0, clock=lambda: clock["t"], sleeper=lambda s: clock.__setitem__("t", clock["t"] + s))
    times = []
    while clock["t"] <= 60.0:
        if bucket.acquire(KIND_DARK_BACKFILL, timeout=0):
            times.append(clock["t"])
        else:
            clock["t"] += 0.05
    assert len(times) <= 180


def test_status_snapshot_records_429():
    reset_budget_for_tests(AlpacaRateBudget(180, 0.25))
    from quant_lab.alpaca_rate_budget import note_http_status

    note_http_status(429, "HTTP 429")
    snap = status_snapshot()
    assert snap["http_429"] == 1
    assert snap["production_weight"] == 0.0
    reset_budget_for_tests()


def test_acquire_uses_process_budget():
    reset_budget_for_tests(AlpacaRateBudget(0))  # 0 disables limiting
    assert acquire() is True
    reset_budget_for_tests()
