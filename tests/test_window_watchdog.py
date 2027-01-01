"""Watchdog classifies content freshness, 409/429, freeze, and py-spy failure."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from window_watchdog import classify, py_spy_dump  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

ET = ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 31, 12, 16, tzinfo=ET)


def _health(**extra):
    base = {
        "ok": True,
        "page_age_s": 1.0,
        "option_live": True,
        "option_day": "2026-12-31",
        "option_rows": 12,
        "option_index_ok": True,
        "streams": {"opra_trades": {"age_ms": 800, "last_error": ""}},
    }
    base.update(extra)
    return base


def test_port_only_is_not_enough_when_index_failed():
    got = classify(
        _health(option_rows=0, option_index_ok=False, page_age_s=1.0),
        port_ok=True,
        now=NOW,
        started_at=0,
        clock=lambda: 120,
    )
    assert got["status"] == "empty_book"
    assert got["restart"] is True
    assert PRODUCTION_WEIGHT == 0.0


def test_409_is_entitlement_not_freeze():
    got = classify(
        _health(opra_entitlement=True, streams={"opra_trades": {"age_ms": 90_000, "last_error": "opra_error_409"}}),
        port_ok=True,
        now=NOW,
        started_at=0,
        clock=lambda: 120,
    )
    assert got["status"] == "entitlement"
    assert got["restart"] is False


def test_429_is_rate_limit_not_freeze():
    got = classify(
        _health(rate_limited=True, page_age_s=2.0),
        port_ok=True,
        now=NOW,
        started_at=0,
        clock=lambda: 120,
    )
    assert got["status"] == "rate_limit"
    assert got["restart"] is False


def test_stale_page_during_market_hours_is_frozen():
    got = classify(
        _health(page_age_s=45.0),
        port_ok=True,
        now=NOW,
        started_at=0,
        clock=lambda: 120,
    )
    assert got["status"] == "frozen"
    assert got["restart"] is True


def test_down_when_health_unreachable():
    got = classify(None, port_ok=False, now=NOW, started_at=0, clock=lambda: 120)
    assert got["status"] == "down"
    assert got["restart"] is True


def test_py_spy_attach_failure_is_graceful(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("py-spy")

    monkeypatch.setattr("window_watchdog.subprocess.run", boom)
    msg = py_spy_dump(1234, tmp_path / "dump.txt")
    assert "py-spy attach failed" in msg
