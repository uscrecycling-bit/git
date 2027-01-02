"""Watchdog classifies content freshness, 409/429, freeze, and py-spy failure."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from window_watchdog import classify, market_hours, py_spy_dump, restart_window  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

ET = ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 31, 12, 16, tzinfo=ET)


def _health(**extra):
    # Real /api/stream_health shape from Tape.stream_health.
    base = {
        "ok": True,
        "page_age_s": 1.0,
        "option_live": True,
        "opt_day": "2026-12-31",
        "option_day": "2026-12-31",
        "option_rows": 12,
        "option_index_ok": True,
        "rate_limited": False,
        "rate_budget": {"http_429": 0, "last_429_at": 0},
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
        clock=lambda: 200,
    )
    assert got["status"] == "empty_book"
    assert got["restart"] is True
    assert PRODUCTION_WEIGHT == 0.0


def test_409_explains_stale_data_but_not_a_frozen_page():
    stale_feed = classify(
        _health(opra_entitlement=True, streams={"opra_trades": {"age_ms": 90_000, "last_error": "opra_error_409"}}),
        port_ok=True,
        now=NOW,
        started_at=0,
        clock=lambda: 200,
    )
    assert stale_feed["status"] == "entitlement"
    assert stale_feed["restart"] is False
    frozen_page = classify(
        _health(
            opra_entitlement=True,
            page_age_s=45.0,
            streams={"opra_trades": {"age_ms": 90_000, "last_error": "opra_error_409"}},
        ),
        port_ok=True,
        now=NOW,
        started_at=0,
        clock=lambda: 200,
    )
    assert frozen_page["status"] == "frozen"
    assert frozen_page["restart"] is True


def test_429_is_rate_limit_not_freeze():
    got = classify(
        _health(rate_limited=True, page_age_s=2.0),
        port_ok=True,
        now=NOW,
        started_at=0,
        clock=lambda: 200,
    )
    assert got["status"] == "rate_limit"
    assert got["restart"] is False


def test_stale_page_during_market_hours_is_frozen():
    got = classify(
        _health(page_age_s=45.0),
        port_ok=True,
        now=NOW,
        started_at=0,
        clock=lambda: 200,
    )
    assert got["status"] == "frozen"
    assert got["restart"] is True


def test_down_when_health_unreachable_after_grace():
    got = classify(None, port_ok=False, now=NOW, started_at=0, clock=lambda: 200)
    assert got["status"] == "down"
    assert got["restart"] is True


def test_port_down_during_startup_grace_does_not_restart():
    got = classify(None, port_ok=False, now=NOW, started_at=100, clock=lambda: 120)
    assert got["status"] == "starting"
    assert got["restart"] is False


def test_watchdog_reads_opt_day_from_real_payload():
    got = classify(
        _health(option_day=None, opt_day="2026-12-31", option_rows=0, page_age_s=45.0),
        port_ok=True,
        now=NOW,
        started_at=0,
        clock=lambda: 200,
    )
    assert got["status"] in {"empty_book", "frozen"}
    assert got["restart"] is True


def test_early_close_is_not_market_hours_after_13():
    early = datetime(2026, 11, 27, 13, 30, tzinfo=ET)
    assert market_hours(early) is False
    assert market_hours(datetime(2026, 11, 27, 12, 0, tzinfo=ET)) is True


def test_restart_window_does_not_start_crypto(tmp_path, monkeypatch):
    seen = {}

    def fake_popen(args, **kw):
        seen["args"] = args
        seen["cwd"] = kw.get("cwd")
        return None

    monkeypatch.setattr("window_watchdog.subprocess.Popen", fake_popen)
    restart_window(tmp_path, 8765)
    joined = " ".join(str(x) for x in seen.get("args") or [])
    assert "live_window.py" in joined
    assert "crypto_recorder" not in joined
    assert "window.ps1" not in joined


def test_py_spy_attach_failure_is_graceful(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("py-spy")

    monkeypatch.setattr("window_watchdog.subprocess.run", boom)
    msg = py_spy_dump(1234, tmp_path / "dump.txt")
    assert "py-spy attach failed" in msg
