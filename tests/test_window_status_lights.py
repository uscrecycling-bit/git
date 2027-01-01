"""Status lights and /api/status: no Alpaca calls, four colors, both pages."""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.window_status import (  # noqa: E402
    AMBER,
    GRAY,
    GREEN,
    RED,
    build_status,
    install_blocked,
    session_open,
)

ET = ZoneInfo("America/New_York")
NEW = (ROOT / "scripts" / "live_window_new.html").read_text(encoding="utf-8")
OLD = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")


def _health(**extra):
    streams = {
        "opra_quotes": {"connected": True, "age_ms": 800, "last_error": ""},
        "opra_trades": {"connected": True, "age_ms": 900, "last_error": ""},
        "sip_equity": {"connected": True, "age_ms": 1200, "last_error": ""},
    }
    got = {
        "option_live": True,
        "equity_live": True,
        "alpaca_tier": {"tier": "paid", "free_tier": False},
        "streams": streams,
        "page_age_s": 0.4,
        "page_error": "",
        "option_count": 12,
    }
    got.update(extra)
    return got


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_paid_live_feeds_are_green():
    now = datetime(2026, 12, 29, 10, 0, tzinfo=ET).timestamp()
    got = build_status(_health(), now=now)
    colors = {row["id"]: row["color"] for row in got["lights"]}
    assert colors["option_quotes"] == GREEN
    assert colors["option_trades"] == GREEN
    assert colors["dark_pool"] == GREEN
    assert colors["stock_prices"] == GREEN
    assert got["tier"] == "paid"
    assert got["alpaca_requests"] == 0
    assert {row["id"] for row in got["lights"]} == {
        "option_quotes", "option_trades", "dark_pool", "stock_prices", "after_close", "watchdog",
    }


def test_free_tier_is_amber_not_green():
    now = datetime(2026, 12, 29, 10, 0, tzinfo=ET).timestamp()
    got = build_status(_health(alpaca_tier={"tier": "free", "free_tier": True}), now=now)
    colors = {row["id"]: row["color"] for row in got["lights"]}
    assert colors["option_quotes"] == AMBER
    assert colors["option_trades"] == AMBER
    assert colors["dark_pool"] == AMBER
    assert got["tier"] == "free"
    assert all(row["tier"] == "free" for row in got["lights"])


def test_disconnect_is_red_and_closed_market_is_gray():
    live = datetime(2026, 12, 29, 10, 0, tzinfo=ET).timestamp()
    health = _health()
    health["streams"]["opra_trades"] = {"connected": False, "age_ms": 40_000, "last_error": "down"}
    got = build_status(health, now=live)
    assert {row["id"]: row["color"] for row in got["lights"]}["option_trades"] == RED

    closed = datetime(2026, 12, 27, 12, 0, tzinfo=ET).timestamp()  # Sunday
    shut = build_status(_health(option_live=False, equity_live=False), now=closed)
    colors = {row["id"]: row["color"] for row in shut["lights"]}
    assert colors["option_quotes"] == GRAY
    assert colors["stock_prices"] == GRAY
    assert not session_open(datetime(2026, 12, 27, 12, 0, tzinfo=ET))


def test_status_endpoint_and_pages_show_lights(monkeypatch):
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    s = lw.server(lw.Demo(), 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        raw = opener.open(f"http://127.0.0.1:{s.server_port}/api/status", timeout=5).read()
        payload = json.loads(raw)
        assert payload["schema"] == "sqrc-window-status-v1"
        assert payload["production_weight"] == 0.0
        assert len(payload["lights"]) == 6
        assert payload["alpaca_requests"] == 0
        home = opener.open(f"http://127.0.0.1:{s.server_port}/", timeout=5).read().decode()
        old = opener.open(f"http://127.0.0.1:{s.server_port}/old", timeout=5).read().decode()
        assert 'id="lights"' in home and "/api/status" in home
        assert 'id="lights"' in old and "/api/status" in old
    finally:
        s.shutdown()
        s.server_close()
        lw.stop_data_publisher()


def test_pages_keep_direction_colors_and_show_unknown_dark_rows():
    assert ".tg.BULL" in NEW and ".tg.NEUT" in NEW and "unkq" in NEW
    assert "MID" in NEW and "darkDir" in NEW
    assert "d-mid" in OLD and "d-unk" in OLD
    assert "darkDir(r)!=='unk'" not in OLD
    assert install_blocked(datetime(2026, 12, 29, 10, 0, tzinfo=ET))
    assert not install_blocked(datetime(2027, 1, 1, 10, 0, tzinfo=ET))  # NYSE holiday
