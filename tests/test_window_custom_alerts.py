"""Custom alerts: defaults, match, dedupe, rate-limit, no history push, Discord channel lock."""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.window_alerts import (  # noqa: E402
    DISCORD_CHANNEL_ID,
    WATCHLIST,
    AlertEngine,
    default_config,
    is_history_row,
    load_config,
    match_rule,
    post_discord,
    save_config,
)

NEW = (ROOT / "scripts" / "live_window_new.html").read_text(encoding="utf-8")


def test_defaults_cover_watchlist_and_thresholds():
    cfg = default_config()
    assert tuple(cfg["watchlist"]) == WATCHLIST
    by = {(r["symbol"], r["type"]): r["threshold"] for r in cfg["rules"]}
    assert by[("QQQ", "option_large")] == 1_000_000
    assert by[("QQQ", "option_unusual")] == 10_000_000
    assert by[("NVDA", "option_large")] == 250_000
    assert by[("NVDA", "option_unusual")] == 1_000_000
    assert by[("SPY", "dark_large")] == 1_000_000
    assert by[("SPY", "dark_unusual")] == 10_000_000
    assert PRODUCTION_WEIGHT == 0.0
    assert DISCORD_CHANNEL_ID == "1578609842476552385"


def test_match_direction_and_amount():
    rule = {"symbol": "NVDA", "type": "option_large", "threshold": 250_000, "direction": "BULL", "enabled": True}
    bull = {"ticker": "NVDA", "money": 300_000, "flow": {"badge": "BULL"}}
    bear = {"ticker": "NVDA", "money": 300_000, "flow": {"badge": "BEAR"}}
    small = {"ticker": "NVDA", "money": 100_000, "flow": {"badge": "BULL"}}
    assert match_rule(rule, bull, option=True)
    assert not match_rule(rule, bear, option=True)
    assert not match_rule(rule, small, option=True)
    dark = {"symbol": "SPY", "type": "dark_large", "threshold": 1_000_000, "direction": "BUY", "enabled": True}
    assert match_rule(dark, {"ticker": "SPY", "money": 2_000_000, "dark": {"dir": "buy"}}, option=False)
    assert not match_rule(dark, {"ticker": "SPY", "money": 2_000_000, "dark": {"dir": "sell"}}, option=False)


def test_seed_dedupe_history_and_rate_limit():
    engine = AlertEngine(push_per_min=2)
    cfg = default_config()
    now = time.time()
    live = {
        "options": [{"id": 1, "ticker": "QQQ", "money": 2_000_000, "ns": int(now * 1e9), "flow": {"badge": "BULL"}, "time": "10:00:00"}],
        "dark": [],
    }
    engine.seed({"options": [], "dark": []})
    first = engine.evaluate(live, cfg, now=now)
    assert len(first) == 1
    again = engine.evaluate(live, cfg, now=now)
    assert again == []
    hist = {
        "options": [{"id": 2, "ticker": "QQQ", "money": 2_000_000, "ns": int((now - 1000) * 1e9), "replay": True, "flow": {"badge": "BULL"}}],
        "dark": [],
    }
    assert engine.evaluate(hist, cfg, now=now) == []
    assert is_history_row({"reconciled": True, "source": "after_close_reconcile"})
    assert engine.allow_push(now)
    assert engine.allow_push(now)
    assert not engine.allow_push(now)


def test_discord_refuses_wrong_channel(monkeypatch):
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr("quant_lab.window_alerts.webhook_channel_id", lambda url: "000")
    assert "refused" in post_discord("hi")
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    assert post_discord("hi") == "discord skipped"


def test_alerts_api_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("LIVE_WINDOW_ALERTS_PATH", str(tmp_path / "alerts.json"))
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    save_config(tmp_path / "alerts.json", default_config())
    s = lw.server(lw.Demo(), 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        got = json.loads(opener.open(f"http://127.0.0.1:{s.server_port}/api/alerts", timeout=5).read())
        assert got["watchlist"][0] == "QQQ"
        got["discord"] = False
        req = urllib.request.Request(
            f"http://127.0.0.1:{s.server_port}/api/alerts",
            data=json.dumps(got).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        saved = json.loads(opener.open(req, timeout=5).read())
        assert saved["discord"] is False
        assert load_config(tmp_path / "alerts.json")["discord"] is False
        recent = json.loads(opener.open(f"http://127.0.0.1:{s.server_port}/api/alerts/recent", timeout=5).read())
        assert "toasts" in recent
        assert "alerts" in NEW and "/api/alerts" in NEW and 'id="toast"' in NEW
        src = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
        assert "ensure_alerts_sidecar" in src
        assert "record_ocim01_trades" not in (ROOT / "quant_lab" / "window_alerts.py").read_text(encoding="utf-8")
    finally:
        s.shutdown()
        s.server_close()
        lw.stop_data_publisher()
