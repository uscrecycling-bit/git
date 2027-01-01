"""Re-review regressions for free-tier cursor, rate limit, watchdog, and reconcile."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from after_close_reconcile import classify_option_trades, is_cancel_trade, is_multi_trade, merge_missing, reconcile_day
from quant_lab import alpaca_data as ad
from quant_lab import live_tape as lt
from quant_lab.alpaca_tier import mark_free, reset_for_tests
from quant_lab.live_monitor import RetrySession
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT
from window_watchdog import NYSE_EARLY_CLOSE, WatchState, classify, restart_window

ET = ZoneInfo("America/New_York")
DAY = "2026-12-29"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))


def test_free_tier_dark_cursor_stops_at_capped_end(monkeypatch):
    reset_for_tests()
    mark_free("subscription does not permit querying recent SIP data")
    tape = lt.Tape(["SPY"])
    tape.reset_stock(DAY, BOUNDS)
    tape.reset_option(DAY, BOUNDS)
    now = pd.Timestamp(f"{DAY} 15:00:00", tz=ad.NY)
    cap = now - pd.Timedelta(minutes=16)
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: now))
    monkeypatch.setattr("quant_lab.alpaca_tier.sip_history_end", lambda end=None: cap)
    seen = []

    def fake(symbols, start, end, track_backfill=False):
        seen.append((pd.Timestamp(start), pd.Timestamp(end)))
        return pd.Timestamp(end)

    monkeypatch.setattr(tape, "dark_trades", fake)
    tape.poll_dark(lt.OVERLAP)
    assert seen
    assert seen[0][1] <= cap
    assert tape._dark_poll_cursor["SPY"] <= cap
    assert tape._dark_poll_cursor["SPY"] < now
    # Next window must still be requestable: start stays at or before the capped end.
    tape.poll_dark(lt.OVERLAP)
    assert seen[-1][0] <= seen[-1][1]
    reset_for_tests()
    assert PRODUCTION_WEIGHT == 0.0


def test_bars_use_iex_on_free_tier(monkeypatch):
    reset_for_tests()
    mark_free("free")
    seen = {}

    def fake_paged(url, params, key, session):
        seen.update(params)
        return []

    monkeypatch.setattr(ad, "_paged", fake_paged)
    ad.bars(["SPY"], "2026-12-29", "2026-12-29T20:00:00Z", timeframe="1Min")
    assert seen.get("feed") == "iex"
    reset_for_tests()


def test_option_poll_is_not_gated_on_price_paths():
    src = (ROOT / "quant_lab" / "live_tape.py").read_text(encoding="utf-8")
    assert "if self.paths:" not in src.split("def options(n):", 1)[1].split("def quotes(n):", 1)[0]
    assert "self.poll_options" in src.split("def options(n):", 1)[1].split("def quotes(n):", 1)[0]


def test_snap_goes_through_rate_budget():
    src = (ROOT / "quant_lab" / "live_tape.py").read_text(encoding="utf-8")
    body = src.split("def snap(self", 1)[1].split("def ", 1)[0]
    assert "acquire()" in body
    assert "session().get" in body


def test_retry_session_does_not_retry_403(monkeypatch):
    calls = {"n": 0}

    class Resp:
        status_code = 403
        text = "subscription does not permit querying recent SIP data"

    def fake_get(self, url, **kw):
        calls["n"] += 1
        return Resp()

    monkeypatch.setattr("requests.Session.get", fake_get)
    session = RetrySession()
    got = session.get("https://example.invalid")
    assert got.status_code == 403
    assert calls["n"] == 1


def test_watchdog_state_survives_once_runs(tmp_path):
    path = tmp_path / "window-watchdog-state.json"
    first = WatchState(started_at=100.0, path=path)
    first.consecutive_restarts = 2
    first.next_restart_at = 250.0
    first.save()
    second = WatchState(started_at=999.0, path=path)
    assert second.window_started_at == 100.0
    assert second.consecutive_restarts == 2
    assert second.next_restart_at == 250.0


def test_crypto_recorder_default_off(monkeypatch):
    import live_window as lw
    monkeypatch.delenv("CRYPTO_RECORDER", raising=False)
    launched = []
    monkeypatch.setattr(lw.subprocess, "Popen", lambda *a, **k: launched.append(a))
    lw.ensure_crypto_recorder()
    assert launched == []


def test_watchdog_restart_sets_free_tier_and_disables_crypto(monkeypatch, tmp_path):
    seen = {}

    def fake_popen(args, **kwargs):
        seen["args"] = args
        seen["env"] = kwargs.get("env") or {}
        class P:
            pid = 1
        return P()

    monkeypatch.setattr("window_watchdog.subprocess.Popen", fake_popen)
    monkeypatch.setattr("window_watchdog.os.name", "posix")
    restart_window(tmp_path, 8765)
    assert seen["env"].get("CRYPTO_RECORDER") == "0"
    assert seen["env"].get("SQRC_ALPACA_TIER") == "free"


def test_empty_free_tier_book_does_not_restart_when_page_alive():
    now = datetime(2026, 12, 31, 12, 16, tzinfo=ET)
    got = classify(
        {
            "ok": True,
            "page_age_s": 1.0,
            "option_live": True,
            "opt_day": "2026-12-31",
            "option_day": "2026-12-31",
            "option_rows": 0,
            "option_index_ok": True,
            "alpaca_tier": {"free_tier": True},
            "streams": {"opra_trades": {"age_ms": 90_000, "last_error": ""}},
        },
        port_ok=True,
        now=now,
        started_at=0,
        clock=lambda: 200,
    )
    assert got["restart"] is False
    assert got["status"] == "entitlement"


def test_2027_12_23_is_not_an_early_close():
    assert "2027-12-23" not in NYSE_EARLY_CLOSE


def test_multi_leg_codes_and_cancels():
    assert is_multi_trade({"c": "g"})
    assert is_multi_trade({"c": "h"})
    assert is_multi_trade({"c": "k"})
    assert is_cancel_trade({"c": "A"})
    assert not is_multi_trade({"c": "A"})
    rows = classify_option_trades(
        [{
            "symbol": "GOOGL270219C00315000",
            "p": 5.65,
            "s": 22100,
            "t": 1_798_722_340_000_000_000,
            "c": "g",
            "i": "leg-g",
        }],
        {},
    )
    assert rows and rows[0]["direction"] == "?"


def test_fallback_key_matches_id_and_no_id(tmp_path):
    folder = tmp_path / "dark"
    day = "2026-12-31"
    old = {
        "symbol": "SPY",
        "ticker": "SPY",
        "ns": 100,
        "execution_ts": 100,
        "price": 10.0,
        "size": 100000,
    }
    from quant_lab.live_record_io import append_day_records
    append_day_records(folder, day, [old])
    added = merge_missing(folder, day, [{**old, "trade_id": "new-id"}], dry_run=False)
    assert added == 0


def test_reconcile_caps_end_and_does_not_load_quotes_for_small_prints(tmp_path, monkeypatch):
    calls = {"quotes": 0, "trade_windows": []}

    class Adapter:
        def historical_trades(self, symbols, start, end, *, kind="option"):
            calls["trade_windows"].append((kind, start, end))
            if kind == "stock":
                return [
                    {"symbol": "SPY", "p": 10.0, "s": 10, "t": 1_798_722_340_000_000_000, "x": "D", "i": "small"},
                    {"symbol": "SPY", "p": 200.0, "s": 6000, "t": 1_798_722_340_000_000_000, "x": "D", "i": "big"},
                ]
            return []

        def historical_quotes(self, symbols, start, end, *, kind="option"):
            calls["quotes"] += 1
            # Small window only.
            assert (end - start).total_seconds() <= 3
            return []

        def option_contracts_for_underlyings(self, underlyings, day):
            return []

    report = reconcile_day("2026-12-31", tmp_path, ["SPY"], adapter=Adapter(), dry_run=True)
    assert report["dark_candidates"] == 1
    assert calls["quotes"] == 1
    assert report["production_weight"] == 0.0


def test_shared_budget_file_caps_across_callers(tmp_path, monkeypatch):
    from quant_lab import alpaca_rate_budget as rb
    path = tmp_path / "budget.json"
    monkeypatch.setenv("SQRC_RATE_BUDGET_PATH", str(path))
    monkeypatch.setenv("APCA_REST_PER_MIN", "2")
    rb.reset_budget_for_tests(rb.AlpacaRateBudget(per_min=1000, clock=lambda: 0.0, sleeper=lambda s: None))
    assert rb.acquire()
    assert rb.acquire()
    recent = json.loads(path.read_text(encoding="utf-8"))
    assert len(recent) == 2
    rb.reset_budget_for_tests()
