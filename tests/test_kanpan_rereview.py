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
            "t": 1_798_728_340_000_000_000,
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
                    {"symbol": "SPY", "p": 10.0, "s": 10, "t": 1_798_728_340_000_000_000, "x": "D", "i": "small"},
                    {"symbol": "SPY", "p": 200.0, "s": 6000, "t": 1_798_728_340_000_000_000, "x": "D", "i": "big"},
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


def test_two_trade_ids_with_same_print_are_both_kept(tmp_path):
    folder = tmp_path / "dark"
    day = "2026-12-31"
    first = {
        "symbol": "SPY", "ticker": "SPY", "ns": 100, "execution_ts": 100,
        "price": 10.0, "size": 100000, "trade_id": "a",
    }
    from quant_lab.live_record_io import append_day_records
    append_day_records(folder, day, [first])
    added = merge_missing(folder, day, [{**first, "trade_id": "b"}], dry_run=False)
    assert added == 1


def test_small_multileg_prints_do_not_request_quotes(tmp_path):
    calls = {"quotes": 0}

    class Adapter:
        def historical_trades(self, symbols, start, end, *, kind="option"):
            if kind != "option":
                return []
            return [{
                "symbol": "GOOGL270219C00315000",
                "p": 1.0, "s": 1, "t": 1_798_728_340_000_000_000,
                "c": "g", "i": f"small-{start}",
            }]

        def historical_quotes(self, symbols, start, end, *, kind="option"):
            calls["quotes"] += 1
            return []

        def option_contracts_for_underlyings(self, underlyings, day):
            return ["GOOGL270219C00315000"]

    report = reconcile_day("2026-12-31", tmp_path, ["GOOGL"], adapter=Adapter(), dry_run=True)
    assert calls["quotes"] == 0
    assert report["option_candidates"] == 0


def test_free_tier_reconcile_skips_option_quotes(tmp_path, monkeypatch):
    from quant_lab.alpaca_tier import mark_free, reset_for_tests
    reset_for_tests()
    mark_free("subscription does not permit querying OPRA data")
    calls = {"option_quotes": 0}

    class Adapter:
        def historical_trades(self, symbols, start, end, *, kind="option"):
            if kind == "option":
                return [{
                    "symbol": "GOOGL270219C00315000",
                    "p": 5.65, "s": 22100, "t": 1_798_728_340_000_000_000, "i": "big-1",
                }]
            return []

        def historical_quotes(self, symbols, start, end, *, kind="option"):
            if kind == "option":
                calls["option_quotes"] += 1
            return []

        def option_contracts_for_underlyings(self, underlyings, day):
            return ["GOOGL270219C00315000"]

    report = reconcile_day("2026-12-31", tmp_path, ["GOOGL"], adapter=Adapter(), dry_run=True)
    assert calls["option_quotes"] == 0
    assert report["option_candidates"] == 1
    reset_for_tests()


def test_reconcile_progress_resumes_by_hour(tmp_path):
    seen = []

    class Adapter:
        def historical_trades(self, symbols, start, end, *, kind="option"):
            seen.append((kind, str(start), str(end)))
            return []

        def historical_quotes(self, symbols, start, end, *, kind="option"):
            return []

        def option_contracts_for_underlyings(self, underlyings, day):
            return ["SPY260102C00500000"]

    progress = tmp_path / "reconcile" / "2026-12-31.progress"
    progress.parent.mkdir(parents=True)
    progress.write_text('{"option_done_until": "2026-12-31T15:00:00-05:00", "dark_done_until": "2026-12-31T19:00:00-05:00"}', encoding="utf-8")
    reconcile_day("2026-12-31", tmp_path, ["SPY"], adapter=Adapter(), dry_run=True)
    option_starts = [row[1] for row in seen if row[0] == "option"]
    assert option_starts
    assert all("15:00:00" in s or s > "2026-12-31 15:00:00" for s in option_starts)


def test_dark_refresh_sees_hourly_shard(tmp_path):
    tape = lt.Tape(["SPY"])
    tape.dark_dir = tmp_path
    tape.reset_stock(DAY, BOUNDS)
    from quant_lab.live_record_io import append_day_records
    ns = int(pd.Timestamp(f"{DAY} 10:00", tz=ad.NY).tz_convert("UTC").value)
    append_day_records(tmp_path, DAY, [{
        "ticker": "SPY", "symbol": "SPY", "ns": ns, "price": 100.0, "size": 20000,
        "money": 2_000_000, "trade_id": "ext-1", "exchange": "D",
    }])
    loaded = tape.refresh_dark_if_files_changed()
    assert loaded >= 1
    assert any(r.get("trade_id") == "ext-1" for r in tape.dark.all())


def test_snapshot_and_backfill_count_against_budget():
    snap = (ROOT / "quant_lab" / "live_tape.py").read_text(encoding="utf-8")
    body = snap.split("def fetch_opra_rest_snapshots", 1)[1].split("class RestSnapshotCache", 1)[0]
    assert "acquire()" in body
    backfill = (ROOT / "quant_lab" / "option_quote_backfill.py").read_text(encoding="utf-8")
    assert "acquire()" in backfill.split("def _default_get", 1)[1].split("class QuoteBackfillService", 1)[0]
    assert "DEFAULT_MAX_PER_MIN = 180" in backfill


def test_reconcile_launcher_loads_keys_and_shared_budget():
    text = (ROOT / "windows" / "reconcile-run.ps1").read_text(encoding="utf-8-sig")
    assert "window-keys.xml" in text
    assert "SQRC_RATE_BUDGET_PATH" in text
    assert "SQRC_ALPACA_TIER" in text
    setup = (ROOT / "windows" / "reconcile-setup.ps1").read_text(encoding="utf-8-sig")
    assert "reconcile-run.ps1" in setup


def test_update_script_does_not_start_crypto_service():
    text = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    open_quiet = text.split("function Open-Quiet", 1)[1].split("function ", 1)[0]
    assert "CRYPTO_RECORDER" in open_quiet
    assert "window-watchdog-setup.ps1" in text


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
