"""DPIM label sidecar is merge-only, resumable, and never guesses without a quote."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import dpim_backfill as bf  # noqa: E402
from quant_lab.dpim_labels import day_counts, load_labels, merge_labels  # noqa: E402
from quant_lab.dpim_resolve import shadow_enabled  # noqa: E402


def test_shadow_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("SQRC_DPIM_SHADOW", raising=False)
    assert shadow_enabled() is False
    monkeypatch.setenv("SQRC_DPIM_SHADOW", "1")
    assert shadow_enabled() is True


def test_merge_labels_does_not_overwrite_or_drop(tmp_path):
    folder = tmp_path / "labels"
    first = [{"key": "SPY|1|100|10|", "front": "BUY", "grade": "A", "ticker": "SPY", "ns": 1}]
    assert merge_labels(folder, "2026-12-29", first) == 1
    again = [{"key": "SPY|1|100|10|", "front": "SELL", "grade": "A", "ticker": "SPY", "ns": 1},
             {"key": "SPY|2|100|10|", "front": "?", "grade": "U", "ticker": "SPY", "ns": 2}]
    assert merge_labels(folder, "2026-12-29", again) == 1
    upgraded = merge_labels(folder, "2026-12-29", [{"key": "SPY|2|100|10|", "front": "SELL", "grade": "A", "ticker": "SPY", "ns": 2}])
    assert upgraded == 1
    got = load_labels(folder, "2026-12-29")
    assert got["SPY|1|100|10|"]["front"] == "BUY"
    assert got["SPY|2|100|10|"]["front"] == "SELL"
    raw = (folder / "2026-12-29.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(raw) == 3  # 追加升级行，不改旧行


def test_backfill_labels_missing_quote_as_unknown_not_tick(tmp_path, monkeypatch):
    dark = tmp_path / "dark"
    dark.mkdir()
    # older than 15 minutes
    ns = 1_767_000_000_000_000_000
    row = {"ticker": "SPY", "ns": ns, "price": 100.10, "size": 20000, "money": 2_002_000,
           "conditions": ["@"], "prev": 99.0}
    (dark / "2026-12-29.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    labels = tmp_path / "labels"
    got = bf.backfill(tmp_path, labels, allow_network=False, now_ns=ns + 16 * 60 * 1_000_000_000)
    assert got["written"] == 1
    lab = load_labels(labels, "2026-12-29")
    only = next(iter(lab.values()))
    assert only["front"] == "?"
    assert only["grade"] in ("U", "X")
    assert only["side"] == 0
    counts = day_counts(labels, "2026-12-29")
    assert counts["n"] == 1 and counts["front"]["?"] == 1
    # second run is idempotent
    again = bf.backfill(tmp_path, labels, allow_network=False, now_ns=ns + 16 * 60 * 1_000_000_000)
    assert again["written"] == 0
    assert day_counts(labels, "2026-12-29")["n"] == 1


def test_after_close_gate_and_intraday_off(capsys):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    ny = ZoneInfo("America/New_York")
    assert bf.after_close_ready(datetime(2026, 12, 31, 16, 19, tzinfo=ny)) is False
    assert bf.after_close_ready(datetime(2026, 12, 31, 16, 20, tzinfo=ny)) is True
    assert bf.after_close_ready(datetime(2026, 12, 31, 16, 20, tzinfo=ny), trading_day=False) is False
    assert bf.main(["--intraday", "--offline"]) == 0
    assert "默认关闭" in capsys.readouterr().out
    assert bf.main(["--after-close", "--offline"]) in (0,)


def test_day_from_to_use_nyse_calendar_newest_first(monkeypatch):
    monkeypatch.setattr(bf, "trading_days", lambda start, end: ["2026-12-31", "2026-12-30", "2026-12-29"]
                        if (start, end) == ("2026-12-29", "2026-12-31") else [d for d in ["2026-12-31"] if start <= d <= end])
    monkeypatch.setattr(bf, "is_trading_day", lambda day: day in {"2026-12-29", "2026-12-30", "2026-12-31"})
    args = type("A", (), {"day": "", "date_from": "2026-12-29", "date_to": "2026-12-31"})()
    assert bf._requested_days(args) == ["2026-12-31", "2026-12-30", "2026-12-29"]
    weekend = type("A", (), {"day": "2026-12-27", "date_from": "", "date_to": ""})()
    assert bf._requested_days(weekend) == []
    holiday = type("A", (), {"day": "2026-12-25", "date_from": "", "date_to": ""})()
    assert bf._requested_days(holiday) == []


def test_trading_days_skip_christmas_and_weekend():
    days = bf.trading_days("2026-12-24", "2026-12-28")
    assert "2026-12-25" not in days
    assert "2026-12-26" not in days and "2026-12-27" not in days
    assert days == sorted(days, reverse=True)
    assert bf.is_trading_day("2026-12-24") is True
    assert bf.is_trading_day("2026-12-25") is False


def test_after_close_ready_uses_session_calendar():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    ny = ZoneInfo("America/New_York")
    assert bf.after_close_ready(datetime(2026, 12, 25, 16, 30, tzinfo=ny)) is False
    assert bf.after_close_ready(datetime(2026, 12, 31, 16, 30, tzinfo=ny)) is True


def test_label_group_fetches_prior_trades_so_grade_c_works(monkeypatch):
    import pandas as pd
    from quant_lab import dpim_resolve as dp

    day = "2026-12-28"
    trade_ns = int(pd.Timestamp(f"{day} 10:00:00.500", tz="America/New_York").tz_convert("UTC").value)
    quote_ts = pd.Timestamp(trade_ns - 200_000_000, tz="UTC").isoformat()
    prev_ts = pd.Timestamp(trade_ns - 10_000_000_000, tz="UTC").isoformat()

    def quotes(symbol, start_ns, end_ns, session=None):
        return [{"t": quote_ts, "bp": "99.90", "ap": "100.10"}]

    def trades(symbol, start_ns, end_ns, session=None):
        return [{"t": prev_ts, "p": "99.98", "s": 100, "c": ["@"], "x": "D"}]

    monkeypatch.setattr(bf, "fetch_quotes_window", quotes)
    monkeypatch.setattr(bf, "fetch_trades_window", trades)
    row = {"ticker": "SPY", "ns": trade_ns, "price": "100.00", "size": 20000, "money": 2_000_000,
           "conditions": ["@"], "when": ""}
    labeled = bf._label_group("SPY", [row], allow_network=True)
    assert labeled[0]["grade"] == "C" and labeled[0]["front"] == "MID"
    sidecar = bf._label_row(row, dp.QuoteIndex(quotes("SPY", 0, 0)), trades("SPY", 0, 0))
    assert sidecar["grade"] == "C" and sidecar["front"] == "MID"


def test_label_group_streams_ten_minute_chunks(monkeypatch):
    calls = []

    def quotes(symbol, start_ns, end_ns, session=None):
        calls.append(("q", start_ns, end_ns))
        return []

    def trades(symbol, start_ns, end_ns, session=None):
        calls.append(("t", start_ns, end_ns))
        return []

    monkeypatch.setattr(bf, "fetch_quotes_window", quotes)
    monkeypatch.setattr(bf, "fetch_trades_window", trades)
    base = 1_767_000_000_000_000_000
    rows = [{"ticker": "SPY", "ns": base + i * 11 * 60 * 1_000_000_000, "price": 100.1,
             "size": 20000, "money": 2_002_000, "conditions": ["@"]} for i in range(3)]
    bf._label_group("SPY", rows, allow_network=True)
    quote_calls = [c for c in calls if c[0] == "q"]
    assert len(quote_calls) == 3
    for _, start_ns, end_ns in quote_calls:
        assert end_ns - start_ns <= bf.CHUNK_NS + bf.QUOTE_LOOKBACK_NS + 1_000_000_000 + 1


def test_chunked_quote_index_peak_stays_under_500mb():
    import sys
    import pandas as pd
    from quant_lab.dpim_resolve import QuoteIndex

    import tracemalloc
    if sys.platform == "win32":
        pytest = __import__("pytest")
        pytest.importorskip("psutil")
    base = 1_767_000_000_000_000_000
    quotes = [{"t": pd.Timestamp(base + i * 1_000_000, tz="UTC").isoformat(), "bp": 100.0, "ap": 100.1}
              for i in range(80_000)]
    tracemalloc.start()
    index = QuoteIndex(quotes)
    for i in range(500):
        index.latest_before(base + i * 100_000_000)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak <= 500 * 1024 * 1024


def test_fetch_all_dark_day_resumes_per_symbol(tmp_path, monkeypatch):
    store = tmp_path / "store"
    store.mkdir()
    bf._mark_done(store, "2026-12-31", "SPY")
    seen = []

    def paged(url, params, key, session=None):
        seen.append(url)
        yield []

    monkeypatch.setattr(bf.ad, "has_keys", lambda: True)
    monkeypatch.setattr(bf.ad, "_paged", paged)
    monkeypatch.setattr(bf, "acquire_dark_budget", lambda: None)
    got = bf.fetch_all_dark_day(store, allow_network=True, day="2026-12-31")
    assert got["day"] == "2026-12-31"
    assert not any("/SPY/" in url for url in seen)
    assert any("/QQQ/" in url for url in seen)
    assert "QQQ" in bf._load_done(store, "2026-12-31")


def test_fallback_paces_every_page(monkeypatch):
    import builtins
    from quant_lab import dpim_resolve as dp

    slept = []
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "quant_lab.alpaca_rate_budget" or name.endswith("alpaca_rate_budget"):
            raise ImportError("no shared budget")
        return real_import(name, *args, **kwargs)

    def paged(url, params, key, session=None):
        yield []
        yield []

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(dp.time, "sleep", lambda s: slept.append(s))
    monkeypatch.setattr(dp.ad, "_paged", paged)
    dp.fetch_quotes_window("SPY", 1, 2)
    assert len(slept) >= 2 and all(s >= 0.65 for s in slept)


def test_fallback_rate_interval_is_at_least_065(monkeypatch):
    import builtins
    from quant_lab import dpim_resolve as dp

    slept = []
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "quant_lab.alpaca_rate_budget" or name.endswith("alpaca_rate_budget"):
            raise ImportError("no shared budget")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(dp.time, "sleep", lambda s: slept.append(s))
    dp.acquire_dark_budget()
    assert slept and slept[0] >= 0.65


def test_afternoon_then_evening_run_keeps_late_prints(tmp_path, monkeypatch):
    import pandas as pd
    day = "2026-12-31"
    prints = []
    for clock, trade_id in (("10:00", "a"), ("16:10", "b"), ("17:30", "c")):
        ts = pd.Timestamp(f"{day} {clock}", tz="America/New_York")
        prints.append({"t": ts.isoformat(), "p": 100.0, "s": 20000, "c": ["@"], "x": "D", "i": trade_id})

    def paged(url, params, key, session=None):
        if "/SPY/" in url and key == "trades":
            start = pd.Timestamp(params["start"])
            end = pd.Timestamp(params["end"])
            yield [tr for tr in prints if start <= pd.Timestamp(tr["t"]) < end]
        else:
            yield []

    monkeypatch.setattr(bf.ad, "has_keys", lambda: True)
    monkeypatch.setattr(bf.ad, "_paged", paged)
    monkeypatch.setattr(bf, "acquire_dark_budget", lambda: None)
    monkeypatch.setattr(bf, "fetch_quotes_window", lambda *a, **k: [])
    monkeypatch.setattr(bf, "fetch_trades_window", lambda *a, **k: [])
    store = tmp_path / "store"
    afternoon = pd.Timestamp(f"{day} 16:20", tz="America/New_York")
    evening = pd.Timestamp(f"{day} 21:00", tz="America/New_York")
    bf.fetch_all_dark_day(store, allow_network=True, day=day, now=afternoon, now_ns=int(afternoon.tz_convert("UTC").value))
    first = bf.dpim_store.page_prints(store, day, "SPY", limit=10)
    assert first["total"] == 1
    assert "SPY" not in bf._load_done(store, day)
    bf.fetch_all_dark_day(store, allow_network=True, day=day, now=evening, now_ns=int(evening.tz_convert("UTC").value))
    later = bf.dpim_store.page_prints(store, day, "SPY", limit=10)
    assert later["total"] == 3


def test_page_fetches_use_dark_backfill_kind_and_page_gaps(monkeypatch):
    from quant_lab import dpim_resolve as dp
    kinds = []
    sleeps = []

    class FakeBudget:
        def acquire(self, kind="live", timeout=None):
            kinds.append(kind)
            return True

    monkeypatch.setattr(dp.time, "sleep", lambda s: sleeps.append(s))

    def paged(url, params, key, session=None):
        yield [{"t": "2026-12-31T15:00:00Z", "p": 1, "s": 1}]
        yield [{"t": "2026-12-31T15:00:01Z", "p": 1, "s": 1}]

    def paged_with_budget(url, params, key, session=None):
        from quant_lab.alpaca_rate_budget import acquire, current_kind
        acquire(current_kind())
        yield [{"t": "2026-12-31T15:00:00Z", "p": 1, "s": 1}]
        acquire(current_kind())
        yield [{"t": "2026-12-31T15:00:01Z", "p": 1, "s": 1}]

    monkeypatch.setattr(dp.ad, "_paged", paged_with_budget)
    from quant_lab import alpaca_rate_budget as rb
    monkeypatch.setattr(rb, "acquire", lambda kind="live", timeout=None: kinds.append(kind) or True)
    dp.fetch_trades_window("SPY", 1, 2)
    assert kinds == ["dark_backfill", "dark_backfill"]
    assert "live" not in kinds


def test_recent_print_is_not_labeled_until_sip_lag(tmp_path):
    dark = tmp_path / "dark"
    dark.mkdir()
    ns = 1_767_000_000_000_000_000
    row = {"ticker": "QQQ", "ns": ns, "price": 400.0, "size": 10000, "money": 4_000_000}
    (dark / "2026-12-30.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    got = bf.backfill(tmp_path, tmp_path / "labels", allow_network=False, now_ns=ns + 60 * 1_000_000_000)
    assert got["written"] == 0 and got["skipped_recent"] == 1
