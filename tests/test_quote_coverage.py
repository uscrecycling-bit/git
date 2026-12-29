"""Causal quote coverage, disk tape as-of, snapshot age gate, Alpaca OPRA limits."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_nbbo as nbbo  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

DAY = "2026-12-28"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
SYM = "NVDA261228C00140000"


def test_alpaca_opra_quote_limits_documented():
    assert PRODUCTION_WEIGHT == 0.0
    assert nbbo.ALPACA_OPRA_WS_QUOTES_PLUS == 1000
    assert nbbo.ALPACA_OPRA_WS_QUOTES_BASIC == 200
    assert nbbo.QUOTE_WS_BUDGET == nbbo.ALPACA_OPRA_WS_QUOTES_PLUS
    assert nbbo.ALPACA_LATEST_QUOTES_BATCH == 100
    assert nbbo.QUOTE_HISTORY_MAX >= 90
    assert nbbo.QUOTE_COVERAGE_ALERT == 0.90


def test_quote_tape_asof_is_causal_and_compact(tmp_path):
    path = tmp_path / f"{DAY}.quotes.jsonl"
    tape = nbbo.QuoteTape(path)
    t0 = 1_000_000_000_000
    assert tape.remember(nbbo.compact_quote_event(SYM, 9.9, 10.1, t0, source="quotes/latest"))
    assert not tape.remember(nbbo.compact_quote_event(SYM, 9.9, 10.1, t0, source="quotes/latest"))
    tape.remember(nbbo.compact_quote_event(SYM, 10.0, 10.2, t0 + 2_000_000_000, source="quotes/latest"))
    tape.flush()
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    got = tape.asof(SYM, t0 + 500_000_000, max_age_ms=1500)
    assert got == [9.9, 10.1, t0]
    future = tape.asof(SYM, t0 - 1, max_age_ms=1500)
    assert future is None
    stale = tape.asof(SYM, t0 + 5_000_000_000, max_age_ms=1500)
    assert stale is None
    disk = nbbo.asof_quote_tape(path, SYM, t0 + 500_000_000)
    assert disk == [9.9, 10.1, t0]


def test_coverage_metric_pct_median_and_alert():
    trades = [
        {"ticker": "NVDA", "ns": 2_000_000_000, "bid": 1.0, "ask": 1.2, "quote_ts": 1_999_200_000},
        {"ticker": "NVDA", "ns": 3_000_000_000, "bid": 1.0, "ask": 1.2, "quote_ts": 2_999_000_000},
        {"ticker": "SPY", "ns": 4_000_000_000, "bid": None, "ask": None, "quote_ts": None},
        {"ticker": "SPY", "ns": 5_000_000_000, "bid": 2.0, "ask": 2.2, "quote_ts": 5_000_100_000},  # future
    ]
    got = nbbo.coverage_from_trades(trades)
    assert got["daily"]["n"] == 4
    assert got["daily"]["causal"] == 2
    assert got["daily"]["pct"] == 0.5
    assert got["daily"]["median_quote_age_ms"] == 0.9
    assert got["alert"] is True
    assert got["tickers"]["NVDA"]["pct"] == 1.0
    assert got["tickers"]["SPY"]["causal"] == 0
    assert got["production_weight"] == 0.0


def test_rotate_changes_leftover_quote_slots():
    names = [f"QQQ261229C{50000000 + i:08d}" for i in range(8)]
    a = nbbo.select_quote_contracts({"QQQ": {s: 1.0 for s in names}}, budget=3, rotate=0, per_ticker=1, leaps_reserve=0)
    b = nbbo.select_quote_contracts({"QQQ": {s: 1.0 for s in names}}, budget=3, rotate=3, per_ticker=1, leaps_reserve=0)
    assert len(a) == 3 and len(b) == 3
    assert a != b


def test_live_tape_uses_disk_tape_when_memory_ring_misses(tmp_path):
    t = lt.Tape(["NVDA"])
    t.nbbo_dir = tmp_path / "nbbo"
    t.reset_option(DAY, BOUNDS)
    t.option_live = lambda: True
    trade_ns = lt.sides.trade_ns("2026-12-28T15:00:00.500000000Z")
    quote_ns = trade_ns - 80_000_000
    t._bind_quote_tape(DAY)
    t.quote_tape.remember(nbbo.compact_quote_event(SYM, 9.9, 10.1, quote_ns))
    t.quote_tape.flush()
    t.quotes.clear()
    got = t.quote(SYM, trade_ns, 10.1, 200)
    assert got == [9.9, 10.1, quote_ns]
    cov_row = t.quote_coverage()
    assert cov_row["source"] == "live_8765"
    assert "daily" in cov_row


def test_post_trade_snapshot_does_not_fill_causal_quote(tmp_path):
    t = lt.Tape(["AVGO"])
    t.nbbo_dir = tmp_path / "nbbo"
    t.ocim01_dir = tmp_path / "ocim01"
    t.reset_option(DAY, BOUNDS)
    t.set_watchlist(["AVGO"])
    t.option_live = lambda: True
    t.active = lambda: True
    t.enable_rest_snapshot_fallback()
    ns = time.time_ns() - 1_000_000_000
    found = t.option_trade({
        "symbol": "AVGO270917P00330000",
        "premium": 12.40 * 250 * 100,
        "size": 250,
        "multi": False,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(),
        "price": 12.40,
        "codes": "",
    })
    assert found is not None
    t.options.add([found])
    row = found[1]
    snap = {
        "snapshots": {
            "AVGO270917P00330000": {
                "latestQuote": {
                    "bp": 12.10, "ap": 12.40,
                    "t": pd.Timestamp(ns + 80_000_000, tz="UTC").isoformat(),
                    "bs": 8, "as": 9,
                }
            }
        }
    }

    def http(symbols, timeout=2.0):
        return snap

    t.rest_snapshots.http = http
    t.fill_rest_snapshot_fallback([row])
    assert row["q"][0] is None
    assert row.get("post_trade_quote", {}).get("quote_ts") == ns + 80_000_000
    assert row["side"] == "unk"


def test_live_window_exposes_quote_coverage_route():
    text = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    assert "/api/quote_coverage" in text
    rec = (ROOT / "scripts" / "option_side_recorder.py").read_text(encoding="utf-8")
    assert "quote_coverage" in rec
    assert "ALPACA_OPRA_WS_QUOTES_PLUS" in (ROOT / "quant_lab" / "live_nbbo.py").read_text(encoding="utf-8")
