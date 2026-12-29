"""Causal quote coverage, snapshot gate, ranking, and NBBO quote archive."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import live_nbbo as nbbo
from quant_lab.nbbo_archive import compact_quotes, read_quote_archive, write_quote_archive
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT
from quant_lab.quote_coverage import coverage_from_rows, is_causal_quote

DAY = "2026-12-28"
NS = 1_767_000_000_000_000_000


def occ(ticker, right, strike, exp="2026-12-29"):
    return f"{ticker}{exp[2:4]}{exp[5:7]}{exp[8:]}{right}{int(round(strike * 1000)):08d}"


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert nbbo.QUOTE_WS_BUDGET == 1000
    assert nbbo.QUOTE_POLL_BUDGET == 2000


def test_causal_gate_rejects_future_and_stale_quotes():
    assert is_causal_quote(NS, 1.0, 1.2, NS - 200_000_000)
    assert not is_causal_quote(NS, 1.0, 1.2, NS + 1)
    assert not is_causal_quote(NS, 1.0, 1.2, NS - 2_000_000_000)
    assert not is_causal_quote(NS, None, 1.2, NS - 10)


def test_coverage_daily_and_ticker_alert():
    rows = [
        {"symbol": occ("QQQ", "C", 500), "ticker": "QQQ", "ns": NS, "bid": 1.0, "ask": 1.2,
         "quote_ts": NS - 100_000_000, "premium": 250_000},
        {"symbol": occ("QQQ", "P", 500), "ticker": "QQQ", "ns": NS, "bid": None, "ask": None,
         "quote_ts": None, "premium": 250_000},
        {"symbol": occ("NVDA", "C", 140), "ticker": "NVDA", "ns": NS, "bid": 2.0, "ask": 2.2,
         "quote_ts": NS - 50_000_000, "premium": 300_000},
    ]
    got = coverage_from_rows(rows, day=DAY)
    assert got["n"] == 3 and got["covered"] == 2
    assert got["pct"] == 66.67
    assert got["alert"] is True
    assert got["median_quote_age_ms"] == 75.0
    by = {row["ticker"]: row for row in got["tickers"]}
    assert by["QQQ"]["pct"] == 50.0 and by["QQQ"]["alert"] is True
    assert by["NVDA"]["pct"] == 100.0 and by["NVDA"]["alert"] is False


def test_near_expiry_atm_ranks_ahead_of_far_wide_prewarm():
    near = occ("SPY", "C", 600, "2026-12-29")
    far = occ("SPY", "C", 800, "2027-06-18")
    chosen = nbbo.select_quote_contracts(
        traded={"SPY": {near: 1.0, far: 9_000_000.0}},
        extra=[],
        watch=[],
        prewarmed=[near, far],
        budget=1,
        per_ticker=1,
        leaps_reserve=0,
        hot_reserve=0,
        day=DAY,
        spots={"SPY": 600.0},
    )
    assert chosen == [near]


def test_compact_archive_keeps_causal_pin_and_event_keys(tmp_path):
    symbol = occ("QQQ", "C", 500)
    quotes = [
        {"symbol": symbol, "quote_ts": NS - 400_000_000, "bid": 1.0, "ask": 1.2, "bid_size": 4, "ask_size": 5},
        {"symbol": symbol, "quote_ts": NS - 300_000_000, "bid": 1.0, "ask": 1.2, "bid_size": 4, "ask_size": 5},
        {"symbol": symbol, "quote_ts": NS - 100_000_000, "bid": 1.1, "ask": 1.3, "bid_size": 4, "ask_size": 5},
        {"symbol": occ("IWM", "P", 200), "quote_ts": NS - 50_000_000, "bid": 0.4, "ask": 0.5},
    ]
    trades = [{
        "symbol": symbol, "execution_ts": NS, "price": 1.25, "size": 200,
        "bid": 1.05, "ask": 1.15, "quote_ts": NS - 20_000_000, "premium": 250_000,
        "event_key": f"{symbol}|{NS}|1.25000000|200",
    }]
    compact = compact_quotes(quotes, trades)
    keys = {row["event_key"] for row in compact}
    assert f"{symbol}|{NS - 20_000_000}" in keys  # causal pin never dropped
    assert f"{symbol}|{NS - 300_000_000}" not in keys  # unchanged quote deduped
    assert all(row["symbol"] == symbol for row in compact)  # untraded IWM dropped
    man = write_quote_archive(tmp_path, DAY, quotes, trades)
    assert man["rows"] == len(compact)
    assert man["first_event_key"]
    loaded = read_quote_archive(tmp_path, DAY)
    assert {row["event_key"] for row in loaded} == keys
    shard = tmp_path / "option_nbbo_quotes" / DAY / "part-000.parquet"
    assert shard.is_file() and shard.stat().st_size < 50 * 1024 * 1024
    manifest = json.loads((tmp_path / "option_nbbo_quotes" / DAY / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["event_keys"] == man["rows"]
    assert manifest["files"][0]["sha256"]


def test_live_window_exposes_quote_coverage_route():
    text = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    assert "/api/quote_coverage" in text
    workflow = (ROOT / ".github" / "workflows" / "option-trades-store.yml").read_text(encoding="utf-8")
    assert "option_nbbo_quotes" in workflow
