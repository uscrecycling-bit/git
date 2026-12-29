"""Causal quote coverage: history depth, snapshot fallback, ranking, watchdog metric."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad
from quant_lab import live_nbbo as nbbo
from quant_lab import live_tape as lt
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

DAY = "2026-12-28"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
AT = "2026-12-28T15:00:00.500000000Z"


def occ(ticker, right, strike, exp="2026-12-29"):
    return f"{ticker}{exp[2:4]}{exp[5:7]}{exp[8:]}{right}{int(round(strike * 1000)):08d}"


def make_tape(tmp_path: Path | None = None) -> lt.Tape:
    t = lt.Tape(["NVDA", "QQQ"])
    t.reset_stock(DAY, BOUNDS)
    t.reset_option(DAY, BOUNDS)
    t.paths = {"NVDA": pd.Series([140.0], index=[BOUNDS[0]]), "QQQ": pd.Series([500.0], index=[BOUNDS[0]])}
    t.set_watchlist(["QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH"])
    if tmp_path is not None:
        t.nbbo_dir = tmp_path / "nbbo"
        t.ocim01_dir = tmp_path / "ocim01"
    return t


def test_production_weight_and_alpaca_quote_limits():
    assert PRODUCTION_WEIGHT == 0.0
    assert nbbo.QUOTE_WS_BUDGET == 1000
    assert nbbo.QUOTE_POLL_BUDGET == 2000
    assert nbbo.QUOTE_HISTORY_MAX >= 120
    assert "1000 websocket quote symbols" in Path(nbbo.__file__).read_text(encoding="utf-8")
    assert "413" in Path(nbbo.__file__).read_text(encoding="utf-8")


def test_quote_history_keeps_pretrade_quote_after_rest_discovery_lag():
    tape = make_tape()
    symbol = occ("NVDA", "C", 140)
    trade_ns = lt.sides.trade_ns(AT)
    pre_ns = trade_ns - 200_000_000
    tape.ingest_snapshot_quotes({symbol: {"latestQuote": {
        "bp": 9.90, "ap": 10.10, "t": pre_ns, "bs": 4, "as": 5,
    }}})
    # 40 later quotes would have evicted a 16-slot ring before a 20–45s REST delay.
    for i in range(40):
        tape.ingest_snapshot_quotes({symbol: {"latestQuote": {
            "bp": 9.91, "ap": 10.11, "t": trade_ns + (i + 1) * 1_000_000_000, "bs": 4, "as": 5,
        }}})
    got = tape.lookup_causal_quote(symbol, trade_ns, max_age_ms=1500)
    assert got == [9.90, 10.10, pre_ns]
    latest = tape.latest_quotes.get(symbol)
    assert latest is not None and latest["quote_ts"] > trade_ns


def test_select_quote_contracts_prefers_near_expiry_and_near_spot():
    near = occ("QQQ", "C", 500, "2026-12-29")
    far = occ("QQQ", "C", 700, "2027-06-17")
    chosen = nbbo.select_quote_contracts(
        {"QQQ": {near: 1.0, far: 9.0}},
        extra=[],
        watch=[],
        prewarmed=[near, far],
        budget=1,
        per_ticker=1,
        day=DAY,
        spots={"QQQ": 500.0},
        last_seen={near: 1, far: 1},
        hot_reserve=0,
        leaps_reserve=0,
    )
    assert chosen == [near]


def test_quote_stream_persists_raw_quotes_without_rewriting_trade_sidecar(tmp_path):
    tape = make_tape(tmp_path)
    symbol = occ("NVDA", "P", 140)
    ns = lt.sides.trade_ns(AT) - 50_000_000
    tape.ingest_snapshot_quotes({symbol: {"latestQuote": {"bp": 3.1, "ap": 3.3, "t": ns, "bs": 2, "as": 3}}})
    written = tape.persist_quote_stream(force=True)
    assert written == 1
    loaded = nbbo.load_quote_stream(tmp_path / "nbbo", DAY)
    assert loaded and loaded[0]["symbol"] == symbol
    assert loaded[0]["bid"] == 3.1 and loaded[0]["quote_ts"] == ns
    assert loaded[0]["kind"] == "quote"


def test_coverage_metric_counts_causal_large_orders_and_alerts_below_90():
    trade_ns = lt.sides.trade_ns(AT)
    rows = []
    for i in range(10):
        causal = i < 8
        rows.append({
            "symbol": occ("NVDA", "C", 140),
            "underlying": "NVDA",
            "price": 10.10,
            "size": 300,
            "premium": 303_000,
            "execution_ts": trade_ns + i,
            "bid": 9.90 if causal else None,
            "ask": 10.10 if causal else None,
            "quote_ts": trade_ns + i - 80_000_000 if causal else None,
            "quote_age_ms": 80.0 if causal else None,
            "quote_quality": "CAUSAL_OK" if causal else "MISSING",
            "condition_flags": {"multi_leg": False, "stock_tied": False},
            "below_display_threshold": False,
            "display_min": 200_000,
        })
    got = nbbo.large_trade_quote_coverage(rows)
    assert got["n_large"] == 10
    assert got["n_causal"] == 8
    assert got["pct_causal"] == 80.0
    assert got["median_quote_age_ms"] == 80.0
    assert got["alert"] is True
    assert got["tickers"]["NVDA"]["pct_causal"] == 80.0
    assert got["production_weight"] == 0.0


def test_tape_coverage_and_window_endpoint_payload(tmp_path):
    import live_window as lw

    tape = make_tape(tmp_path)
    tape.ocim01_dir = tmp_path / "ocim01"
    ns = lt.sides.trade_ns(AT)
    q_ns = ns - 80_000_000
    symbol = occ("NVDA", "C", 140)
    tape.ingest_snapshot_quotes({symbol: {"latestQuote": {"bp": 9.90, "ap": 10.10, "t": q_ns}}})
    found = tape.option_trade({
        "symbol": symbol, "premium": 10.10 * 300 * 100, "size": 300, "multi": False,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "price": 10.10, "codes": "",
    })
    assert found is not None
    tape.options.add([found])
    tape.record_ocim01_from_display([found])
    cov = tape.quote_coverage()
    assert cov["n_large"] >= 1
    assert cov["n_causal"] >= 1
    assert cov["pct_causal"] == 100.0
    payload = lw.quote_coverage_payload(tape)
    assert payload["pct_causal"] == 100.0
    assert payload["alert"] is False
