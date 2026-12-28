"""Causal NBBO book, snapshot PIT IV/Greeks, and quote_quality helpers."""
from __future__ import annotations

import pandas as pd

from quant_lab import live_nbbo as nbbo
from quant_lab.ocim_v3.recording import quote_quality

NS = int(pd.Timestamp("2026-12-23T15:00:00Z").value)
SYM = "NVDA270115C00200000"


def test_parse_snapshot_quotes_keeps_pit_iv_and_greeks():
    snaps = {
        SYM: {
            "latestQuote": {"bp": 9.9, "ap": 10.1, "t": NS - 20_000_000, "bs": 4, "as": 5},
            "impliedVolatility": 0.41,
            "greeks": {"delta": 0.55, "gamma": 0.02, "vega": 0.17, "theta": -0.05},
            "underlyingPrice": 199.5,
        },
        "BAD": {"latestQuote": {"bp": 1.0}},
    }
    got = dict(nbbo.parse_snapshot_quotes(snaps))
    assert SYM in got and "BAD" not in got
    row = got[SYM]
    assert row["bid"] == 9.9 and row["iv"] == 0.41 and row["delta"] == 0.55
    assert row["gamma"] == 0.02 and row["vega"] == 0.17 and row["theta"] == -0.05
    assert row["underlying_price"] == 199.5


def test_missing_snapshot_greeks_stay_null():
    snaps = {SYM: {"latestQuote": {"bp": 9.9, "ap": 10.1, "t": NS - 1}}}
    row = dict(nbbo.parse_snapshot_quotes(snaps))[SYM]
    assert row["iv"] is None and row["delta"] is None
    assert "IV_UNAVAILABLE" in row["data_quality"]
    assert "GREEKS_UNAVAILABLE" in row["data_quality"]


def test_causal_book_lookup_pit_ignores_future_snapshot():
    book = nbbo.CausalQuoteBook()
    book.ingest(SYM, {"bid": 9.9, "ask": 10.1, "quote_ts": NS - 30_000_000, "iv": 0.4, "delta": 0.5,
                      "gamma": 0.02, "vega": 0.1, "theta": -0.03, "underlying_price": 200.0,
                      "greeks_asof": NS - 30_000_000})
    book.ingest(SYM, {"bid": 11.0, "ask": 11.2, "quote_ts": NS + 30_000_000, "iv": 0.9, "delta": 0.9,
                      "gamma": 0.09, "vega": 0.9, "theta": -0.9, "underlying_price": 250.0,
                      "greeks_asof": NS + 30_000_000})
    q = book.lookup(SYM, NS, max_age_ms=1500)
    assert q == [9.9, 10.1, NS - 30_000_000]
    pit = book.lookup_pit(SYM, NS)
    assert pit["iv"] == 0.4 and pit["delta"] == 0.5 and pit["underlying_price"] == 200.0
    assert book.lookup_pit(SYM, NS - 40_000_000) is None


def test_quote_quality_enum_matches_ocim01():
    assert quote_quality(NS, 1.0, 1.2, NS - 10) == "CAUSAL_OK"
    assert quote_quality(NS, 1.0, 1.2, NS + 10) == "FUTURE"
    assert quote_quality(NS, None, None, None) == "MISSING"
