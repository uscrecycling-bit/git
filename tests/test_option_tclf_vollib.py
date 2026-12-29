"""tclf benchmark, Vollib greek fill, and optional-import fallbacks."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import option_greeks_fill as ogf  # noqa: E402
from quant_lab import option_tclf_benchmark as bench  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

NS = 1_767_000_000_000_000_000


def test_production_weight_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert ogf.PRODUCTION_WEIGHT == 0.0
    assert bench.PRODUCTION_WEIGHT == 0.0


def test_tclf_api_uses_const_strategy_and_maps_direction():
    clf = bench.load_tclf()
    if clf is None:
        pytest.skip("tclf not installed")
    rows = [
        {"symbol": "TSLA270116C00420000", "right": "C", "price": 2.10, "ns": NS,
         "q": [1.90, 2.10, NS - 20_000_000], "prev": 2.00, "side": "bull"},
        {"symbol": "TSLA270116P00420000", "right": "P", "price": 1.90, "ns": NS + 1,
         "q": [1.90, 2.10, NS - 20_000_000], "prev": 2.00, "side": "bull"},
        {"symbol": "TSLA270116C00420000", "right": "C", "price": 2.00, "ns": NS + 2,
         "q": [1.90, 2.10, NS - 20_000_000], "side": "unk"},
    ]
    quote = bench.run_algorithm(rows, "quote")
    assert quote[0] == "buy" and quote[1] == "sell"
    assert bench.aggressor_to_side("buy", "C") == "bull"
    assert bench.aggressor_to_side("sell", "P") == "bull"
    report = bench.compare(rows)
    assert report["tclf_available"] is True
    assert "lee_ready" in report["algorithms"]
    assert "clnv" in report["algorithms"]
    # Mid quote is unclassified by quote rule; tick/LR may resolve SQRC '?'.
    assert report["algorithms"]["quote"]["compared"] >= 2


def test_tclf_ignores_post_trade_quotes():
    row = {"price": 2.10, "ns": NS, "q": [1.90, 2.10, NS + 50_000_000]}
    assert bench.causal_bid_ask(row) == (None, None)


def test_vollib_fills_missing_greeks_and_never_overwrites_alpaca():
    if ogf.load_vollib() is None:
        pytest.skip("vollib not installed")
    row = {
        "right": "C", "price": 5.0, "strike": 100.0, "exp": "2027-01-16",
        "ns": NS, "spot": 100.0, "size": 10, "money": 5000.0,
        "iv": None, "delta": None, "gamma": None,
    }
    ogf.fill_missing_greeks(row, spot=100.0, rate=0.04)
    assert row["greek_source"] == "VOLLIB"
    assert row["iv"] and row["delta"] and row["gamma"]
    assert row["delta_notional"] == pytest.approx(5000.0 * abs(row["delta"]))

    kept = {
        "right": "C", "price": 5.0, "strike": 100.0, "exp": "2027-01-16",
        "ns": NS, "spot": 100.0, "money": 5000.0,
        "iv": 0.33, "delta": 0.55, "gamma": 0.02,
    }
    ogf.fill_missing_greeks(kept, spot=100.0)
    assert kept["iv"] == 0.33 and kept["delta"] == 0.55 and kept["gamma"] == 0.02
    assert kept["greek_source"] == "ALPACA"


def test_vollib_edge_cases_stay_null():
    row = {"right": "C", "price": 0.0, "strike": 100.0, "exp": "2027-01-16", "ns": NS, "spot": 100.0}
    ogf.fill_missing_greeks(row, spot=100.0)
    assert row.get("iv") is None and row.get("delta") is None
    expired = {"right": "C", "price": 5.0, "strike": 100.0, "exp": "2020-01-16", "ns": NS, "spot": 100.0}
    ogf.fill_missing_greeks(expired, spot=100.0)
    assert expired.get("iv") is None


def test_missing_library_leaves_greeks_null(monkeypatch):
    monkeypatch.setattr(ogf, "load_vollib", lambda: None)
    row = {"right": "C", "price": 5.0, "strike": 100.0, "exp": "2027-01-16", "ns": NS, "spot": 100.0}
    ogf.fill_missing_greeks(row, spot=100.0)
    assert row.get("iv") is None
    assert row.get("greek_source") in ("", None)
