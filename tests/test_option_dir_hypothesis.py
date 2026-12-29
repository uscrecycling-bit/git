"""Property tests for the single-leg option direction classifier."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st  # noqa: E402

from quant_lab.option_dir_resolve import resolve_single_leg  # noqa: E402

NS = 1_767_000_000_000_000_000
prices = st.floats(min_value=0.05, max_value=80.0, allow_nan=False, allow_infinity=False)
spreads = st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False)


def _row(**kw):
    base = {
        "symbol": "TSLA270116C00420000",
        "right": "C",
        "price": 2.10,
        "ns": NS,
        "q": [1.90, 2.10, NS - 20_000_000],
        "codes": "",
        "how": "",
    }
    base.update(kw)
    return base


@given(bid=prices, spread=spreads, lag=st.integers(min_value=1, max_value=1_000_000))
@settings(max_examples=40, deadline=None)
def test_call_at_or_above_ask_is_bull_when_quote_is_causal(bid, spread, lag):
    ask = bid + spread
    got = resolve_single_leg(_row(price=ask, q=[bid, ask, NS - lag], right="C"))
    assert got["side"] == "bull"
    assert got["dir_source"] == "NBBO"
    assert got["dir_confidence"] == "HIGH"


@given(bid=prices, spread=spreads, lag=st.integers(min_value=1, max_value=1_000_000))
@settings(max_examples=40, deadline=None)
def test_put_at_or_below_bid_is_bull_when_quote_is_causal(bid, spread, lag):
    ask = bid + spread
    got = resolve_single_leg(_row(
        symbol="TSLA270116P00420000", right="P", price=bid, q=[bid, ask, NS - lag],
    ))
    assert got["side"] == "bull"
    assert got["dir_source"] == "NBBO"


@given(bid=prices, spread=spreads, future=st.integers(min_value=1, max_value=5_000_000_000))
@settings(max_examples=40, deadline=None)
def test_future_quote_is_never_used_as_causal_nbbo(bid, spread, future):
    ask = bid + spread
    got = resolve_single_leg(_row(price=ask, q=[bid, ask, NS + future], quote_source=""))
    assert got["dir_source"] != "NBBO"
    assert got["dir_confidence"] != "HIGH"


@given(px=prices)
@settings(max_examples=30, deadline=None)
def test_missing_quote_without_fallback_stays_unknown(px):
    got = resolve_single_leg(_row(price=px, q=[None, None, None], prev=None, prev_close=None))
    assert got["side"] == "unk"
    assert got["dir_confidence"] != "HIGH"


@given(bid=prices, spread=spreads)
@settings(max_examples=30, deadline=None)
def test_locked_or_crossed_quote_never_confident_from_quote_rule(bid, spread):
    locked = resolve_single_leg(_row(price=bid, q=[bid, bid, NS - 10_000], prev=None, prev_close=None))
    assert locked["dir_source"] != "NBBO" or locked["dir_confidence"] != "HIGH"
    crossed = resolve_single_leg(_row(price=bid, q=[bid + spread, bid, NS - 10_000], prev=None, prev_close=None))
    assert crossed["dir_source"] != "NBBO" or crossed["dir_confidence"] != "HIGH"


@given(bid=prices, spread=spreads, extra=st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
       prev=prices, lag=st.integers(min_value=1, max_value=1_000_000))
@settings(max_examples=40, deadline=None)
def test_price_at_or_above_ask_is_buy_and_tick_never_overrides(bid, spread, extra, prev, lag):
    ask = bid + spread
    price = ask + extra
    got = resolve_single_leg(_row(price=price, q=[bid, ask, NS - lag], prev=prev, right="C"))
    assert got["aggressor"] == "buy"
    assert got["side"] == "bull"
    assert got["dir_source"] == "NBBO"


@given(bid=prices, spread=spreads, extra=st.floats(min_value=0.0, max_value=0.04, allow_nan=False, allow_infinity=False),
       prev=prices, lag=st.integers(min_value=1, max_value=1_000_000))
@settings(max_examples=40, deadline=None)
def test_price_at_or_below_bid_is_sell_and_tick_never_overrides(bid, spread, extra, prev, lag):
    ask = bid + spread
    price = max(0.01, bid - extra)
    got = resolve_single_leg(_row(price=price, q=[bid, ask, NS - lag], prev=prev, right="C"))
    assert got["aggressor"] == "sell"
    assert got["side"] == "bear"
    assert got["dir_source"] == "NBBO"


@given(bid=prices, spread=spreads, lag=st.integers(min_value=1, max_value=1_000_000))
@settings(max_examples=30, deadline=None)
def test_identical_input_is_deterministic(bid, spread, lag):
    row = _row(price=bid + spread, q=[bid, bid + spread, NS - lag])
    a = resolve_single_leg(dict(row))
    b = resolve_single_leg(dict(row))
    assert a == b
