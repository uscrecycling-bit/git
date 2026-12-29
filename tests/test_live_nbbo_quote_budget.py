"""OPRA quote-slot allocator: dynamic LEAPS / wide strikes, reserved slices, LRU eviction."""
from __future__ import annotations

from datetime import date

from quant_lab import live_nbbo as nbbo
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

DAY = "2026-12-28"


def occ(ticker, right, strike, exp="2026-12-29"):
    return f"{ticker}{exp[2:4]}{exp[5:7]}{exp[8:]}{right}{int(round(strike * 1000)):08d}"


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert nbbo.QUOTE_WS_BUDGET == 1000
    assert nbbo.PREWARM_STRIKE_BAND_WIDE == 0.30


def test_dynamic_subscription_allows_leaps_and_wide_strikes():
    leaps = occ("IWM", "P", 220, "2027-09-17")
    deep = occ("SPX", "P", 8000, "2027-01-15")
    wide = occ("SMH", "P", 580, "2027-01-15")
    nvda = occ("NVDA", "P", 200, "2027-01-15")
    assert nbbo.allow_dynamic_quote_contract(leaps)
    assert nbbo.allow_dynamic_quote_contract(nvda)
    assert nbbo.contract_dte(leaps, DAY) > 60
    assert nbbo.is_leaps_or_wide_contract(leaps, DAY, 220.0)
    assert nbbo.is_leaps_or_wide_contract(deep, DAY, 6800.0)
    assert nbbo.contract_strike_distance(wide, 250.0) > 0.15
    near = nbbo.snapshot_params(DAY, 140.0)
    far = nbbo.snapshot_params_leaps(DAY, 140.0)
    assert near["expiration_date_lte"] < far["expiration_date_gte"]
    assert far["strike_price_gte"] < near["strike_price_gte"]
    assert far["strike_price_lte"] > near["strike_price_lte"]


def test_hot_big_order_evicts_idle_prewarm_inside_ws_budget():
    weeklies = [occ("QQQ", "C", 500 + (i % 20), "2026-12-29") + f"" for i in range(nbbo.QUOTE_WS_BUDGET)]
    # Unique idle prewarmed weeklies filling the whole 1000-slot budget.
    prewarmed = [f"QQQ261229C{50000000 + i:08d}" for i in range(nbbo.QUOTE_WS_BUDGET)]
    hot = [
        occ("NVDA", "P", 200, "2027-01-15"),
        occ("SMH", "P", 580, "2027-01-15"),
        occ("SPX", "P", 8000, "2027-01-15"),
        occ("TSLA", "P", 430, "2027-02-19"),
        occ("MU", "P", 930, "2027-01-15"),
    ]
    leaps = [
        occ("QQQ", "C", 700, "2027-01-15"),
        occ("IWM", "P", 220, "2027-09-17"),
    ]
    last_seen = {sym: i for i, sym in enumerate(prewarmed)}
    last_trade = {sym: 10_000 + i for i, sym in enumerate(hot)}
    chosen = nbbo.select_quote_contracts(
        traded={"QQQ": {sym: 1.0 for sym in prewarmed}},
        extra=hot,
        watch=hot,
        prewarmed=prewarmed,
        root_of={"QQQ": "QQQ", "NVDA": "NVDA", "SMH": "SMH", "SPX": "SPX", "TSLA": "TSLA", "MU": "MU", "IWM": "IWM"},
        budget=nbbo.QUOTE_WS_BUDGET,
        hot=hot,
        leaps=leaps,
        last_seen=last_seen,
        last_trade=last_trade,
        day=DAY,
        spots={"NVDA": 140.0, "SMH": 250.0, "SPX": 6800.0, "QQQ": 500.0, "IWM": 220.0, "TSLA": 430.0, "MU": 180.0},
    )
    assert len(chosen) == nbbo.QUOTE_WS_BUDGET
    for sym in hot:
        assert sym in chosen, sym
    for sym in leaps:
        assert sym in chosen, sym
    idle_kept = [sym for sym in prewarmed if sym in chosen]
    assert len(idle_kept) < len(prewarmed)
    # Oldest idle weeklies are the LRU victims.
    assert prewarmed[0] not in chosen
    assert weeklies  # constructed for readability of the weekly OCC helper


def test_lru_keeps_most_recent_hot_when_hot_exceeds_budget():
    hot = [f"NVDA270115P{20000000 + i:08d}" for i in range(12)]
    last_trade = {sym: i for i, sym in enumerate(hot)}
    chosen = nbbo.select_quote_contracts(
        {},
        extra=hot,
        watch=hot,
        prewarmed=[],
        budget=5,
        hot=hot,
        last_trade=last_trade,
        hot_reserve=5,
        leaps_reserve=0,
    )
    assert chosen == list(reversed(hot[-5:])) or set(chosen) == set(hot[-5:])
    assert hot[0] not in chosen
    assert hot[-1] in chosen


def test_quote_lru_idle_prewarm_order():
    lru = nbbo.QuoteLru()
    idle_a, idle_b, hot = "QQQ261229C00500000", "QQQ261229C00501000", "NVDA270115P00200000"
    lru.touch(idle_a, 1)
    lru.touch(idle_b, 2)
    lru.touch(hot, 3, traded=True)
    idle = lru.idle_prewarmed([idle_a, idle_b, hot])
    assert idle == [idle_a, idle_b]
    assert lru.hot_symbols() == [hot]
    assert date.fromisoformat(DAY)
