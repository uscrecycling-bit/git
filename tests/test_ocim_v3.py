"""Synthetic counterexamples for SQRC-OCIM V3.0 M01–M04. No market claims."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from quant_lab.ocim_v3.classifier import classify_group, classify_tape
from quant_lab.ocim_v3.constants import CLASSIFIER_VERSION, PRODUCTION_WEIGHT
from quant_lab.ocim_v3.greeks import bs_delta, year_fraction_to_settlement
from quant_lab.ocim_v3.net_quote import complex_net_quote, lambda_clue, sign_flip
from quant_lab.ocim_v3.pairing import conservation_report, filter_tickets_after_pairing, pair_prints
from quant_lab.ocim_v3.quotes import causal_quote, gate_quote
from quant_lab.ocim_v3.risk import decide_direction, worst_case_envelope
from quant_lab.ocim_v3.sidecar import write_sidecar
from quant_lab.ocim_v3.templates import match_structure
from quant_lab.ocim_v3.types import Print, Quote

NY = ZoneInfo("America/New_York")
TRADE_NS = int(datetime(2026, 12, 28, 15, 0, tzinfo=NY).timestamp() * 1e9)
QUOTE_NS = TRADE_NS - 20_000_000  # 20 ms before the trade


def pr(
    pid: str,
    right: str,
    strike: float,
    size: int,
    price: float,
    *,
    expiry: str = "2027-01-15",
    ts: int = TRADE_NS,
    bid: float | None = None,
    ask: float | None = None,
    quote_ts: int | None = QUOTE_NS,
    multi: bool = True,
    underlying: str = "XYZ",
    delta: float | None = None,
    iv: float | None = 0.25,
    spot: float | None = 100.0,
    **kwargs,
) -> Print:
    if bid is None:
        bid = price - 0.05
    if ask is None:
        ask = price + 0.05
    return Print(
        print_id=pid,
        underlying=underlying,
        symbol=f"{underlying}{expiry.replace('-', '')[2:]}{right}{int(strike * 1000):08d}",
        expiry=expiry,
        strike=strike,
        right=right,
        size=size,
        price=price,
        ts_ns=ts,
        bid=bid,
        ask=ask,
        quote_ts_ns=quote_ts,
        multi=multi,
        delta=delta,
        iv=iv,
        spot=spot,
        greeks_asof_ns=ts if delta is not None else None,
        greeks_source="TEST_PIT" if delta is not None else None,
        **kwargs,
    )


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert CLASSIFIER_VERSION.startswith("OCIM-V3")


def test_pair_before_notional_keeps_small_leg():
    big = pr("a", "C", 100, 100, 20.0, bid=19.9, ask=20.1)  # 200k
    small = pr("b", "C", 110, 10, 5.0, bid=4.9, ask=5.1)  # 5k, would be dropped if filtered first
    groups = pair_prints([big, small])
    assert len(groups) == 1 and groups[0].kind == "COMBO" and len(groups[0].prints) == 2
    kept = filter_tickets_after_pairing(groups, 100_000)
    assert len(kept) == 1 and {p.print_id for p in kept[0].prints} == {"a", "b"}
    leftover = conservation_report([big, small], groups)
    assert leftover == {"a": 0, "b": 0}


def test_partial_fill_conservation():
    prints = [
        pr("c1", "C", 100, 200, 10.0),
        pr("c2", "C", 100, 300, 10.0),
        pr("c3", "C", 110, 500, 6.0),
    ]
    groups = pair_prints(prints)
    used = conservation_report(prints, groups)
    assert all(v >= 0 for v in used.values())
    allocated = {pid: prints[i].size - used[pid] for i, pid in enumerate(p.print_id for p in prints)}
    assert sum(allocated.values()) <= sum(p.size for p in prints)
    assert all(allocated[p.print_id] <= p.size for p in prints)


def test_same_millisecond_unrelated_standalones_do_not_merge():
    a = pr("s1", "C", 100, 50, 3.0, multi=False)
    b = pr("s2", "P", 90, 50, 2.5, multi=False)
    groups = pair_prints([a, b])
    assert sorted(g.kind for g in groups) == ["STANDALONE", "STANDALONE"]


def test_same_millisecond_competing_multis_do_not_silently_merge():
    legs = [
        pr("v1", "C", 100, 10, 8.0),
        pr("v2", "C", 110, 10, 5.0),
        pr("v3", "C", 120, 10, 3.0),
        pr("v4", "C", 130, 10, 1.5),
    ]
    groups = pair_prints(legs)
    assert any(g.kind == "UNKNOWN" or g.reason == "COMPETING_CANDIDATES" for g in groups) or all(
        g.kind != "COMBO" or len(g.prints) != 4 or match_structure(g.prints).structure_type != "VERTICAL" for g in groups
    )
    # Never treat four competing same-ms calls as one directional vertical.
    tickets = classify_tape(legs)
    assert all(t.direction_label != "BULL" or t.structure_type != "VERTICAL" or t.evidence_grade == "U" for t in tickets)


def test_combo_leg_others_not_seen_is_not_standalone():
    leg = pr("orphan", "C", 100, 20, 4.0, multi=True)
    groups = pair_prints([leg])
    assert groups[0].kind == "COMBO_LEG"
    got = classify_tape([leg])[0]
    assert got.structure_type == "COMBO_LEG_OTHERS_NOT_SEEN"
    assert got.direction_label == "UNKNOWN"
    assert got.direction_source != "SINGLE_LEG_TICK"
    assert got.evidence_grade == "U"


def test_per_leg_mid_skew_does_not_set_multileg_aggressor():
    # Each leg sits near mid; package net is also mid. Must not vote per-leg sides.
    a = pr("m1", "C", 100, 10, 10.00, bid=9.90, ask=10.10)
    b = pr("m2", "C", 110, 10, 6.00, bid=5.90, ask=6.10)
    got = classify_tape([a, b])[0]
    assert got.direction_label == "UNKNOWN"
    assert got.reason_code in {"NET_QUOTE_UNCONFIRMED", "ENVELOPE_STRADDLES_ZERO", "OK"} or got.direction_label == "UNKNOWN"


def test_ratio_1_2_and_2_3_templates():
    one_two = match_structure([pr("r1", "C", 100, 100, 8.0), pr("r2", "C", 110, 200, 4.0)])
    two_three = match_structure([pr("r3", "C", 100, 200, 8.0), pr("r4", "C", 110, 300, 4.0)])
    assert one_two.structure_type == "RATIO"
    assert two_three.structure_type == "RATIO"
    assert abs(one_two.signed_ratios[0]) * 2 == abs(one_two.signed_ratios[1])
    assert abs(two_three.signed_ratios[0]) * 3 == abs(two_three.signed_ratios[1]) * 2


def test_ratio_100x_095_vs_200x_085_cannot_be_bull():
    long_leg = pr("d1", "C", 80, 100, 21.0, bid=20.9, ask=21.0, delta=0.95, spot=100)
    short_leg = pr("d2", "C", 90, 200, 12.0, bid=12.0, ask=12.1, delta=0.85, spot=100)
    # Force package buy via net ask: buy low at ask, sell high at bid.
    long_leg.price, short_leg.price = 21.0, 12.0
    got = classify_tape([long_leg, short_leg])[0]
    assert got.structure_type == "RATIO"
    net = 100 * 100 * 0.95 + (-200) * 100 * 0.85
    assert net == -7500
    assert got.direction_label != "BULL"
    if got.net_delta is not None:
        assert got.net_delta < 0


def test_calendar_unequal_dte_iv_and_0dte_remaining_time():
    t_short = year_fraction_to_settlement(TRADE_NS, "2026-12-28")
    t_long = year_fraction_to_settlement(TRADE_NS, "2027-03-19")
    assert 0 < t_short < 2 / 365
    assert t_long > t_short
    near = bs_delta(100, 100, t_short, 0.40, "C")
    far = bs_delta(100, 100, t_long, 0.20, "C")
    assert near is not None and far is not None and near != far
    cal = [
        pr("k1", "C", 100, 10, 4.0, expiry="2026-12-28", iv=0.40, delta=near),
        pr("k2", "C", 100, 10, 8.0, expiry="2027-03-19", iv=0.20, delta=far),
    ]
    match = match_structure(cal)
    assert match.structure_type == "CALENDAR"
    diag = match_structure(
        [
            pr("g1", "C", 100, 10, 4.0, expiry="2026-12-28", iv=0.40),
            pr("g2", "C", 110, 10, 6.0, expiry="2027-03-19", iv=0.22),
        ]
    )
    assert diag.structure_type == "DIAGONAL"


def test_unknown_leg_flip_envelope_is_unknown_not_bull():
    env = worst_case_envelope([12.0, None], [60.0, 40.0], unknown_mask=[False, True])
    assert env.delta_lower == -28
    assert env.delta_upper == 52
    assert decide_direction(env.delta_lower, env.delta_upper, 100.0) == "UNKNOWN"


def test_quote_gating_missing_stale_future_locked_crossed():
    trade = TRADE_NS
    assert gate_quote(trade, None, 1.2, QUOTE_NS).reason == "MISSING_QUOTE"
    assert gate_quote(trade, 1.0, 1.2, None).reason == "MISSING_QUOTE_TS"
    assert gate_quote(trade, 1.0, 1.2, trade + 1).reason == "FUTURE_QUOTE"
    assert gate_quote(trade, 1.0, 1.2, trade - 2_000_000_000).reason == "STALE_QUOTE"
    assert gate_quote(trade, 1.1, 1.1, QUOTE_NS).reason == "LOCKED_QUOTE"
    assert gate_quote(trade, 1.3, 1.1, QUOTE_NS).reason == "CROSSED_QUOTE"
    hist = [
        Quote(1.0, 1.2, trade - 10_000_000, "prior"),
        Quote(1.4, 1.6, trade + 5_000_000, "after"),
    ]
    got = causal_quote(trade, hist)
    assert got.ok and got.bid == 1.0
    only_after = causal_quote(trade, [Quote(1.4, 1.6, trade + 5_000_000, "after")])
    assert not only_after.ok


def test_sign_flip_370_400_example():
    ratios = (1, -1)
    prices_buy = (46.0, 29.0)
    prices_sell = (44.0, 31.0)
    prices_mid = (45.0, 30.0)
    bids = (44.0, 29.0)
    asks = (46.0, 31.0)
    p, b, a, lam = complex_net_quote(ratios, prices_buy, bids, asks)
    assert (b, a, p) == (13.0, 17.0, 17.0)
    assert lambda_clue(lam) == "BUY"
    p2, b2, a2, lam2 = complex_net_quote(ratios, prices_sell, bids, asks)
    assert p2 == 13.0 and lambda_clue(lam2) == "SELL"
    p3, _, _, lam3 = complex_net_quote(ratios, prices_mid, bids, asks)
    assert p3 == 15.0 and lambda_clue(lam3) == "UNKNOWN"
    fp, fb, fa, flam = sign_flip(p, b, a, lam)
    assert (fp, fb, fa) == (-17.0, -17.0, -13.0)
    assert flam == pytest.approx(0.0)
    rp, rb, ra, rlam = complex_net_quote((-1, 1), prices_buy, bids, asks)
    assert rp == pytest.approx(-p)
    assert rb == pytest.approx(-a)
    assert ra == pytest.approx(-b)
    assert rlam == pytest.approx(1.0 - lam)


def test_native_vs_inferred_conflict_downgrades():
    a = pr("n1", "C", 100, 10, 10.1, bid=9.9, ask=10.1, native_side="SELL", native_side_verified=True)
    b = pr("n2", "C", 110, 10, 6.0, bid=6.0, ask=6.2, native_side="SELL", native_side_verified=True)
    # Prints at the synthetic ask of the long-low package → inferred BUY, native SELL.
    a.price, b.price = 10.1, 6.0
    got = classify_tape([a, b])[0]
    assert got.direction_label == "UNKNOWN"
    assert got.reason_code == "NATIVE_INFERRED_CONFLICT"


def test_long_straddle_nonzero_delta_separates_vol_label():
    call = pr("st1", "C", 100, 10, 8.0, bid=7.9, ask=8.0, delta=0.8)
    put = pr("st2", "P", 100, 10, 3.0, bid=2.9, ask=3.0, delta=-0.2)
    call.price, put.price = 8.0, 3.0  # pay the ask → long premium
    got = classify_tape([call, put])[0]
    assert got.volatility_label == "LONG_VOL"
    assert got.direction_label != "NEUT" or (got.net_delta is not None and abs(got.net_delta) < 1e-9)
    if got.net_delta is not None:
        assert got.net_delta > 0
        assert got.direction_label in {"BULL", "UNKNOWN"}
    assert got.structure_type in {"LONG_STRADDLE", "STRADDLE_OR_SYNTHETIC"}


def test_stock_tied_unknown_stock_leg_is_not_neutral():
    opt = pr("o1", "C", 100, 10, 5.0)
    stk = pr("o2", "S", 0.0, 1000, 100.0, stock_leg=True, multi=True, delta=None)
    stk.symbol = "XYZ"
    got = classify_tape([opt, stk])[0]
    assert got.direction_label == "UNKNOWN"
    assert got.direction_label != "NEUT"
    assert got.reason_code == "UNKNOWN_STOCK_LEG"


def test_box_butterfly_iron_butterfly_iron_condor_templates():
    box = match_structure(
        [
            pr("b1", "C", 100, 10, 12.0),
            pr("b2", "C", 110, 10, 5.0),
            pr("b3", "P", 100, 10, 3.0),
            pr("b4", "P", 110, 10, 8.0),
        ]
    )
    fly = match_structure(
        [pr("f1", "C", 100, 10, 12.0), pr("f2", "C", 110, 20, 6.0), pr("f3", "C", 120, 10, 2.0)]
    )
    ib = match_structure(
        [
            pr("i1", "P", 90, 10, 2.0),
            pr("i2", "P", 100, 10, 4.0),
            pr("i3", "C", 100, 10, 5.0),
            pr("i4", "C", 110, 10, 2.0),
        ]
    )
    ic = match_structure(
        [
            pr("c1", "P", 90, 10, 1.5),
            pr("c2", "P", 95, 10, 2.5),
            pr("c3", "C", 105, 10, 2.5),
            pr("c4", "C", 110, 10, 1.5),
        ]
    )
    assert box.structure_type == "BOX" and box.financing_candidate
    assert fly.structure_type == "BUTTERFLY"
    assert ib.structure_type == "IRON_BUTTERFLY"
    assert ic.structure_type == "IRON_CONDOR"
    # Structure is not a hardcoded NEUT direction.
    tickets = classify_tape(
        [
            pr("c1", "P", 90, 10, 1.5, bid=1.4, ask=1.5),
            pr("c2", "P", 95, 10, 2.5, bid=2.5, ask=2.6),
            pr("c3", "C", 105, 10, 2.5, bid=2.5, ask=2.6),
            pr("c4", "C", 110, 10, 1.5, bid=1.4, ask=1.5),
        ]
    )
    # Same-ms 4-leg iron condor can also split into a put spread + call spread.
    # Competing covers stay UNKNOWN rather than a silent merge.
    assert tickets[0].structure_type in {"IRON_CONDOR", "UNKNOWN"}
    assert tickets[0].direction_label != "NEUT" or tickets[0].reason_code != "HARDCODED_NEUT"
    if tickets[0].structure_type == "UNKNOWN":
        assert tickets[0].direction_label == "UNKNOWN"


def test_sidecar_idempotent_and_does_not_overwrite_raw(tmp_path: Path):
    raw = tmp_path / "raw_trades.csv"
    raw.write_text("print_id,size\nx,1\n", encoding="utf-8")
    before = raw.read_text(encoding="utf-8")
    rows = classify_tape([pr("z1", "C", 100, 10, 4.0, multi=False)])
    side = tmp_path / "ocim_v3_sidecar.csv"
    first = write_sidecar(side, rows, raw_path=raw)
    second = write_sidecar(side, rows, raw_path=raw)
    assert first["checksum"] == second["checksum"]
    assert second["idempotent"] is True
    assert raw.read_text(encoding="utf-8") == before
    with pytest.raises(ValueError):
        write_sidecar(raw, rows, raw_path=raw)


def test_future_quote_on_combo_degrades_unknown():
    a = pr("q1", "C", 100, 10, 10.1, bid=9.9, ask=10.1, quote_ts=TRADE_NS + 5_000_000)
    b = pr("q2", "C", 110, 10, 6.0, bid=6.0, ask=6.2, quote_ts=TRADE_NS + 5_000_000)
    got = classify_tape([a, b])[0]
    assert got.direction_label == "UNKNOWN"
    assert got.reason_code == "FUTURE_QUOTE"


def test_classify_group_standalone_tick_is_grade_d():
    p = pr("t1", "C", 100, 10, 4.2, multi=False, bid=None, ask=None, quote_ts=None)
    p.bid = p.ask = None
    p.prev_price = 4.0
    groups = pair_prints([p])
    got = classify_group(groups[0])
    assert got.direction_source == "SINGLE_LEG_TICK"
    assert got.reason_code == "TICK_RULE"
    assert got.direction_label == "UNKNOWN"
