"""P0 pairing counterexamples for OCIM V3 exact-cover reconstruction."""
from __future__ import annotations

import time
from datetime import datetime
from zoneinfo import ZoneInfo

from quant_lab.ocim_v3.classifier import classify_tape
from quant_lab.ocim_v3.constants import PAIR_WINDOW_MS, PRODUCTION_WEIGHT
from quant_lab.ocim_v3.pairing import conservation_report, pair_prints
from quant_lab.ocim_v3.templates import match_structure
from quant_lab.ocim_v3.types import Print

NY = ZoneInfo("America/New_York")
TRADE_NS = int(datetime(2026, 12, 28, 15, 0, tzinfo=NY).timestamp() * 1e9)
QUOTE_NS = TRADE_NS - 20_000_000
MS = 1_000_000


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
    exchange: str | None = None,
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
        exchange=exchange,
        **kwargs,
    )


def _ids(group) -> frozenset[str]:
    return frozenset(p.print_id for p in group.prints)


def _assert_conserved(prints: list[Print], groups) -> None:
    leftover = conservation_report(prints, groups)
    assert leftover == {p.print_id: 0 for p in prints}
    seen: dict[str, int] = {}
    for g in groups:
        for a in g.allocations:
            seen[a.print_id] = seen.get(a.print_id, 0) + a.quantity
    for p in prints:
        assert seen.get(p.print_id, 0) == p.size


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_three_disjoint_verticals_same_timestamp_unique_partition():
    prints = [
        pr("a1", "P", 165, 1245, 8.0),
        pr("a2", "P", 230, 1245, 1.2),
        pr("b1", "P", 215, 5325, 2.4),
        pr("b2", "P", 220, 5325, 1.8),
        pr("c1", "P", 240, 225, 0.9),
        pr("c2", "P", 245, 225, 0.6),
    ]
    groups = pair_prints(prints)
    combos = [g for g in groups if g.kind == "COMBO"]
    assert len(combos) == 3
    assert {_ids(g) for g in combos} == {
        frozenset({"a1", "a2"}),
        frozenset({"b1", "b2"}),
        frozenset({"c1", "c2"}),
    }
    assert all(g.reason == "PARTITION_UNIQUE" for g in combos)
    assert all(match_structure(g.prints).structure_type == "VERTICAL" for g in combos)
    _assert_conserved(prints, groups)


def test_same_size_competing_pairings_stay_unknown():
    prints = [
        pr("v1", "C", 100, 10, 8.0),
        pr("v2", "C", 110, 10, 5.0),
        pr("v3", "C", 120, 10, 3.0),
        pr("v4", "C", 130, 10, 1.5),
    ]
    groups = pair_prints(prints)
    assert len(groups) == 1
    assert groups[0].kind == "UNKNOWN"
    assert groups[0].reason == "COMPETING_CANDIDATES"
    pair_sets = {tuple(sorted(c.print_ids)) for c in groups[0].candidates if len(c.print_ids) == 2}
    assert ("v1", "v2") in pair_sets
    assert ("v3", "v4") in pair_sets
    assert ("v1", "v3") in pair_sets
    _assert_conserved(prints, groups)
    tickets = classify_tape(prints)
    assert all(t.direction_label == "UNKNOWN" for t in tickets)


def test_iron_condor_vs_two_verticals_keeps_competing_covers():
    prints = [
        pr("p1", "P", 90, 10, 1.5),
        pr("p2", "P", 95, 10, 2.5),
        pr("c1", "C", 105, 10, 2.5),
        pr("c2", "C", 110, 10, 1.5),
    ]
    groups = pair_prints(prints)
    assert len(groups) == 1
    assert groups[0].kind == "UNKNOWN"
    assert groups[0].reason == "COMPETING_CANDIDATES"
    cand_sets = {frozenset(c.print_ids) for c in groups[0].candidates}
    assert frozenset({"p1", "p2", "c1", "c2"}) in cand_sets
    assert frozenset({"p1", "p2"}) in cand_sets
    assert frozenset({"c1", "c2"}) in cand_sets
    _assert_conserved(prints, groups)
    tickets = classify_tape(prints)
    assert tickets[0].direction_label == "UNKNOWN"
    assert tickets[0].structure_type == "UNKNOWN"


def test_butterfly_vs_ratio_plus_residual_is_not_forced_when_full_cover_competes():
    # Unique 1:2:1 butterfly is a full exact cover; a 1:2 ratio plus leftover
    # wing is not an alternate full cover, so the butterfly stays unique.
    prints = [
        pr("f1", "C", 100, 10, 12.0),
        pr("f2", "C", 110, 20, 6.0),
        pr("f3", "C", 120, 10, 2.0),
    ]
    groups = pair_prints(prints)
    assert len(groups) == 1
    assert groups[0].kind == "COMBO"
    assert match_structure(groups[0].prints).structure_type == "BUTTERFLY"
    _assert_conserved(prints, groups)


def test_ratio_and_calendar_diagonal_conserve_quantity():
    ratio_12 = [pr("r1", "C", 100, 100, 8.0), pr("r2", "C", 110, 200, 4.0)]
    ratio_23 = [pr("r3", "C", 100, 200, 8.0, ts=TRADE_NS + 20 * MS), pr("r4", "C", 110, 300, 4.0, ts=TRADE_NS + 20 * MS)]
    calendar = [
        pr("k1", "C", 100, 10, 4.0, expiry="2026-12-28", ts=TRADE_NS + 40 * MS),
        pr("k2", "C", 100, 10, 8.0, expiry="2027-03-19", ts=TRADE_NS + 40 * MS),
    ]
    diagonal = [
        pr("g1", "C", 100, 10, 4.0, expiry="2026-12-28", ts=TRADE_NS + 60 * MS),
        pr("g2", "C", 110, 10, 6.0, expiry="2027-03-19", ts=TRADE_NS + 60 * MS),
    ]
    for prints, expected in (
        (ratio_12, "RATIO"),
        (ratio_23, "RATIO"),
        (calendar, "CALENDAR"),
        (diagonal, "DIAGONAL"),
    ):
        groups = pair_prints(prints)
        assert len(groups) == 1 and groups[0].kind == "COMBO"
        assert match_structure(groups[0].prints).structure_type == expected
        _assert_conserved(prints, groups)


def test_missing_companion_leg_stays_unknown_combo_leg():
    prints = [pr("orphan", "C", 100, 20, 4.0, multi=True)]
    groups = pair_prints(prints)
    assert len(groups) == 1
    assert groups[0].kind == "COMBO_LEG"
    assert groups[0].reason == "COMBO_LEG_OTHERS_NOT_SEEN"
    _assert_conserved(prints, groups)
    got = classify_tape(prints)[0]
    assert got.structure_type == "COMBO_LEG_OTHERS_NOT_SEEN"
    assert got.direction_label == "UNKNOWN"
    assert got.direction_source != "SINGLE_LEG_TICK"


def test_different_venues_same_millisecond_do_not_merge():
    prints = [
        pr("x1", "C", 100, 10, 8.0, exchange="CBOE"),
        pr("x2", "C", 110, 10, 5.0, exchange="CBOE"),
        pr("y1", "C", 100, 10, 8.1, exchange="PHLX"),
        pr("y2", "C", 110, 10, 5.1, exchange="PHLX"),
    ]
    groups = pair_prints(prints)
    combos = [g for g in groups if g.kind == "COMBO"]
    assert {_ids(g) for g in combos} == {frozenset({"x1", "x2"}), frozenset({"y1", "y2"})}
    _assert_conserved(prints, groups)


def test_verified_native_id_may_span_venues():
    prints = [
        pr("n1", "C", 100, 10, 8.0, exchange="CBOE", native_combo_id="CX1", native_combo_id_verified=True),
        pr("n2", "C", 110, 10, 5.0, exchange="PHLX", native_combo_id="CX1", native_combo_id_verified=True),
    ]
    groups = pair_prints(prints)
    assert len(groups) == 1
    assert groups[0].kind == "COMBO"
    assert groups[0].reason == "NATIVE_COMBO_ID"
    _assert_conserved(prints, groups)


def test_identical_millisecond_duplicate_prints_are_not_overwritten():
    prints = [
        pr("d1", "C", 100, 25, 4.2, multi=False),
        pr("d2", "C", 100, 25, 4.2, multi=False),
    ]
    groups = pair_prints(prints)
    assert sorted(g.kind for g in groups) == ["STANDALONE", "STANDALONE"]
    assert {p.print_id for g in groups for p in g.prints} == {"d1", "d2"}
    _assert_conserved(prints, groups)

    combo_dups = [
        pr("m1", "P", 90, 40, 2.0, multi=True),
        pr("m2", "P", 90, 40, 2.0, multi=True),
    ]
    groups = pair_prints(combo_dups)
    assert {p.print_id for g in groups for p in g.prints} == {"m1", "m2"}
    assert all(g.kind != "STANDALONE" for g in groups)
    _assert_conserved(combo_dups, groups)


def test_nontransitive_window_does_not_span_beyond_limit():
    window_ms = PAIR_WINDOW_MS
    prints = [
        pr("t1", "C", 100, 10, 8.0, ts=TRADE_NS),
        pr("t2", "C", 110, 10, 5.0, ts=TRADE_NS + 4 * MS),
        pr("t3", "C", 120, 10, 3.0, ts=TRADE_NS + 8 * MS),
    ]
    groups = pair_prints(prints, window_ms=window_ms)
    spanned = [g for g in groups if {"t1", "t3"} <= {p.print_id for p in g.prints}]
    assert not spanned
    paired = [g for g in groups if g.kind == "COMBO" and _ids(g) == frozenset({"t1", "t2"})]
    assert paired
    leftover = [g for g in groups if "t3" in _ids(g)]
    assert leftover and leftover[0].kind == "COMBO_LEG"
    _assert_conserved(prints, groups)


def test_oversized_cluster_degrades_unknown_quickly():
    prints = [pr(f"z{i}", "C", 100 + i, 10, 5.0) for i in range(16)]
    t0 = time.perf_counter()
    groups = pair_prints(prints)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert len(groups) == 1
    assert groups[0].kind == "UNKNOWN"
    assert groups[0].reason == "CLUSTER_TOO_LARGE"
    _assert_conserved(prints, groups)


def test_unique_vertical_still_pairs_before_notional_filter():
    prints = [pr("u1", "C", 100, 10, 8.0), pr("u2", "C", 110, 10, 5.0)]
    groups = pair_prints(prints)
    assert len(groups) == 1 and groups[0].kind == "COMBO"
    _assert_conserved(prints, groups)
