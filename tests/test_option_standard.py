"""O02 统一标准测试。全部是合成数据。"""
import pytest

from quant_lab import option_standard as st

T = 1_800_000_000_000_000_000
NEAR, FAR = "2027-01-15", "2027-03-19"
_n = iter(range(10**6))


def leg(right, strike, price=2.0, bid=None, ask=None, size=10, expiry=NEAR, ns=T, multi=True, ok=True, und="SPY", **kw):
    return st.Leg(str(next(_n)), und, expiry, strike, right, size, price, ns, kw.pop("exchange", "C"), multi,
                  bid=bid, ask=ask, quote_ok=ok and bid is not None, **kw)


def at(right, strike, where, size=10, **kw):
    """报价 5.00–6.00，成交在 where 位置。"""
    return leg(right, strike, 5.0 + where, 5.0, 6.0, size, **kw)


@pytest.mark.parametrize("right,where,want,strength", [
    ("C", 1.0, "BULL", "强"), ("C", 0.6, "BULL", "弱"), ("C", 0.59, "NEUT", ""), ("C", 0.41, "NEUT", ""),
    ("C", 0.4, "BEAR", "弱"), ("C", 0.0, "BEAR", "强"), ("P", 1.0, "BEAR", "强"), ("P", 0.0, "BULL", "强"),
    ("C", 2.0, "BULL", "强"), ("C", 2.01, "?", ""), ("C", -1.01, "?", ""),
])
def test_single_leg(right, where, want, strength):
    r = st.read([at(right, 100, where, multi=False)])
    assert (r.direction, r.strength, r.structure) == (want, strength, "SINGLE")


def test_missing_or_stale_quote_is_unknown():
    assert st.read([leg("C", 100, multi=False)]).direction == "?"
    x = leg("C", 100, 6.0, multi=False)
    assert st.read([st.with_quote(x, 5.0, 6.0, T - 1_500 * st.MS)]).direction == "BULL"
    for quote_ns in (T - 1_501 * st.MS, T + 1, T - 11 * 3600 * st.SECOND, None):
        assert st.read([st.with_quote(x, 5.0, 6.0, quote_ns)]).reason == "QUOTE_MISSING"


def spread(right, low, high, **kw):
    return [leg(right, 600, *low, **kw), leg(right, 610, *high, **kw)]


def test_vertical_uses_net_price():
    bought = st.read(spread("C", (5.20, 5.00, 5.20), (2.00, 2.00, 2.20)))
    sold = st.read(spread("C", (5.00, 5.00, 5.20), (2.20, 2.00, 2.20)))
    assert (bought.direction, bought.position, bought.strength) == ("BULL", 1.0, "强")
    assert (sold.direction, sold.position) == ("BEAR", 0.0)
    put_bought = st.read(spread("P", (2.00, 2.00, 2.20), (5.20, 5.00, 5.20)))
    put_sold = st.read(spread("P", (2.20, 2.00, 2.20), (5.00, 5.00, 5.20)))
    assert (put_bought.direction, put_sold.direction) == ("BEAR", "BULL")
    assert st.read(spread("C", (5.10, 5.00, 5.20), (2.10, 2.00, 2.20))).direction == "NEUT"


def test_boundaries_are_exact_decimals():
    r = st.read(spread("C", (5.04, 5.00, 5.10), (2.04, 2.00, 2.10)))  # 0.5
    assert r.direction == "NEUT"
    r = st.read(spread("C", (5.06, 5.00, 5.10), (2.04, 2.00, 2.10)))  # 恰好 0.6
    assert r.position == 0.6 and r.direction == "BULL"


def test_one_missing_leg_quote_blocks_direction_but_keeps_structure():
    a, b = spread("C", (5.20, 5.00, 5.20), (2.00, None, None))
    r = st.read([a, b])
    assert (r.structure, r.direction, r.reason) == ("VERTICAL", "?", "QUOTE_MISSING")


@pytest.mark.parametrize("legs,want", [
    ([("C", 100, NEAR, 1), ("C", 100, FAR, 1)], "CALENDAR"),
    ([("C", 100, NEAR, 1), ("C", 110, FAR, 1)], "DIAGONAL"),
    ([("C", 100, NEAR, 1), ("C", 110, NEAR, 2)], "RATIO"),
    ([("C", 100, NEAR, 1), ("C", 110, NEAR, 9)], "UNKNOWN"),
    ([("C", 100, NEAR, 1), ("P", 100, NEAR, 1)], "STRADDLE_OR_SYNTHETIC"),
    ([("C", 110, NEAR, 1), ("P", 90, NEAR, 1)], "STRANGLE_OR_RR"),
    ([("C", 100, NEAR, 1), ("P", 100, FAR, 1)], "CROSS_EXPIRY_CP"),
    ([("C", 100, NEAR, 1), ("C", 110, NEAR, 2), ("C", 120, NEAR, 1)], "BUTTERFLY"),
    ([("C", 100, NEAR, 1), ("C", 110, NEAR, 1), ("C", 120, NEAR, 1), ("C", 130, NEAR, 1)], "CONDOR"),
    ([("P", 90, NEAR, 1), ("P", 100, NEAR, 1), ("C", 100, NEAR, 1), ("C", 110, NEAR, 1)], "IRON"),
    ([("C", 100, NEAR, 1), ("C", 110, NEAR, 1), ("P", 100, NEAR, 1), ("P", 110, NEAR, 1)], "BOX"),
    ([("C", 100, NEAR, 1), ("C", 110, NEAR, 1), ("C", 100, FAR, 1), ("C", 110, FAR, 1)], "VERTICAL_ROLL"),
    ([("C", 100, NEAR, 1), ("P", 100, NEAR, 1), ("C", 100, FAR, 1), ("P", 100, FAR, 1)], "JELLY_ROLL"),
    ([("C", 100, NEAR, 1)], "ORPHAN"),
])
def test_structures_do_not_depend_on_order_or_total_size(legs, want):
    for scale in (1, 250):
        made = [leg(r, k, size=q * scale, expiry=e) for r, k, e, q in legs]
        assert st.structure_of(made)[0] == st.structure_of(made[::-1])[0] == want
        assert st.read(made).name == st.NAMES[want]


def test_split_fills_of_one_leg_are_one_leg():
    legs = [leg("C", 600, size=4), leg("C", 600, size=6), leg("C", 610, size=10)]
    assert st.structure_of(legs)[0] == "VERTICAL"


def test_box_is_neutral_without_quotes_straddle_needs_them():
    box = [leg(r, k) for r in "CP" for k in (100, 110)]
    assert (st.read(box).direction, st.read(box).reason) == ("NEUT", "FINANCING")
    assert st.read([leg("C", 100), leg("P", 100)]).direction == "?"


@pytest.mark.parametrize("c,p,structure,direction", [
    (1.0, 1.0, "STRADDLE", "NEUT"), (0.0, 0.0, "STRADDLE", "NEUT"),
    (1.0, 0.0, "SYNTHETIC", "BULL"), (0.0, 1.0, "SYNTHETIC", "BEAR"), (0.5, 1.0, "STRADDLE_OR_SYNTHETIC", "NEUT"),
])
def test_straddle_or_synthetic(c, p, structure, direction):
    r = st.read([at("C", 100, c), at("P", 100, p)])
    assert (r.structure, r.direction) == (structure, direction)


def test_risk_reversal_and_strangle():
    assert st.read([at("C", 110, 1.0), at("P", 90, 0.0)]).structure == "RISK_REVERSAL"
    assert st.read([at("C", 110, 1.0), at("P", 90, 1.0)]).structure == "STRANGLE"


def test_diagonal_needs_delta():
    def pair(d1, d2):
        return [leg("C", 100, 3.0, 3.0, 3.2, delta=d1), leg("C", 110, 5.2, 5.0, 5.2, expiry=FAR, delta=d2)]
    assert st.read(pair(None, 0.6)).reason == "DELTA_MISSING"
    assert st.read(pair(0.3, 0.6)).direction == "BULL"
    assert st.read(pair(0.7, 0.4)).direction == "BEAR"
    assert st.read(pair(0.5, 0.5)).direction == "NEUT"


def box_roll(gap_ns, size2=5000):
    one = [("C", 7000, NEAR), ("P", 8000, NEAR), ("P", 7000, FAR), ("C", 8000, FAR)]
    two = [("P", 7000, NEAR), ("C", 8000, NEAR), ("C", 7000, FAR), ("P", 8000, FAR)]
    return ([leg(r, k, size=5000, expiry=e, und="SPX") for r, k, e in one]
            + [leg(r, k, size=size2, expiry=e, ns=T + gap_ns, und="SPX") for r, k, e in two])


def test_box_roll_joins_two_orders_within_one_second_only():
    for gap in (0, 300 * st.MS, st.SECOND):
        (r,) = st.read_all(box_roll(gap))
        assert (r.structure, r.direction, len(r.legs)) == ("BOX_ROLL", "NEUT", 8)
    assert len(st.read_all(box_roll(st.SECOND + 1))) == 2
    assert len(st.read_all(box_roll(st.MS, size2=4000))) == 2


def test_grouping_rules_and_no_print_is_lost():
    prints = [leg("C", 100), leg("C", 110), leg("C", 100, exchange="X"), leg("C", 110, ns=T + 2 * st.MS),
              leg("C", 100, multi=False), leg("P", 100, stock_tied=True, ns=T + 5 * st.MS),
              leg("C", 100, und="SPX", ns=T + 9 * st.MS), leg("C", 110, und="SPXW", ns=T + 9 * st.MS)]
    reads = st.read_all(prints)
    assert sorted(x.id for r in reads for x in r.legs) == sorted(x.id for x in prints)
    got = sorted(r.structure for r in reads)
    assert got == ["ORPHAN", "ORPHAN", "SINGLE", "STOCK_TIED", "VERTICAL", "VERTICAL"]
    assert st.coverage(reads)["orphans"] == 2 and st.coverage(reads)["accuracy"] == "N/A"


def test_oi_compares_data_dates_not_save_dates():
    day = "2026-12-28"
    assert st.oi_note(day, 100, ("2026-12-24", 500), ("2026-12-28", 590)) == "多半新开仓"
    assert st.oi_note(day, 100, ("2026-12-24", 500), ("2026-12-28", 440)) == "多半平仓"
    assert st.oi_note(day, 100, ("2026-12-24", 500), ("2026-12-28", 510)) == "看不出"
    for after in (("2026-12-24", 500), None):
        assert st.oi_note(day, 100, ("2026-12-24", 500), after) == "等更新"
    assert st.roll_note({NEAR: "多半平仓", FAR: "多半新开仓"}) == "多半移仓"
    assert st.roll_note({NEAR: "多半新开仓", FAR: "多半新开仓"}) == ""
