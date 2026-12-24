from datetime import date

import pytest

from quant_lab import option_combo_names as cn


def leg(right, strike, side="unk", size=100, exp="270319", ticker="SPX", ns=1, multi=True):
    return {"ticker": ticker, "ns": ns, "multi": multi, "symbol": f"{ticker}{exp}{right}{int(strike * 1000):08d}", "size": size, "money": 1e6, "side": side}


@pytest.mark.parametrize("legs,kind,lean", [
    ([leg("C", 7400, "bull"), leg("C", 7700, "bear")], "Call Spread", "Bullish"),
    ([leg("C", 7400, "bear"), leg("C", 7700, "bull")], "Call Spread", "Bearish"),
    ([leg("P", 7000, "bull"), leg("P", 7300, "bear")], "Put Spread", "Bearish"),  # 卖低买高
    ([leg("P", 7000, "bear"), leg("P", 7300, "bull")], "Put Spread", "Bullish"),
    ([leg("C", 7400), leg("C", 7700, "bull")], "Call Spread", "Unclear"),
    ([leg("C", 7400, "bull"), leg("C", 7700, "bull")], "2x Call same side", "Bullish"),
    ([leg("C", 7400, "bull"), leg("C", 7400, "bear", exp="270617")], "Call Calendar", "Unclear"),
    ([leg("C", 7490, "mid"), leg("P", 7490, "bull")], "Straddle or Synthetic", "Unclear"),
    ([leg("C", 7490, "bull"), leg("P", 7490, "bull")], "Synthetic", "Bullish"),
    ([leg("C", 7490, "bull"), leg("P", 7490, "bear")], "Long Straddle", "Long vol"),
    ([leg("C", 7700, "bear"), leg("P", 7000, "bear")], "Risk Reversal", "Bearish"),
    ([leg("C", 7700, "bear"), leg("P", 7000, "bull")], "Short Strangle", "Short vol"),
    ([leg("C", 300, "bull"), leg("C", 325, "bear", 200), leg("C", 350, "bull")], "Call Butterfly", "Pin at middle"),
    ([leg(r, k, "bear") for r in "CP" for k in (7000, 8000)], "Box (financing)", "Neutral"),
    ([leg(r, 7500, "bull", exp=e) for r in "CP" for e in ("270115", "270219")], "Roll / Straddle Calendar", "Neutral"),
    ([leg("C", 7500, "bull")], "Combo leg (others not seen)", "Unclear"),
    ([leg("C", k) for k in (1, 2, 3, 4, 5)], "5-leg combo", "Unclear"),
])
def test_names(legs, kind, lean):
    got = cn.name(legs)
    assert (got["name"], got["lean"]) == (kind, lean)


def test_split_fills_are_one_leg():
    got = cn.name([leg("C", 7400, "bull", 60), leg("C", 7400, "bull", 40), leg("C", 7700, "bear", 100)])
    assert got["name"] == "Call Spread" and got["size"] == 100 and got["money"] == 3e6


def test_split_fills_that_disagree_have_no_direction():
    assert cn.name([leg("C", 7400, "bull", 60), leg("C", 7400, "bear", 40), leg("C", 7700, "bear", 100)])["lean"] == "Unclear"


def test_group_keeps_singles_apart():
    got = cn.group([leg("C", 7400, "bull", ns=5), leg("C", 7700, "bear", ns=5), leg("P", 300, "bull", ticker="AMD", ns=9, multi=False), leg("C", 7400, ns=6)])
    assert [(r["ticker"], r["name"], r["lean"]) for r in got] == [("AMD", "Put", "Bullish"), ("SPX", "Combo leg (others not seen)", "Unclear"), ("SPX", "Call Spread", "Bullish")]


@pytest.mark.parametrize("right,word", [("C", "Call"), ("P", "Put")])
def test_single_leg_is_just_call_or_put(right, word):
    assert cn.group([leg(right, 300, "bull", multi=False)])[0]["name"] == word


def test_detail_spells_out_each_leg():
    legs = cn.name([leg("C", 140, "bull", 1000, "270115"), leg("C", 165, "bear", 1000, "270219"), leg("P", 7.5, "mid", 1000, "270219")])["legs"]
    assert cn.detail(legs) == "BUY 1,000x 01/15/27 140 Call @10.00 + ? 1,000x 02/19/27 7.5 Put @10.00 + SELL 1,000x 02/19/27 165 Call @10.00"


def test_ticket_labels_every_order():
    t = leg("P", 300, "bull", 1000, "280121", "AMD", multi=False) | {"time": "09:31:43", "money": 2.875e6}
    info = {t["symbol"]: {"bid": 28.5, "ask": 29.6, "volume": 1900, "oi": 12062, "iv": 0.55}}
    assert cn.ticket(cn.group([t])[0], 490, date(2026, 12, 24), info).splitlines() == [
        "AMD SELL PUT $2.88M [BULLISH | LEAPS | DEEP OTM]", "Time 09:31:43 ET | Spot 490.00", "🟢 SELL 1,000x 01/21/28 300 Put @28.75",
        "   BID | $2.88M | 393 DTE | 38.8% OTM | BE 271.25 | Bid 28.50 / Ask 29.60 | Day Vol 1,900 | Prev OI 12,062 | Vol/OI 0.2x | IV 55.0%"]


def test_ticket_of_a_combo_skips_what_is_missing():
    both = cn.group([leg("C", 140, "bull", 10, "270115"), leg("C", 165, "bear", 10, "270219")])[0]
    got = cn.ticket({**both, "money": 2e7}, 150, date(2026, 12, 24)).splitlines()
    assert got[0] == "SPX Call Diagonal / Roll $20.00M [UNCLEAR | SHORT-TERM | ULTRA]" and got[1] == "Spot 150.00" and len(got) == 6
    assert not any(w in "".join(got) for w in ("BE", "Bid", "OI", "IV"))


@pytest.mark.parametrize("exp,strike,want", [("261224", 101, ["0DTE", "ATM"]), ("261231", 110, ["WEEKLY", "OTM"]), ("270617", 90, ["MID-TERM", "ITM"])])
def test_tags_by_days_and_distance(exp, strike, want):
    assert cn.tags(cn.group([leg("C", strike, "bull", exp=exp, multi=False)])[0], 100, date(2026, 12, 24)) == ["BULLISH", *want]


def test_two_deep_legs_of_a_box_are_not_bearish():
    """2026-12-24 10:10 SPX 1000 Call 6,423.04 + 11000 Put 3,549.42 = 9,972.46，约等于行权价差 10,000：借贷，不是看空。"""
    call = {**leg("C", 1000, "bear", 1000, "270115"), "money": 6423.04 * 1e5}
    put = {**leg("P", 11000, "bear", 1000, "270115"), "money": 3549.42 * 1e5}
    got = cn.name([call, put])
    assert (got["name"], got["lean"]) == ("Box (financing)", "Neutral")


@pytest.mark.parametrize("right,side,color", [("C", "bull", "🟢"), ("P", "bull", "🟢"), ("C", "bear", "🔴"), ("P", "bear", "🔴"), ("C", "mid", "⚪")])
def test_each_leg_has_its_own_color(right, side, color):
    assert cn.dot(cn.name([leg(right, 300, side)])["legs"][0]) == color


@pytest.mark.parametrize("text,tag", [("Multi Leg floor trade", "FLOOR"), ("Intermarket Sweep Order", "SWEEP"), ("Stock Options Auction", "STOCK-TIED | AUCTION"),
                                      ("Single Leg Cross Non ISO", "CROSS"), ("Automatic execution", ""), ("", "")])
def test_how_it_traded(text, tag):
    assert cn.how(text) == tag


@pytest.mark.parametrize("right,side,want", [("C", "bull", "ASK"), ("P", "bear", "ASK"), ("C", "bear", "BID"), ("P", "bull", "BID"), ("P", "mid", "MID"), ("C", "unk", "")])
def test_ask_or_bid(right, side, want):
    assert cn.where(right, side) == want


def test_repeat_and_split():
    minute, sec = 60 * 10**9, 10**9

    def rows(times, side="bull"):
        got = cn.group([leg("C", 520, side, multi=False, ns=t) for t in times])
        cn.mark_repeats(got)
        return {r.get("repeat") for r in got}
    assert rows([0, 10 * minute, 20 * minute]) == {"REPEAT 3x"}
    assert rows([0, sec // 2, sec]) == {"SPLIT 3x"}
    assert rows([0, 10 * minute]) == {None}  # 只有两次
    assert rows([0, 40 * minute, 80 * minute]) == {None}  # 隔太久
    assert rows([0, minute, 2 * minute], "mid") == {None}  # 分不出方向


def quoted(right, strike, px, bid, ask, size=1250, side="mid"):
    return leg(right, strike, side, size, exp="270331", ticker="SPY") | {"money": px * size * 100, "bid": bid, "ask": ask}


@pytest.mark.parametrize("low,high,right,lean,words", [
    ((39.75, 39.5, 39.9), (25.40, 25.3, 25.7), "C", "Bullish", "Net debit $14.35 ($1.79M) | BE 734.35 | Max profit $5.65 ($0.71M) | Max loss $14.35 ($1.79M)"),
    ((39.60, 39.5, 39.9), (25.60, 25.3, 25.7), "C", "Bearish", "Net credit $14.00 ($1.75M) | BE 734.00 | Max profit $14.00 ($1.75M) | Max loss $6.00 ($0.75M)"),
    ((10.05, 10.0, 10.4), (15.35, 15.0, 15.4), "P", "Bearish", "Net debit $5.30 ($0.66M) | BE 734.70 | Max profit $14.70 ($1.84M) | Max loss $5.30 ($0.66M)"),
    ((10.35, 10.0, 10.4), (15.05, 15.0, 15.4), "P", "Bullish", "Net credit $4.70"),
    ((39.70, 39.5, 39.9), (25.50, 25.3, 25.7), "C", "Unclear", "Net $14.20 (paid or received unclear) | BE 734.20"),
])
def test_spread_direction_comes_from_the_net_price(low, high, right, lean, words):
    row = cn.group([quoted(right, 720, *low), quoted(right, 740, *high)])[0]
    assert row["lean"] == lean
    assert words in cn.ticket(row, 740.0, date(2026, 12, 24))


def test_net_price_needs_every_quote():
    nan = float("nan")
    for bad in ({"bid": None}, {"ask": None}, {"bid": nan, "ask": nan}, {"bid": 30.0, "ask": 20.0}):
        assert cn.name([quoted("C", 720, 39.75, 39.5, 39.9) | bad, quoted("C", 740, 25.40, 25.3, 25.7)])["lean"] == "Unclear"
    assert cn.name([quoted("C", 720, 45, 39.5, 39.9), quoted("C", 740, 25.4, 25.3, 25.7)])["lean"] == "Unclear"  # 报价对不上


def test_butterfly_direction_from_net_price():
    legs = [quoted("C", 300, 30.2, 30, 30.2), quoted("C", 325, 15.0, 15, 15.2, 2500), quoted("C", 350, 5.2, 5, 5.2)]
    assert cn.name(legs)["lean"] == "Pin at middle"


def test_strange_net_price_is_not_calculated():
    assert cn.spread_line(cn.name([quoted("C", 720, 10, 9, 11), quoted("C", 740, 25, 24, 26)])) == ""


def test_delta_and_tilt():
    leg = {"right": "C", "strike": 100.0, "money": 4.0 * 100 * 10, "size": 10, "exp": "2027-03-24", "act": 1}
    today = date(2026, 12, 24)
    assert 0.5 < cn.delta(leg, 100.0, 90) < 0.6 and -0.5 < cn.delta({**leg, "right": "P"}, 100.0, 90) < -0.4
    assert cn.delta({**leg, "strike": 50.0, "money": 50.0 * 1000}, 100.0, 1) == 1.0
    row = {"lean": "Unclear", "legs": [leg, {**leg, "right": "P"}]}
    assert cn.tilt(row, 100.0, today) == "Neutral" and cn.tilt({"lean": "Unclear", "legs": [leg, {**leg, "right": "P", "act": -1}]}, 100.0, today) == "Bullish"
    assert cn.tilt({**row, "lean": "Neutral"}, 100.0, today) is None and cn.tilt(row, None, today) is None
