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
