import pytest

from quant_lab import option_combo_names as cn


def leg(right, strike, side="unk", size=100, exp="270319", ticker="SPX", ns=1, multi=True):
    return {"ticker": ticker, "ns": ns, "multi": multi, "symbol": f"{ticker}{exp}{right}{int(strike * 1000):08d}", "size": size, "money": 1e6, "side": side}


@pytest.mark.parametrize("legs,kind,lean", [
    ([leg("C", 7400, "bull"), leg("C", 7700, "bear")], "看涨价差", "偏多"),
    ([leg("C", 7400, "bear"), leg("C", 7700, "bull")], "看涨价差", "偏空"),
    ([leg("P", 7000, "bull"), leg("P", 7300, "bear")], "看跌价差", "偏空"),  # 卖低买高
    ([leg("P", 7000, "bear"), leg("P", 7300, "bull")], "看跌价差", "偏多"),
    ([leg("C", 7400), leg("C", 7700, "bull")], "看涨价差", "方向不明"),
    ([leg("C", 7400, "bull"), leg("C", 7700, "bull")], "两笔看涨同方向", "偏多"),
    ([leg("C", 7400, "bull"), leg("C", 7400, "bear", exp="270617")], "看涨日历价差", "方向不明"),
    ([leg("C", 7490, "mid"), leg("P", 7490, "bull")], "同价看涨加看跌（跨式或合成仓）", "方向不明"),
    ([leg("C", 7490, "bull"), leg("P", 7490, "bull")], "合成仓", "偏多"),
    ([leg("C", 7490, "bull"), leg("P", 7490, "bear")], "买跨式", "赌大波动"),
    ([leg("C", 7700, "bear"), leg("P", 7000, "bear")], "风险反转", "偏空"),
    ([leg("C", 7700, "bear"), leg("P", 7000, "bull")], "卖宽跨式", "赌波动小"),
    ([leg("C", 300, "bull"), leg("C", 325, "bear", 200), leg("C", 350, "bull")], "看涨蝶式", "赌停在中间价附近"),
    ([leg(r, k, "bear") for r in "CP" for k in (7000, 8000)], "箱式（类似借贷）", "不赌涨跌"),
    ([leg(r, 7500, "bull", exp=e) for r in "CP" for e in ("270115", "270219")], "跨期换仓或日历跨式", "基本不赌涨跌"),
    ([leg("C", 7500, "bull")], "组合的一腿（其他腿没看到）", "方向不明"),
    ([leg("C", k) for k in (1, 2, 3, 4, 5)], "5 腿组合", "方向不明"),
])
def test_names(legs, kind, lean):
    got = cn.name(legs)
    assert (got["name"], got["lean"]) == (kind, lean)


def test_split_fills_are_one_leg():
    got = cn.name([leg("C", 7400, "bull", 60), leg("C", 7400, "bull", 40), leg("C", 7700, "bear", 100)])
    assert got["name"] == "看涨价差" and got["size"] == 100 and got["money"] == 3e6


def test_split_fills_that_disagree_have_no_direction():
    assert cn.name([leg("C", 7400, "bull", 60), leg("C", 7400, "bear", 40), leg("C", 7700, "bear", 100)])["lean"] == "方向不明"


def test_group_keeps_singles_apart():
    got = cn.group([leg("C", 7400, "bull", ns=5), leg("C", 7700, "bear", ns=5), leg("P", 300, "bull", ticker="AMD", ns=9, multi=False), leg("C", 7400, ns=6)])
    assert [(r["ticker"], r["name"], r["lean"]) for r in got] == [("AMD", "卖出单腿 Put", "偏多"), ("SPX", "组合的一腿（其他腿没看到）", "方向不明"), ("SPX", "看涨价差", "偏多")]


@pytest.mark.parametrize("right,side,word", [("C", "bull", "买入单腿 Call"), ("C", "bear", "卖出单腿 Call"), ("P", "bull", "卖出单腿 Put"), ("P", "bear", "买入单腿 Put"),
                                              ("C", "mid", "单腿 Call"), ("P", "unk", "单腿 Put")])
def test_single_leg_words(right, side, word):
    assert cn.group([leg(right, 300, side, multi=False)])[0]["name"] == word
