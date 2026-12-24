import pytest

from quant_lab import option_combo_names as cn


def leg(right, strike, side="unk", size=100, exp="270319", ticker="SPX", ns=1, multi=True):
    return {"ticker": ticker, "ns": ns, "multi": multi, "symbol": f"{ticker}{exp}{right}{int(strike * 1000):08d}", "size": size, "money": 1e6, "side": side}


@pytest.mark.parametrize("legs,kind,lean", [
    ([leg("C", 7400, "bull"), leg("C", 7700, "bear")], "Call 价差", "偏多"),
    ([leg("C", 7400, "bear"), leg("C", 7700, "bull")], "Call 价差", "偏空"),
    ([leg("P", 7000, "bull"), leg("P", 7300, "bear")], "Put 价差", "偏空"),  # 卖低买高
    ([leg("P", 7000, "bear"), leg("P", 7300, "bull")], "Put 价差", "偏多"),
    ([leg("C", 7400), leg("C", 7700, "bull")], "Call 价差", "方向不明"),
    ([leg("C", 7400, "bull"), leg("C", 7700, "bull")], "两笔 Call 同方向", "偏多"),
    ([leg("C", 7400, "bull"), leg("C", 7400, "bear", exp="270617")], "Call 日历价差", "方向不明"),
    ([leg("C", 7490, "mid"), leg("P", 7490, "bull")], "同价 Call 加 Put（跨式或合成仓）", "方向不明"),
    ([leg("C", 7490, "bull"), leg("P", 7490, "bull")], "合成仓", "偏多"),
    ([leg("C", 7490, "bull"), leg("P", 7490, "bear")], "买跨式", "赌大波动"),
    ([leg("C", 7700, "bear"), leg("P", 7000, "bear")], "风险反转", "偏空"),
    ([leg("C", 7700, "bear"), leg("P", 7000, "bull")], "卖宽跨式", "赌波动小"),
    ([leg("C", 300, "bull"), leg("C", 325, "bear", 200), leg("C", 350, "bull")], "Call 蝶式", "赌停在中间价附近"),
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
    assert got["name"] == "Call 价差" and got["size"] == 100 and got["money"] == 3e6


def test_split_fills_that_disagree_have_no_direction():
    assert cn.name([leg("C", 7400, "bull", 60), leg("C", 7400, "bear", 40), leg("C", 7700, "bear", 100)])["lean"] == "方向不明"


def test_group_keeps_singles_apart():
    got = cn.group([leg("C", 7400, "bull", ns=5), leg("C", 7700, "bear", ns=5), leg("P", 300, "bull", ticker="AMD", ns=9, multi=False), leg("C", 7400, ns=6)])
    assert [(r["ticker"], r["name"], r["lean"]) for r in got] == [("AMD", "Put", "偏多"), ("SPX", "组合的一腿（其他腿没看到）", "方向不明"), ("SPX", "Call 价差", "偏多")]


@pytest.mark.parametrize("right,word", [("C", "Call"), ("P", "Put")])
def test_single_leg_is_just_call_or_put(right, word):
    assert cn.group([leg(right, 300, "bull", multi=False)])[0]["name"] == word


def test_detail_spells_out_each_leg():
    legs = cn.name([leg("C", 140, "bull", 27500, "270115"), leg("C", 165, "bear", 27500, "270219"), leg("P", 7.5, "mid", 1, "270219")])["legs"]
    assert cn.detail(legs) == "买 27-01-15 140 Call 27,500 张 ＋ ？ 27-02-19 7.5 Put 1 张 ＋ 卖 27-02-19 165 Call 27,500 张"
