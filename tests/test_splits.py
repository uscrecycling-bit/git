import pandas as pd

from quant_lab.valuation import splits as sp

F = pd.to_datetime(["2019-05-01", "2019-08-01", "2019-11-01", "2020-02-01", "2020-05-01", "2020-08-01"])


def d(sh, assets=None):
    return pd.DataFrame({"filed": F, "稀释股数": sh, "总资产": assets or [10.0] * 6})


def test_clean_split_found_and_factor_only_applies_before():
    ev = sp.from_shares(d([100, 100, 101, 404, 405, 406]))
    assert ev == [(F[3], 4.0)]
    assert sp.factor(ev, "2019-11-01") == 4 and sp.factor(ev, "2020-02-01") == 1 and sp.factor([], "2020-01-01") == 1


def test_reverse_split():
    assert sp.from_shares(d([800, 800, 800, 100, 100, 100])) == [(F[3], 1 / 8)]


def test_merger_and_glitch_are_not_splits():
    assert sp.from_shares(d([100, 100, 100, 200, 200, 200], [10, 10, 10, 25, 25, 25])) == []     # 并购换股：资产同时翻倍
    assert sp.from_shares(d([100, 100, 200, 100, 100, 100])) == []                               # 单次数据错误
    assert sp.from_shares(d([100, 100, 100, 172, 172, 172])) == []                               # 不是整数倍


def test_market_cap_is_continuous_across_a_split():
    ev = [(pd.Timestamp("2020-01-15"), 4.0)]
    adj_price = 25.0                                              # 拆股调整后的价格，前后都是 25
    assert 100 * sp.factor(ev, "2019-11-01") * adj_price == 400 * sp.factor(ev, "2020-02-01") * adj_price
