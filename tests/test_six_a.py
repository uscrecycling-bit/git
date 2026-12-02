"""完整 6A 模型测试，用合成数据，不需要联网。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant_lab import factors, six_a  # noqa: E402


def make(n=1500, seed=0, drift=0.0003, start="2015-01-01", bump_month=None, bump=0.0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    r = rng.normal(drift, 0.01, n)
    if bump_month:
        r[idx.month == bump_month] += bump
    close = 100 * np.exp(np.cumsum(r))
    vol = rng.integers(1_000_000, 3_000_000, n).astype(float)
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": vol}, index=idx)


def test_seasonality_finds_planted_month_without_lookahead():
    prices = {"JULY": make(seed=1, bump_month=7, bump=0.004), "PLAIN": make(seed=2)}
    ea = six_a.ea_seasonality(prices)
    june_end = ea.loc["2019-06-28"]  # 6 月最后一个交易日：预测 7 月
    assert june_end["JULY"] > june_end["PLAIN"] + 0.03
    may_end = ea.loc["2019-05-31"]   # 5 月底预测的是 6 月，不应有特别信号
    assert abs(may_end["JULY"]) < 0.03
    # 第一年还没有历史，应为空
    assert ea.loc["2015-06-26"].isna().all()
    # 把 2019 年 7 月以后的价格改掉，2019-06-28 的值不应改变
    p2 = {k: v.copy() for k, v in prices.items()}
    p2["JULY"].loc["2019-07-01":, "Close"] *= 5
    assert six_a.ea_seasonality(p2).loc["2019-06-28", "JULY"] == pytest.approx(june_end["JULY"])


def test_fa_value_point_in_time():
    p = {"A": make(n=300, start="2020-01-01")}
    annual = {"A": pd.DataFrame({
        "fiscal_end": pd.to_datetime(["2019-12-31", "2020-12-31"]),
        "filed": pd.to_datetime(["2020-02-14", "2021-02-12"]),
        "net_income": [100.0, 300.0], "shares": [10.0, 10.0],
    })}
    v = six_a.fa_value(p, annual)["A"]
    assert pd.isna(v.loc["2020-02-14"])  # 申报当天还不能用
    close = p["A"]["Close"]
    assert v.loc["2020-02-18"] == pytest.approx(100 / (close.loc["2020-02-18"] * 10))
    assert v.loc["2021-02-12"] == pytest.approx(100 / (close.loc["2021-02-12"] * 10))
    assert v.loc["2021-02-16"] == pytest.approx(300 / (close.loc["2021-02-16"] * 10))


def test_exposure_rules():
    idx = pd.bdate_range("2020-01-01", periods=400)
    up = pd.Series(np.linspace(100, 200, 400), index=idx)
    down = pd.Series(np.r_[np.linspace(100, 200, 300), np.linspace(200, 120, 100)], index=idx)
    assert six_a.exposure(up).iloc[-1] == 1.0
    assert six_a.exposure(down).iloc[-1] == pytest.approx(0.7)
    panic = pd.Series(0.95, index=idx)
    pol = pd.DataFrame({"利率3月变化": 1.0, "期限利差": -0.5}, index=idx)
    assert six_a.exposure(down, panic, pol).iloc[-1] == pytest.approx(0.3)  # 1-0.3-0.2-0.1-0.1 = 0.3
    assert six_a.exposure(up, panic, pol).iloc[-1] == pytest.approx(0.8)    # 恐慌但趋势向上，不扣情绪分


def test_sentiment_range():
    rng = np.random.default_rng(0)
    vix = pd.Series(15 + rng.normal(0, 3, 500).cumsum() * 0.1, index=pd.bdate_range("2020-01-01", periods=500))
    s = six_a.sa_sentiment(vix).dropna()
    assert s.between(0, 1).all() and len(s) > 0


def test_rolling_ic_weights_prefers_predictive_factor_and_waits():
    prices = {f"S{i}": make(n=800, seed=i) for i in range(12)}
    fwd = factors.forward_returns(prices, 21)
    rng = np.random.default_rng(9)
    good = fwd + rng.normal(0, fwd.std().mean(), fwd.shape)
    noise = pd.DataFrame(rng.normal(size=fwd.shape), index=fwd.index, columns=fwd.columns)
    w = six_a.rolling_ic_weights({"good": good, "noise": noise}, fwd, horizon=21, window=252)
    assert (w.iloc[:80] == 0.5).all().all()           # 前期历史不够，等权
    assert w["good"].iloc[-200:].mean() > 0.8          # 后期主要用有效因子
    assert w.notna().all().all() and np.allclose(w.sum(axis=1), 1.0)

    # 某个因子前半段没有数据时，权重不能出现空值，每行仍然加总为 1
    late = good.copy()
    late.iloc[:400] = np.nan
    w2 = six_a.rolling_ic_weights({"late": late, "noise": noise}, fwd, horizon=21, window=252)
    assert w2.notna().all().all() and np.allclose(w2.sum(axis=1), 1.0)
    assert w2["late"].iloc[-100:].mean() > 0.8


def test_build_end_to_end_and_no_lookahead():
    prices = {f"S{i}": make(n=900, seed=i) for i in range(10)}
    index_close = make(n=900, seed=99)["Close"]
    cfg = six_a.SixAConfig(top_n=3)
    res = six_a.build(prices, cfg, index_close=index_close)
    assert set(res.factors) == {"TA", "MA", "EA"}
    gross = res.holdings.sum(axis=1)
    assert (gross <= 1 + 1e-9).all()
    assert len(res.returns) > 0 and res.returns.notna().all()
    picks = six_a.latest_picks(res)
    assert (picks["目标仓位"] > 0).sum() == 3

    # 改掉第 700 天之后的价格，之前的持仓不应改变
    p2 = {k: v.copy() for k, v in prices.items()}
    for v in p2.values():
        v.iloc[700:] *= np.linspace(1, 3, len(v) - 700)[:, None]
    res2 = six_a.build(p2, cfg, index_close=index_close)
    cut = res.holdings.index[650]
    pd.testing.assert_frame_equal(res.holdings.loc[:cut], res2.holdings.loc[:cut])


def test_fixed_weights():
    prices = {f"S{i}": make(n=500, seed=i) for i in range(6)}
    res = six_a.build(prices, six_a.SixAConfig(top_n=2, fixed_weights={"TA": 1}))
    assert (res.weights["TA"] == 1).all() and (res.weights["MA"] == 0).all()
