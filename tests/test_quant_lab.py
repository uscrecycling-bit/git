"""用合成数据测试，不需要联网。运行：python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant_lab import backtest, factors, indicators, strategies  # noqa: E402


def make_prices(n=600, seed=0, drift=0.0003):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.003, n))
    return pd.DataFrame({
        "Open": open_, "High": np.maximum(open_, close) * 1.002,
        "Low": np.minimum(open_, close) * 0.998, "Close": close,
        "Volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
    }, index=idx)


def test_rsi_range_and_extremes():
    px = make_prices()
    r = indicators.rsi(px["Close"]).dropna()
    assert r.between(0, 100).all()
    up = pd.Series(np.arange(1, 50, dtype=float))
    assert indicators.rsi(up).iloc[-1] == 100


def test_buy_and_hold_matches_benchmark_without_cost():
    px = make_prices()
    res = backtest.run(px, strategies.buy_and_hold(px), cost_bps=0)
    # 第一天信号要到第二天才执行，所以策略比基准少第一天的收益
    expected = res.benchmark.iloc[-1] / res.benchmark.iloc[0]
    assert res.equity.iloc[-1] == pytest.approx(expected, rel=1e-12)


def test_costs_reduce_returns():
    px = make_prices()
    sig = strategies.rsi_mean_reversion(px)
    free = backtest.run(px, sig, cost_bps=0).equity.iloc[-1]
    paid = backtest.run(px, sig, cost_bps=20).equity.iloc[-1]
    assert paid < free


def test_no_lookahead():
    """把未来价格改掉，过去的回测结果不应该改变。"""
    px = make_prices()
    sig = strategies.rsi_mean_reversion(px)
    cut = 400
    a = backtest.run(px, sig, cost_bps=5).equity.iloc[: cut - 2]
    px2 = px.copy()
    px2.iloc[cut:] *= 3.0
    sig2 = strategies.rsi_mean_reversion(px2)
    b = backtest.run(px2, sig2, cost_bps=5).equity.iloc[: cut - 2]
    pd.testing.assert_series_equal(a, b)


def test_perfect_foresight_signal_is_caught_by_shift():
    """一个"偷看明天"的信号：如果引擎没有延迟执行，它会赚得离谱。"""
    px = make_prices(n=300)
    cheat = (px["Open"].shift(-1) / px["Open"] - 1 > 0).astype(float)
    res = backtest.run(px, cheat, cost_bps=0)
    perfect = (1 + (px["Open"].shift(-1) / px["Open"] - 1).clip(lower=0)).prod()
    assert res.equity.iloc[-1] < perfect * 0.5


def test_max_drawdown_and_sharpe_known_values():
    ret = pd.Series([0.1, -0.5, 0.2])
    s = backtest._stats(ret, 0.0)
    assert s["最大回撤"] == pytest.approx(-0.5)
    flat = backtest._stats(pd.Series([0.0] * 10), 0.0)
    assert np.isnan(flat["夏普比率"])


def test_trades_are_paired():
    px = make_prices()
    res = backtest.run(px, strategies.rsi_mean_reversion(px), cost_bps=0)
    t = res.trades
    if len(t):
        assert (pd.to_datetime(t["出场日"]) >= pd.to_datetime(t["进场日"])).all()


def test_ic_detects_planted_signal():
    """人为造一个和未来收益相关的因子，IC 应该明显为正。"""
    universe = {f"S{i}": make_prices(seed=i, drift=0.0) for i in range(15)}
    fwd = factors.forward_returns(universe, horizon=5)
    rng = np.random.default_rng(42)
    good = fwd + rng.normal(0, fwd.std().mean(), fwd.shape)
    noise = pd.DataFrame(rng.normal(size=fwd.shape), index=fwd.index, columns=fwd.columns)
    rep = factors.ic_report({"good": good, "noise": noise}, fwd)
    assert rep.loc["good", "IC均值"] > 0.3
    assert abs(rep.loc["noise", "IC均值"]) < 0.05


def test_composite_and_portfolio():
    universe = {f"S{i}": make_prices(seed=i) for i in range(10)}
    f = factors.compute(universe)
    score = factors.composite(f)
    w = factors.top_n_portfolio(score, n=3)
    sums = w.sum(axis=1)
    assert ((sums.round(9) == 1) | (sums == 0)).all()
    ret = factors.portfolio_returns(universe, w)
    assert ret.notna().all() and len(ret) > 0
