"""#64 技术指标：规则冻结、无未来数据、次日开盘标签、成本与样本隔离。"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab.research_protocol import SEAL_START
from quant_lab.ta_indicators_64 import (
    COST, daily_excess, forward_open_returns, indicator_panels, member_mask,
    period_mask, pit_coverage, signal_masks, summarize_period,
)

ROOT = Path(__file__).resolve().parents[1]


def _panel(n=320, k=12, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    cols = [f"S{i}" for i in range(k)]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, (n, k)), axis=0)), idx, cols)
    open_ = close.shift(1).fillna(close)
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    volume = pd.DataFrame(rng.uniform(1e6, 3e6, (n, k)), idx, cols)
    return open_, high, low, close, volume


def test_indicators_and_signals_ignore_future_bars():
    open_, high, low, close, volume = _panel()
    t = 250
    pool = pd.DataFrame(True, index=close.index, columns=close.columns)
    a = indicator_panels(high, low, close, volume)
    future = close.copy()
    rng = np.random.default_rng(1)
    future.iloc[t + 1:] *= rng.uniform(0.5, 1.5, future.iloc[t + 1:].shape)
    high2, low2 = high.copy(), low.copy()
    high2.iloc[t + 1:] *= 1.4
    low2.iloc[t + 1:] *= 0.6
    vol2 = volume.copy()
    vol2.iloc[t + 1:] *= 3
    b = indicator_panels(high2, low2, future, vol2)
    for key in a:
        pd.testing.assert_frame_equal(a[key].iloc[: t + 1], b[key].iloc[: t + 1])
    sa = signal_masks(a, close, pool)
    sb = signal_masks(b, future, pool)
    for key in sa:
        pd.testing.assert_frame_equal(sa[key].iloc[: t + 1], sb[key].iloc[: t + 1])


def test_forward_return_starts_next_open_and_applies_one_way_cost():
    idx = pd.bdate_range("2020-01-01", periods=8)
    open_ = pd.DataFrame({"A": [10, 11, 12, 13, 14, 15, 16, 17]}, index=idx, dtype=float)
    close = open_ + 0.5
    fwd = forward_open_returns(open_, close, horizon=2, cost=COST)
    # t=0 → enter open[1]=11, exit open[3]=13
    gross = 13 / 11 - 1
    expect = (1 + gross) * (1 - COST) / (1 + COST) - 1
    assert abs(fwd.iloc[0, 0] - expect) < 1e-12
    # 计划退出日尚未出现的样本留空：horizon=2 时最后 horizon+1=3 行无标签
    assert fwd.iloc[-3:].isna().all().all()


def test_delist_uses_last_close_before_exit_not_future_prices():
    idx = pd.bdate_range("2020-01-01", periods=8)
    open_ = pd.DataFrame({"A": [10.0, 10.0, 10.0, np.nan, np.nan, np.nan, np.nan, np.nan]}, index=idx)
    close = pd.DataFrame({"A": [10.0, 10.5, 9.0, np.nan, np.nan, np.nan, np.nan, np.nan]}, index=idx)
    fwd = forward_open_returns(open_, close, horizon=3, cost=0.0)
    # t=0 enter open[1]=10, planned exit open[4] missing → last close in [1, 4) = 9.0
    assert abs(fwd.iloc[0, 0] - (9.0 / 10.0 - 1)) < 1e-12


def test_pit_coverage_counts_missing_prices_in_denominator():
    members = pd.DataFrame({"set": [{"A", "B"}]}, index=pd.to_datetime(["2020-01-01"]))
    idx = pd.bdate_range("2020-01-02", periods=2)
    close = pd.DataFrame({"A": [1.0, 1.1]}, index=idx)
    cov = pit_coverage(members, idx, close)
    assert (cov == 0.5).all()


def test_member_mask_does_not_use_future_snapshot():
    members = pd.DataFrame({"set": [{"A"}, {"A", "B"}]},
                           index=pd.to_datetime(["2020-01-01", "2020-01-10"]))
    idx = pd.bdate_range("2020-01-06", periods=6)
    mk = member_mask(members, idx, ["A", "B"])
    assert not bool(mk.loc["2020-01-09", "B"])
    assert bool(mk.loc["2020-01-10", "B"])


def test_period_mask_isolates_split_and_seal():
    sessions = pd.bdate_range("2020-12-01", periods=80)
    disc, val = period_mask(sessions, sessions, horizon=5, split=pd.Timestamp("2021-01-01"),
                            seal=pd.Timestamp("2021-03-01"))
    entry = sessions.searchsorted(sessions, side="right")
    exit_ = entry + 5
    for i, dt in enumerate(sessions):
        if disc[i]:
            assert exit_[i] < len(sessions) and sessions[exit_[i]] < pd.Timestamp("2021-01-01")
        if val[i]:
            assert entry[i] < len(sessions) and sessions[entry[i]] >= pd.Timestamp("2021-01-01")
            assert sessions[exit_[i]] < pd.Timestamp("2021-03-01")
        if exit_[i] < len(sessions) and sessions[exit_[i]] >= pd.Timestamp("2021-03-01"):
            assert not disc[i] and not val[i]


def test_obv_top_quintile_ranks_inside_pool_only():
    open_, high, low, close, volume = _panel(n=80, k=10, seed=3)
    pool = pd.DataFrame(True, index=close.index, columns=close.columns)
    pool.iloc[:, -2:] = False
    ind = indicator_panels(high, low, close, volume)
    sig = signal_masks(ind, close, pool)["OBV斜率前20%"]
    assert not sig.iloc[:, -2:].to_numpy().any()
    day = sig.index[40]
    n = int(pool.loc[day].sum())
    assert 1 <= int(sig.loc[day].sum()) <= max(1, int(np.ceil(0.20 * n)) + 1)


def test_stoch_rule_requires_prior_oversold_and_cross():
    idx = pd.bdate_range("2020-01-01", periods=6)
    close = pd.DataFrame({"A": [10.0, 10, 10, 10, 10, 10]}, index=idx)
    ind = {
        "ADX14": pd.DataFrame({"A": [0.0] * 6}, index=idx),
        "PDI14": pd.DataFrame({"A": [0.0] * 6}, index=idx),
        "MDI14": pd.DataFrame({"A": [1.0] * 6}, index=idx),
        "STOCH_K": pd.DataFrame({"A": [30.0, 15.0, 25.0, 40.0, 10.0, 12.0]}, index=idx),
        "STOCH_D": pd.DataFrame({"A": [28.0, 20.0, 18.0, 30.0, 15.0, 14.0]}, index=idx),
        "EMA9": pd.DataFrame({"A": [9.0] * 6}, index=idx),
        "EMA21": pd.DataFrame({"A": [10.0] * 6}, index=idx),
        "FROM_52W_HIGH": pd.DataFrame({"A": [-0.2] * 6}, index=idx),
        "OBV_SLOPE20": pd.DataFrame({"A": [0.0] * 6}, index=idx),
    }
    pool = pd.DataFrame(True, index=idx, columns=["A"])
    sig = signal_masks(ind, close, pool)["随机超卖金叉"]["A"]
    # day 2: yesterday K=15<20 and K crosses above D (15<=20 → 25>18)
    assert bool(sig.iloc[2])
    # day 5: yesterday K=10<20 but K still below D
    assert not bool(sig.iloc[5])


def test_daily_excess_and_summary_shapes():
    idx = pd.bdate_range("2020-01-01", periods=5)
    cols = list("ABCDE") + [f"X{i}" for i in range(50)]
    fwd = pd.DataFrame(0.01, index=idx, columns=cols)
    fwd.loc[:, "A"] = 0.03
    pool = pd.DataFrame(True, index=idx, columns=cols)
    signal = pd.DataFrame(False, index=idx, columns=cols)
    signal["A"] = True
    daily = daily_excess(signal, fwd, pool, min_pool=50)
    assert (daily["excess"] > 0).all()
    stats = summarize_period(daily["excess"], horizon=5)
    assert stats["n"] == 5 and stats["mean"] > 0


def test_example_module_loads():
    spec = importlib.util.spec_from_file_location(
        "e70", ROOT / "examples" / "70_ta_indicators_64.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "main")
    assert SEAL_START == pd.Timestamp("2025-07-01")
