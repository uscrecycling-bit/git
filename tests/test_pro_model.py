"""机构式模型测试，用合成数据，不需要联网。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant_lab import pro_model as pm  # noqa: E402

SECTORS = ["Tech", "Health", "Energy", "Finance"]


def synth(n_stocks=120, n_days=1300, seed=0, alpha_strength=0.0):
    """合成市场。alpha_strength > 0 时，"质量"高的股票每天多一点收益，用来检验模型能不能找到它。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n_days)
    tickers = [f"T{i:03d}" for i in range(n_stocks)]
    sectors = pd.Series([SECTORS[i % 4] for i in range(n_stocks)], index=tickers)
    quality = pd.Series(rng.normal(size=n_stocks), index=tickers)
    mkt = rng.normal(0.0003, 0.01, n_days)
    sec_shock = {s: rng.normal(0, 0.005, n_days) for s in SECTORS}
    rets = {}
    for i, t in enumerate(tickers):
        beta = 0.6 + 0.8 * rng.random()
        r = beta * mkt + sec_shock[sectors[t]] + rng.normal(0, 0.012, n_days) + alpha_strength * quality[t]
        rets[t] = r
    rets = pd.DataFrame(rets, index=idx)
    close = 50 * (1 + rets).cumprod()
    open_px = close.shift(1).fillna(50.0) * (1 + rng.normal(0, 0.001, close.shape))
    volume = pd.DataFrame(rng.integers(5e5, 5e6, close.shape).astype(float), index=idx, columns=tickers)
    market = pd.Series(100 * np.cumprod(1 + mkt), index=idx)
    # 年报：毛利/资产 与 quality 相关
    annual = {}
    for t in tickers:
        rows = []
        for k, y in enumerate(range(2014, 2020)):
            rev = 1e9 * (1.05 ** k)
            rows.append({"fiscal_end": pd.Timestamp(f"{y}-12-31"), "filed": pd.Timestamp(f"{y + 1}-02-20"),
                         "revenue": rev, "gross_profit": rev * (0.4 + 0.05 * quality[t]),
                         "net_income": rev * 0.1, "equity": 2e9, "assets": 4e9 * (1 - 0.1 * quality[t]),
                         "shares": 1e8})
        annual[t] = pd.DataFrame(rows)
    px = {"Open": open_px, "Close": close, "Volume": volume}
    return px, market, sectors, annual, quality


def test_sector_neutral_z():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    df = pd.DataFrame({"A": [1, 2], "B": [2, 3], "C": [3, 4], "D": [100, 100], "E": [101, 101], "F": [102, 102]},
                      index=idx, dtype=float)
    sec = pd.Series({"A": "x", "B": "x", "C": "x", "D": "y", "E": "y", "F": "y"})
    z = pm.sector_neutral_z(df, sec)
    assert np.allclose(z[["A", "B", "C"]].mean(axis=1), 0)
    assert np.allclose(z[["D", "E", "F"]].mean(axis=1), 0)
    assert z.loc[idx[0], "D"] == pytest.approx(z.loc[idx[0], "A"])  # 不同行业水平差异被消除


def test_winsorize():
    idx = pd.date_range("2020-01-31", periods=1, freq="ME")
    df = pd.DataFrame([list(range(99)) + [10_000]], index=idx, dtype=float)
    w = pm.winsorize(df)
    assert w.max(axis=1).iloc[0] < 200


def test_weights_sector_neutral_capped_and_full():
    px, market, sectors, annual, _ = synth()
    res = pm.run(px, market, sectors, annual, pm.ProConfig(max_weight=0.05))
    t = res.targets[res.targets.sum(axis=1) > 0]
    assert np.allclose(t.sum(axis=1), 1.0)
    assert (t.max(axis=1) <= 0.05 + 1e-9).all()
    # 行业权重 = 该行业在可投资池（流动性过滤后）中的占比
    sw = t.T.groupby(sectors).sum().T
    pool = res.eligible.loc[t.index].astype(float)
    expect = pool.T.groupby(sectors).sum().T.div(pool.sum(axis=1), axis=0)
    assert (sw - expect).abs().max().max() < 1e-9


def test_finds_planted_quality_alpha():
    px, market, sectors, annual, quality = synth(alpha_strength=0.0004, seed=3)
    res = pm.run(px, market, sectors, annual)
    ic = pm.ic_summary(res.composites, res.fwd)
    assert ic.loc["QUALITY", "月度IC均值"] > 0.07
    assert ic.loc["QUALITY", "t值"] > 3
    bench = pm.equal_weight_benchmark(px["Open"], res.eligible)
    # 只用质量因子时，组合应明显跑赢基准
    only_q = pm.run(px, market, sectors, annual, pm.ProConfig(composite_weights={"QUALITY": 1.0}))
    assert pm.performance(only_q.returns, bench)["超额年化"] > 0.02
    # 五类等权时，价值因子会抵消质量（质量好的股票涨多了就变贵），这是真实世界也有的现象；
    # 前进式 IC 加权应能识别并降低价值的权重，取得正超额
    wf = pm.run(px, market, sectors, annual, pm.ProConfig(walk_forward=True))
    assert pm.performance(wf.returns, bench)["超额年化"] > 0


def test_no_alpha_no_fake_edge():
    px, market, sectors, annual, _ = synth(alpha_strength=0.0, seed=5)
    res = pm.run(px, market, sectors, annual)
    ic = pm.ic_summary(res.composites, res.fwd)
    assert (ic["t值"].abs() < 3.5).all()


def test_no_lookahead():
    px, market, sectors, annual, _ = synth(seed=7)
    res = pm.run(px, market, sectors, annual)
    cut = res.rebal[30]
    px2 = {k: v.copy() for k, v in px.items()}
    after = px2["Close"].index > cut
    for k in ("Open", "Close"):
        px2[k].loc[after] *= np.random.default_rng(1).uniform(0.5, 2.0, px2[k].loc[after].shape)
    res2 = pm.run(px2, market, sectors, annual)
    pd.testing.assert_frame_equal(res.targets.loc[:cut], res2.targets.loc[:cut])
    first_after = res.returns.index[res.returns.index > cut][0]
    # 调仓日当天的收益要用到下一天开盘价，所以只比较到前一天
    pd.testing.assert_series_equal(res.returns.loc[:cut].iloc[:-1], res2.returns.loc[:cut].iloc[:-1])
    assert first_after > cut


def test_simulate_costs_and_drift():
    idx = pd.bdate_range("2020-01-01", periods=60)
    open_px = pd.DataFrame({"A": np.linspace(100, 160, 60), "B": np.full(60, 100.0)}, index=idx)
    rebal = pd.DatetimeIndex([idx[0], idx[30]])
    tgt = pd.DataFrame({"A": [0.5, 0.5], "B": [0.5, 0.5]}, index=rebal)
    costs = pd.DataFrame(10.0, index=rebal, columns=["A", "B"])
    rets, turnover, _ = pm.simulate(open_px, tgt, costs)
    assert turnover.iloc[0] == pytest.approx(0.5 / 1.001)  # 买入金额以扣费后的现金余额为准
    assert 0 < turnover.iloc[1] < 0.1              # A 涨了，权重漂移，第二次只需少量再平衡
    total = (1 + rets).prod() - 1
    assert 0.2 < total < 0.3                       # A 涨 60%，一半仓位 → 约 +27%，扣一点成本


@pytest.mark.parametrize(("second_target", "second_nav"), [([0.0, 0.0], 0.99), ([0.0, 1.0], 0.99 / 1.02)])
def test_simulate_charges_existing_position_on_sale(second_target, second_nav):
    days = pd.bdate_range("2024-01-02", periods=4)
    opens = pd.DataFrame(100.0, index=days, columns=["A", "B"])
    targets = pd.DataFrame([[1.0, 0.0], second_target], index=days[:2], columns=opens.columns)
    costs = pd.DataFrame({"A": [100.0, 100.0], "B": [200.0, 200.0]}, index=days[:2])
    returns, _, _ = pm.simulate(opens, targets, costs)
    assert 1.0 + returns.iloc[0] == pytest.approx(1.0 / 1.01)
    assert 1.0 + returns.iloc[1] == pytest.approx(second_nav)


def test_walk_forward_weights_have_no_future():
    px, market, sectors, annual, _ = synth(alpha_strength=0.0004, seed=3)
    res = pm.run(px, market, sectors, annual, pm.ProConfig(walk_forward=True))
    w = pd.DataFrame(res.weights_used)
    assert np.allclose(w.sum(axis=1), 1.0)
    assert (w.iloc[:25].round(6) == round(1 / w.shape[1], 6)).all().all()  # 前 24 个月等权
    assert w["QUALITY"].iloc[-6:].mean() > 1 / w.shape[1]  # 之后有效因子权重上升


def test_quintiles():
    px, market, sectors, annual, _ = synth(alpha_strength=0.0004, seed=3)
    res = pm.run(px, market, sectors, annual)
    qr = pm.quintile_returns(res.composites["QUALITY"], res.fwd, sectors)
    s = pm.quintile_summary(qr)
    assert s["多空年化"] > 0.03 and s["单调性"] > 0.8
