import numpy as np
import pandas as pd

from quant_lab import fear_greed as fg


def _d(n=1100, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n))), index=idx)
    return pd.DataFrame({"Close": c, "Volume": rng.uniform(1e6, 2e6, n)}, index=idx)


def test_range_no_lookahead_and_extremes():
    d = _d()
    s = fg.score(fg.components(d))
    assert s.dropna().between(0, 100).all()
    d2 = d.copy(); d2.iloc[900:, 0] *= 5
    s2 = fg.score(fg.components(d2))
    pd.testing.assert_series_equal(s.iloc[:900], s2.iloc[:900])
    # 连续暴涨后应偏贪婪，暴跌后应偏恐惧
    up = d.copy(); up.iloc[-30:, 0] = up["Close"].iloc[-31] * np.linspace(1.02, 1.6, 30)
    dn = d.copy(); dn.iloc[-30:, 0] = dn["Close"].iloc[-31] * np.linspace(0.98, 0.6, 30)
    assert fg.score(fg.components(up)).iloc[-1] > 75
    assert fg.score(fg.components(dn)).iloc[-1] < 25
    assert fg.label(95) == "极度贪婪" and fg.label(5) == "极度恐惧"


def test_v3_standardization_uses_prior_and_keeps_v2():
    d = _d()
    bench = _d(seed=1)["Close"]
    parts = fg.components(d, benchmark=bench)
    assert "20日风险偏好" in parts
    altered = bench.copy()
    altered.iloc[850:] *= 3
    pd.testing.assert_frame_equal(parts.iloc[:850], fg.components(d, benchmark=altered).iloc[:850])
    old = fg.score_v2(fg.components_v2(d))
    assert old.notna().any()
    assert not old.equals(fg.score(fg.components(d)))


def test_market_seven_parts_and_future_invariance():
    base = _d()
    idx = base.index
    close = pd.DataFrame({t: _d(seed=i)["Close"] for i, t in enumerate(("SPY","IEF","HYG","LQD","A","B"))})
    volume = pd.DataFrame({"A": base["Volume"], "B": base["Volume"] * 2})
    mask = volume.notna()
    vix = _d(seed=13)["Close"]
    pc = _d(seed=14)["Close"]
    original = fg.market_components(close, volume, mask, vix, pc)
    assert original.shape[1] == 7
    close.iloc[900:] *= 2
    pd.testing.assert_frame_equal(original.loc[:idx[899]], fg.market_components(close, volume, mask, vix, pc).loc[:idx[899]])
    assert fg.market_score(original).dropna().between(0, 100).all()
