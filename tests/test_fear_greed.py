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
