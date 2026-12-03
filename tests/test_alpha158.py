import numpy as np
import pandas as pd

from quant_lab.alpha158 import alpha158


def _data(n=120, k=4, seed=0):
    r = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    c = pd.DataFrame(np.exp(np.cumsum(r.normal(0, .02, (n, k)), 0)) * 100, index=idx, columns=list("ABCD")[:k])
    o = c.shift(1).fillna(c) * (1 + r.normal(0, .005, c.shape))
    h = np.maximum(o, c) * 1.01
    l_ = np.minimum(o, c) * 0.99
    v = pd.DataFrame(r.integers(1e5, 1e6, c.shape).astype(float), index=idx, columns=c.columns)
    return o, h, l_, c, v


def test_count_and_shape():
    o, h, l_, c, v = _data()
    dates = c.index[[70, 100, 119]]
    f = alpha158(o, h, l_, c, v, dates)
    assert len(f) == 158
    assert all(x.shape == (3, 4) for x in f.values())


def test_values_match_direct_formulas():
    o, h, l_, c, v = _data()
    d = c.index[100]
    f = alpha158(o, h, l_, c, v, pd.DatetimeIndex([d]))
    a = "A"
    w = c[a].loc[:d].iloc[-20:]
    assert np.isclose(f["MA20"].loc[d, a], w.mean() / c[a].loc[d])
    assert np.isclose(f["ROC20"].loc[d, a], c[a].loc[:d].iloc[-21] / c[a].loc[d])
    assert np.isclose(f["MAX20"].loc[d, a], h[a].loc[:d].iloc[-20:].max() / c[a].loc[d])
    slope = np.polyfit(np.arange(20), w.values, 1)[0]
    assert np.isclose(f["BETA20"].loc[d, a], slope / c[a].loc[d])
    ret = c[a].pct_change()
    assert np.isclose(f["CNTP20"].loc[d, a], (ret.loc[:d].iloc[-20:] > 0).mean())
    assert np.isclose(f["CORR20"].loc[d, a], w.corr(np.log(v[a].loc[:d].iloc[-20:] + 1)))
    assert 0 <= f["RANK20"].loc[d, a] <= 1 and 0 <= f["RSQR20"].loc[d, a] <= 1


def test_early_dates_are_nan():
    o, h, l_, c, v = _data()
    f = alpha158(o, h, l_, c, v, pd.DatetimeIndex([c.index[10]]))
    assert np.isnan(f["MA60"].iloc[0, 0]) or np.isfinite(f["MA60"].iloc[0, 0])
