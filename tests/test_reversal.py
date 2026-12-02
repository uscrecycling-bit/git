import numpy as np
import pandas as pd

from quant_lab import reversal as rv


def _series(vals):
    idx = pd.bdate_range("2020-01-01", periods=len(vals))
    return pd.Series(vals, idx, dtype=float)


def test_follow_through_day_found_and_reset():
    c = _series([100, 95, 90, 91, 92, 92.5, 94, 95])  # 低点 90，第 5 天(94)涨 1.6%
    v = _series([1, 1, 1, 1, 1, 1, 2, 1])
    low_d = c.idxmin()
    assert rv.follow_through_day(c, v, low_d) == c.index[6]
    c2 = _series([100, 90, 91, 89, 95])  # 跌破低点 → 失败
    assert rv.follow_through_day(c2, _series([1, 1, 1, 1, 2]), c2.index[1]) is None


def test_breadth_and_zweig():
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(0)
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (300, 20)), axis=0)), idx)
    br = rv.breadth_series(close, pd.DataFrame(1.0, idx, close.columns))
    assert br["站上50日线%"].dropna().between(0, 100).all()
    assert br["上涨成交占比"].dropna().between(0, 1).all()
    br.loc[idx[100:110], "上涨占比"] = 0.2
    br.loc[idx[110:116], "上涨占比"] = 1.0
    assert rv.zweig_thrust(br).loc[idx[110:120]].sum() == 1


def test_analog_study_detects_v_shape():
    up = list(np.linspace(100, 120, 260))
    vals = up + [110, 105, 100, 104, 108, 112] + list(np.linspace(112, 130, 150))
    c = _series(vals)
    ev, summ = rv.analog_study(c, drawdown=0.10, rebound=0.07)
    assert len(ev) == 1 and ev["63日后"].iloc[0] > 0
    assert set(summ["持有期"]) == {"21日", "63日", "126日"}
