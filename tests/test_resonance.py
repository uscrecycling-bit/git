import numpy as np
import pandas as pd

from quant_lab import resonance as rs


def _data(seed=0, n=700):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    spy = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n))), index=idx)
    vix = pd.Series(np.clip(18 + np.cumsum(rng.normal(0, 0.8, n)), 9, 60), index=idx)
    vix3m = vix.rolling(5, min_periods=1).mean() + rng.normal(1, 1, n)
    wk = pd.date_range(idx[0], idx[-1], freq="W-WED")
    liq = pd.Series(np.cumsum(rng.normal(0, 10, len(wk))) + 6000, index=wk)
    tue = pd.date_range(idx[0], idx[-1], freq="W-TUE")
    cot = pd.DataFrame({"杠杆基金净占比": rng.normal(-0.1, 0.05, len(tue)),
                        "可用日": tue + pd.Timedelta(days=3)}, index=tue)
    hy = pd.Series(4 + np.cumsum(rng.normal(0, 0.03, n)), index=idx)
    return spy, vix, vix3m, cot, liq, hy


def test_future_changes_do_not_alter_past_signals():
    spy, vix, vix3m, cot, liq, hy = _data()
    a = rs.signals(spy, vix, vix3m, cot, liq, hy)
    t = spy.index[500]
    spy2, vix2, hy2 = spy.copy(), vix.copy(), hy.copy()
    spy2[spy2.index > t] *= 0.5
    vix2[vix2.index > t] = 80
    hy2[hy2.index > t] = 20
    liq2 = liq.copy(); liq2[liq2.index > t - pd.Timedelta(days=1)] = -1e6   # 周三数据周四公布，t 之后才可用的部分
    cot2 = cot.copy(); cot2.loc[cot2["可用日"] >= t, "杠杆基金净占比"] = 5.0
    b = rs.signals(spy2, vix2, vix3m, cot2, liq2, hy2)
    pd.testing.assert_frame_equal(a.loc[:t], b.loc[:t])


def test_counts_in_range():
    a = rs.signals(*_data(1))
    x = a["看多共振"].dropna()
    assert len(x) and x.between(0, 6).all()
    assert a["风险共振"].dropna().between(0, 4).all()
