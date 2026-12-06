import numpy as np
import pandas as pd

from quant_lab import extra_factors as xf


def _panel():
    idx = pd.bdate_range("2020-01-01", periods=300)
    cols = ["AAA", "BRK-B"]
    rng = np.random.default_rng(0)
    close = pd.DataFrame(100 + rng.standard_normal((300, 2)).cumsum(0), index=idx, columns=cols)
    vol = pd.DataFrame(1e6, index=idx, columns=cols)
    fin = pd.concat([pd.DataFrame({"date": idx, "ticker": t, "short": 2e5 + 1e4 * rng.random(300), "total": 4e5})
                     for t in ("AAA", "BRK.B")])
    return close, vol, fin


def test_darkpool_no_lookahead_and_ticker_map():
    close, vol, fin = _panel()
    a = xf.darkpool_factors(fin, close, vol)
    t = close.index[200]
    fin2 = fin.copy()
    fin2.loc[fin2["date"] > t, "short"] *= 3      # 改未来数据
    b = xf.darkpool_factors(fin2, close, vol)
    for k in xf.DP_NAMES:
        pd.testing.assert_series_equal(a[k].loc[t], b[k].loc[t])
    assert a["场外成交占比20"]["BRK-B"].dropna().round(3).eq(0.4).all()   # BRK.B → BRK-B


def test_fundamentals_filed_strictly_before():
    fund = pd.DataFrame({"ticker": ["AAA"] * 2, "filed": pd.to_datetime(["2021-01-29", "2021-03-01"]),
                         "field": ["SUE"] * 2, "value": [1.0, 2.0]})
    dates = pd.DatetimeIndex(["2021-02-26", "2021-03-01", "2021-03-31", "2022-06-30"])
    f = xf.fundamental_factors(fund, dates, ["AAA"])["SUE"]["AAA"]
    assert f.iloc[0] == 1.0 and f.iloc[1] == 1.0 and f.iloc[2] == 2.0   # 申报当天不可用
    assert np.isnan(f.iloc[3])                                          # 超过 400 天算缺失
