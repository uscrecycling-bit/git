import numpy as np
import pandas as pd

from quant_lab import ta_research as ta


def prices(n=65):
    dates = pd.bdate_range("2020-10-01", periods=n)
    c = pd.Series(np.arange(n)/10 + 100, index=dates)
    return pd.DataFrame({"Open": c, "High": c+.8, "Low": c-.8, "Close": c, "Volume": 1000.})


def test_breakout_and_vwap_causal_and_prior_high_excludes_signal_bar():
    d = prices(70)
    d.iloc[62, d.columns.get_loc("Close")] = 110.
    flags, pivot = ta.breakouts(d, 20)
    assert flags.iloc[62] and pivot.iloc[62] == d.High.iloc[42:62].max()
    initial = ta.historical_support(d)
    changed = d.copy()
    changed.loc[d.index[64]:, ["High", "Low", "Close"]] *= 10
    new = ta.historical_support(changed)
    for key, value in initial.items():
        pd.testing.assert_series_equal(value.iloc[:65], new[key].iloc[:65])


def test_thin_flow_and_late_options_cannot_confirm():
    d = prices(65)
    f = pd.DataFrame({"大单净买":1., "成交额":100.}, index=d.index)
    f.iloc[59, 0] = np.nan
    flags = ta.fund_confirmation(f, d.index)
    assert pd.isna(flags.iloc[61]) and flags.iloc[63] == 1
    opt = pd.DataFrame({"PC成交":1.}, index=d.index)
    opt.iloc[50, 0] = 0.2
    confirmed = ta.options_confirmation(opt, d.index)
    assert confirmed.iloc[50] == 0 and confirmed.iloc[51] == 1


def test_retest_waits_and_cannot_use_later_bar_after_breakdown():
    d = prices(30)
    assert ta.retest_at(d, 5, 100) == 6
    d.loc[d.index[6], "Close"] = 94
    assert ta.retest_at(d, 5, 100) is None


def test_execution_and_intrabar_shape_ambiguity():
    d = prices(20)
    pnl, _ = ta.forward(d, 5, 1)
    a,b = d.Open.iloc[2],d.Close.iloc[6]
    assert np.isclose(pnl.iloc[1], (b-a-.001*(a+b))/a)
    both = pd.DataFrame({"High":[115.], "Low":[90.], "Close":[99.]})
    assert ta.evaluate_path(ta.Event("T9",0,"双底",1,100,110), both) == "失败"
    hit = pd.DataFrame({"High":[111.], "Low":[101.], "Close":[108.]})
    assert ta.evaluate_path(ta.Event("T10",0,"上升三角形",1,100,110), hit) == "达标"
