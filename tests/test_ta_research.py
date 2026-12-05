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


def test_t7_control_matches_the_same_stock_and_registered_pair_across_dates():
    import runpy
    from pathlib import Path

    report = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/49_ta_research.py"))
    d = pd.DataFrame({"group": ["触碰", "后续对照", "后续对照"], "symbol": ["A", "A", "B"], "match": [7, 7, 7],
                      "date": pd.to_datetime(["2023-01-10", "2023-01-13", "2023-01-10"]),
                      "outcome": ["守住", "跌破", "守住"], "excess": [.02, -.01, 10.]})
    out = dict(report["matched_comparisons"](d, "T7/VWAP"))
    assert np.isclose(out["触碰−同股同月后续对照超额"].loc["2023-01-10"], .03)
    assert out["触碰−同股同月后续对照守住率"].loc["2023-01-10"] == 1


def test_triangle_parser_matches_actual_top_and_bottom_wording():
    d = prices(94)

    def labels(frame, scoring_only):
        return [("上升三角形", "低点 99.00 → 100.00 → 101.00，顶边 ≈ 105.20，已向上突破，量度目标 ≈ 111.40"),
                ("下降三角形", "高点 122.00 → 115.00 → 109.00，底边 ≈ 105.20，已向下跌破，量度目标 ≈ 88.40")]

    out = list(ta.pattern_events(d, labels))
    assert len(out) == 2 and all(e.test == "T10" for e in out)
    assert [(e.side, e.level, e.target) for e in out] == [(1, 105.2, 111.4), (-1, 105.2, 88.4)]


def test_t7_control_is_forward_nonoverlapping_and_prefix_invariant():
    dates = pd.bdate_range("2023-01-02", periods=27)
    hit = np.zeros(len(dates), dtype=bool)
    hit[[4, 5, 17]] = True
    control = np.ones(len(dates), dtype=bool)
    control[hit] = False
    source = np.ones(len(dates), dtype=int)
    source[14] = 2  # a different pool cannot take the first eligible slot
    result = list(ta.prospective_support_pairs(dates, hit, control, source))
    assert result == [(4, 15), (5, 16)]
    assert list(ta.prospective_support_pairs(dates[:16], hit[:16], control[:16], source[:16])) == [(4, 15)]
