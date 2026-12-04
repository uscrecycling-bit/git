import importlib

import numpy as np
import pandas as pd
import pytest

study = importlib.import_module("examples.39_resonance_test")


def test_labels_use_open_execution_and_max_drawdown_from_in_period_peaks():
    dates = pd.bdate_range("2024-01-02", periods=7)
    opening = pd.Series([500, 100, 110, 104, 109, 108, 107], index=dates)
    close = pd.Series([1, 120, 105, 104, 106, 107, 106], index=dates, dtype=float)
    labels = study.forward_labels(opening, close, 2)
    assert labels.loc[dates[0], "entry"] == dates[1]
    assert labels.loc[dates[0], "exit"] == dates[3]
    expected = 1.04 * (1 - study.FEE) / (1 + study.FEE) - 1
    assert labels.loc[dates[0], "net_return"] == pytest.approx(expected)
    assert labels.loc[dates[0], "drawdown"] == pytest.approx(104 / 120 - 1)
    assert labels.iloc[-3:].isna().all().all()

    updated = close.copy()
    updated.iloc[4:] *= 100
    pd.testing.assert_frame_equal(labels.iloc[:2], study.forward_labels(opening, updated, 2).iloc[:2])
    close.iloc[2] = np.nan
    broken = study.forward_labels(opening, close, 2)
    assert pd.isna(broken.loc[dates[0], "drawdown"])
    assert broken.loc[dates[0], "net_return"] == pytest.approx(expected)


def test_discovery_and_validation_split_at_actual_trades():
    dates = pd.DatetimeIndex(["2017-12-26", "2017-12-27", "2017-12-28", "2017-12-29",
                              "2018-01-02", "2018-01-03", "2018-01-04"])
    p = pd.Series(100.0, index=dates)
    masks = study.periods(study.forward_labels(p, p, 1))
    assert masks["发现期"].loc["2017-12-27"]
    assert not any(m.loc["2017-12-28"] for m in masks.values())  # 买于分界前，卖于分界后
    assert masks["验证期"].loc["2017-12-29"]                 # 2018 年首日才成交
    assert not any(m.iloc[-1] for m in masks.values())


def test_cot_rolling_input_is_sorted_on_availability_and_does_not_use_unknown_releases():
    dates = pd.DatetimeIndex(["2025-10-07", "2025-10-14", "2025-10-21", "2025-10-28"])
    cot = pd.DataFrame({"杠杆基金净占比": [-0.1, 100.0, -0.3, -0.4],
                        "可用日": pd.NaT,
                        "可用日_推算": pd.to_datetime(["2025-11-07", None, "2025-11-01", "2025-11-14"])}, index=dates)
    observed = study.released_cot(cot)
    pd.testing.assert_index_equal(observed.index, dates[[2, 0, 3]])
    changed = cot.copy()
    changed.loc[dates[1], "杠杆基金净占比"] = -100.0
    pd.testing.assert_frame_equal(observed, study.released_cot(changed))


def test_comparison_keeps_missing_days_out_of_both_groups():
    dates = pd.bdate_range("2024-01-02", periods=9)
    values = pd.Series([0.03, 0.04, 0.02, np.nan, 0.01, 0.0, -0.01, 99.0, -99.0], index=dates)
    votes = pd.Series([4, 5, 6, 6, 0, 0, 1, 2, 3], index=dates)
    delta, t = study.contrast(values, votes.ge(4), votes.le(1), 2)
    assert delta == pytest.approx(0.03)
    assert np.isfinite(t) and t > 0


def test_exact_ten_percent_drawdown_counts_as_a_breach(capsys):
    days = pd.bdate_range("2024-01-02", periods=4)
    opening = pd.Series(100.0, index=days)
    close = pd.Series([100.0, 90.0, 100.0, 100.0], index=days)
    labels = study.forward_labels(opening, close, 2)
    votes = pd.Series(0.0, index=days)
    study.report_groups(labels, votes, votes, 2, risk=True)
    assert "+100.00%" in capsys.readouterr().out
