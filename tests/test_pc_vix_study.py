import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "62_pc_vix_study.py"
SPEC = importlib.util.spec_from_file_location("pc_vix_study", SCRIPT)
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def test_rolling_percentile_is_trailing_and_includes_current_day():
    series = pd.Series(np.arange(1.0, 261.0))
    got = study.rolling_percentile(series, 252)
    assert np.isnan(got.iloc[250])
    assert got.iloc[251] == 1.0
    changed_future = series.copy()
    changed_future.iloc[252:] = -10000
    pd.testing.assert_series_equal(got.iloc[:252], study.rolling_percentile(changed_future, 252).iloc[:252])


def test_extreme_segments_keep_only_the_first_day():
    dates = pd.bdate_range("2024-01-01", periods=6)
    mask = pd.Series([False, True, True, True, False, True], index=dates)
    assert study.first_of_run(mask).tolist() == [False, True, False, False, False, True]


def test_vix_signals_include_backwardation_start_and_contango_crossing():
    dates = pd.bdate_range("2020-01-01", periods=5)
    vix = pd.DataFrame({"VIX": [20, 22, 25, 18, 17], "VIX3M": [21, 21, 23, 20, 19],
                        "SKEW": [120, 121, 122, 123, 124]}, index=dates)
    signals = study.build_signals(pd.DataFrame(index=dates), vix)
    assert signals["VIX/VIX3M 倒挂首日"].tolist() == [False, True, False, False, False]
    assert signals["VIX/VIX3M 回落至1以下"].tolist() == [False, False, False, True, False]


def test_returns_use_next_open_holding_sessions_and_two_sided_cost():
    dates = pd.bdate_range("2024-01-01", periods=6)
    opens = pd.Series([100, 101, 102, 103, 104, 105], index=dates)
    got = study.net_forward_returns(opens, 2)
    expected = (103 / 101) * (1 - study.ONE_WAY_COST) ** 2 - 1
    assert got.iloc[0] == expected
    assert np.isnan(got.iloc[-2:]).all()


def test_small_samples_report_descriptives_without_inferential_p_values():
    frame = pd.DataFrame({"asset": [.01, .02, -.01], "excess": [.005, .01, -.02]})
    frame.attrs["horizon"] = 5
    result = study.summarize(frame)
    assert result["n"] == 3
    assert result["net_win"] == 2 / 3
    assert np.isnan(result["nw_t"])
    assert np.isnan(result["p"])


def test_stable_count_requires_same_direction_and_validation_significance():
    rows = [
        {"信号": "same", "标的": "SPY", "持有日": 5, "阶段": "发现期", "excess": .01, "n": 40, "p": .02},
        {"信号": "same", "标的": "SPY", "持有日": 5, "阶段": "验证期", "excess": .02, "n": 30, "p": .005},
        {"信号": "flip", "标的": "SPY", "持有日": 5, "阶段": "发现期", "excess": .01, "n": 40, "p": .02},
        {"信号": "flip", "标的": "SPY", "持有日": 5, "阶段": "验证期", "excess": -.02, "n": 40, "p": .005},
        {"信号": "few", "标的": "SPY", "持有日": 5, "阶段": "发现期", "excess": .01, "n": 40, "p": .02},
        {"信号": "few", "标的": "SPY", "持有日": 5, "阶段": "验证期", "excess": .02, "n": 20, "p": .001},
    ]
    assert study.stable_validation_count(pd.DataFrame(rows)) == 1
