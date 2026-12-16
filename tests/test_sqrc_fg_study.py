import numpy as np
import pandas as pd

from quant_lab import sqrc_fg_study as study


def test_optional_data_are_lagged_one_session():
    idx = pd.bdate_range("2024-01-01", periods=8)
    raw = pd.DataFrame({"动量": 0.0}, index=idx)
    option = pd.DataFrame({"pc_volume": np.arange(8.0), "atm_iv": np.arange(8.0) + 1}, index=idx)
    result = study.add_optional_components(raw, option, pd.Series(np.arange(8.0) / 10, index=idx))
    assert result.loc[idx[3], "PutCall"] == -1
    assert result.loc[idx[4], "PutCall"] == -1.5
    assert np.isclose(result.loc[idx[3], "卖空压力"], -.1)


def test_fear_rebound_and_greed_take_first_day_per_extreme_zone():
    idx = pd.bdate_range("2024-01-01", periods=11)
    score = pd.Series([40, 20, 18, 19, 24, 23, 26, 76, 80, 78, 70], index=idx)
    fear, greed = study.fear_events(score)
    assert list(idx[fear.to_numpy()]) == [idx[5]]
    assert list(idx[greed.to_numpy()]) == [idx[7]]


def test_score_requires_five_items_and_preserves_date_alignment():
    idx = pd.bdate_range("2020-01-01", periods=140)
    raw = pd.DataFrame({f"x{i}": np.linspace(0, 1, len(idx)) + np.sin(np.arange(len(idx)) / (i + 2))
                        for i in range(6)}, index=idx)
    raw.columns = ["动量", "强度", "RSI", "广度", "PutCall", "恐慌溢价"]
    score = study.point_in_time_score(raw)
    assert score.index.equals(idx)
    too_sparse = raw.copy()
    too_sparse.iloc[:, :2] = np.nan
    assert study.point_in_time_score(too_sparse).isna().all()


def test_open_to_open_uses_next_open_and_exit_horizon_with_costs():
    idx = pd.bdate_range("2024-01-01", periods=5)
    opens = pd.DataFrame({"AAA": [100, 101, 102, 110, 120]}, index=idx)
    closes = pd.DataFrame({"AAA": [100, 101, 102, 110, 120]}, index=idx)
    result = study.open_to_open(opens, closes, "AAA", signal_pos=0, horizon=2)
    assert np.isclose(result, 110 / 101 * (1 - .001) / (1 + .001) - 1)


def test_benchmark_uses_actual_early_liquidation_date():
    idx = pd.bdate_range("2024-01-01", periods=5)
    opens = pd.DataFrame({"SPY": [100, 101, 102, 110, 120]}, index=idx)
    closes = pd.DataFrame({"SPY": [100, 101, 105, 111, 121]}, index=idx)
    early = study.benchmark_to_exit(opens, closes, signal_pos=0, horizon=2, actual_exit_pos=2)
    planned = study.benchmark_to_exit(opens, closes, signal_pos=0, horizon=2, actual_exit_pos=3)
    assert np.isclose(early, 105 / 101 * (1 - .001) / (1 + .001) - 1)
    assert np.isclose(planned, 110 / 101 * (1 - .001) / (1 + .001) - 1)


def test_hurst_and_rs_are_defined_without_using_future_rows():
    idx = pd.bdate_range("2020-01-01", periods=300)
    a = pd.Series(np.exp(np.cumsum(np.sin(np.arange(300) / 7) * .01 + .001)), index=idx)
    h1, k1 = study.hurst_type(a.iloc[:252])
    b = pd.concat([a, pd.Series([1e100], index=[idx[-1] + pd.offsets.BDay()])])
    h2, k2 = study.hurst_type(b.iloc[:252])
    assert h1 == h2 and k1 == k2


def test_early_liquidation_uses_actual_exit_date_for_cohort_split():
    sessions = pd.bdate_range("2021-12-20", periods=20)
    signal = pd.DatetimeIndex([sessions[7]])
    entry = pd.DatetimeIndex([sessions[8]])
    # A 5-session planned exit crosses Jan 1, but this security's last close was before it.
    actual_exit = pd.DatetimeIndex([sessions[9]])
    discovery, validation = study.event_cohorts(signal, entry, actual_exit, 5, sessions)
    assert discovery.tolist() == [True]
    assert validation.tolist() == [False]


def test_cross_split_planned_hold_is_excluded():
    sessions = pd.bdate_range("2021-12-20", periods=20)
    signal = pd.DatetimeIndex([sessions[8]])
    entry = pd.DatetimeIndex([sessions[9]])
    exit_ = pd.DatetimeIndex([sessions[14]])
    discovery, validation = study.event_cohorts(signal, entry, exit_, 5, sessions)
    assert discovery.tolist() == [False]
    assert validation.tolist() == [False]





