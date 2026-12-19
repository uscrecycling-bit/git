import pandas as pd

from quant_lab.dp_position import position_rolling_mean


def test_dp_position_is_compared_with_its_own_trailing_20_day_mean():
    idx = pd.bdate_range("2026-01-01", periods=22)
    s = pd.Series([10.0] * 20 + [12.0, 8.0], index=idx)
    avg, state = position_rolling_mean(s)

    assert pd.isna(avg.iloc[18])  # warm-up requires 20 observations
    assert avg.iloc[19] == 10.0
    assert state.iloc[20] == "Above 20d mean"
    assert state.iloc[21] == "Below 20d mean"


def test_dp_position_does_not_use_zero_as_direction_threshold():
    idx = pd.bdate_range("2026-01-01", periods=20)
    s = pd.Series([-10.0] * 20, index=idx)
    avg, state = position_rolling_mean(s)

    assert avg.iloc[-1] == -10.0
    assert state.iloc[-1] == "At 20d mean"
