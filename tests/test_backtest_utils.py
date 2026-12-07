import numpy as np
import pandas as pd

from quant_lab import backtest_utils as bu


def test_exit_prices_keeps_delisted():
    idx = pd.bdate_range("2024-01-01", periods=5)
    o = pd.DataFrame({"A": [10, 11, 12, 13, 14.0], "B": [10, 9, 8, np.nan, np.nan]}, index=idx)
    c = o.copy()
    px = bu.exit_prices(o, c, 0, 4, ["A", "B"])
    assert px["A"] == 14 and px["B"] == 8   # B 退市：用最后有效价，而不是被删掉


def test_split_cohorts_drops_straddlers():
    d = pd.DatetimeIndex(["2020-03-31", "2020-09-30", "2021-03-31"])
    disc, val = bu.split_cohorts(d, 6, pd.Timestamp("2021-01-01"))
    assert list(disc) == [True, False, False] and list(val) == [False, False, True]


def test_split_cohorts_uses_actual_session_exit_for_session_horizons():
    sessions = pd.bdate_range("2024-01-01", periods=15)
    signals = pd.DatetimeIndex([sessions[0], sessions[4], sessions[5], sessions[9]])
    discovery, validation = bu.split_cohorts(
        signals, None, sessions[10], sessions=sessions, holding_sessions=5
    )
    # First exits pre-split; second exits exactly on split; third straddles; last enters on split.
    assert list(discovery) == [True, False, False, False]
    assert list(validation) == [False, False, False, True]


def test_split_cohorts_requires_session_calendar_for_session_horizon():
    import pytest

    with pytest.raises(ValueError, match="sessions is required"):
        bu.split_cohorts(pd.DatetimeIndex(["2024-01-01"]), None,
                         pd.Timestamp("2024-02-01"), holding_sessions=5)


def test_newey_west_reduces_t_for_autocorrelated():
    rng = np.random.default_rng(0)
    e = rng.normal(0.01, 0.02, 400)
    x = pd.Series(np.convolve(e, np.ones(4) / 4, mode="valid"))  # 重叠造成的自相关
    naive = x.mean() / x.std() * np.sqrt(len(x))
    assert bu.newey_west_t(x, 3) < naive
