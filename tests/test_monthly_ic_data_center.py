import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("monthly_ic_data_center", Path("examples/monthly_ic_data_center.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_weight_update_never_sees_the_current_or_unsettled_labels():
    dates = pd.date_range("2014-01-31", periods=54, freq="ME")
    shape = np.arange(len(dates))
    history = pd.DataFrame({"candidate": .10 + .015 * np.sin(shape),
                            "wrong_sign": -.09 + .01 * np.cos(shape)}, index=dates)
    exits = pd.Series(dates + pd.Timedelta(days=15), index=dates)
    t = dates[-3]
    original = m.monthly_weights(history, exits, t)
    history.loc[exits.ge(t), :] = 50
    assert original == m.monthly_weights(history, exits, t) == {"candidate": 1.0}
    assert m.monthly_weights(history, exits, dates[16]) == {}


def test_month_schedule_does_not_settle_the_final_month_early():
    index = pd.bdate_range("2019-01-01", "2020-05-15")
    schedule = m.month_schedule(index)
    for s, a, b in schedule:
        assert index[a].month != s.month
        if b is not None:
            assert a < b and index[b].to_period("M") == s.to_period("M") + 2
    assert schedule[-1][2] is None


def test_membership_only_from_earlier_publication():
    published = pd.Series([{"A"}, {"B"}, {"C"}], index=pd.to_datetime(["2025-01-02", "2025-01-07", "2025-01-09"]))
    assert m.floor_months(published, pd.Timestamp("2025-01-07")) == {"A"}
    assert m.floor_months(published, pd.Timestamp("2025-01-08")) == {"B"}
    assert not m.floor_months(published, pd.Timestamp("2025-01-10"))


def test_aggregate_reweights_missing_but_keeps_unobserved_rows_empty():
    ranks = pd.DataFrame({"A": [1., 0., np.nan], "B": [0., np.nan, np.nan]})
    rated = m.aggregate(ranks, {"A": .6, "B": .4})
    assert np.allclose(rated.iloc[:2], [.6, 0.])
    assert pd.isna(rated.iloc[2])
