import numpy as np
import pandas as pd

from scripts.compare_sec_pit_value import _asof_by_ticker, _prepare_events


def test_new_value_factor_input_waits_until_next_alpaca_session():
    sessions = pd.DatetimeIndex(["2024-02-16", "2024-02-20", "2024-02-21"])
    events = pd.DataFrame({"ticker": ["A", "A"], "field": ["净利润", "净利润"],
                           "filed": pd.to_datetime(["2024-02-16", "2024-02-16"]),
                           "value": [10., 12.],
                           "usable_from_session": pd.to_datetime(["2024-02-20", "2024-02-20"])})
    prepared = _prepare_events(events, sessions)
    assert _asof_by_ticker(prepared, "净利润", "A", pd.Timestamp("2024-02-16"), "legacy") == 12.
    assert np.isnan(_asof_by_ticker(prepared, "净利润", "A", pd.Timestamp("2024-02-16"), "new"))
    assert _asof_by_ticker(prepared, "净利润", "A", pd.Timestamp("2024-02-20"), "new") == 12.

