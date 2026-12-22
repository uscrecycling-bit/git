import pandas as pd

from quant_lab import alpaca_data as ad


def test_classify_handles_duplicate_timestamps():
    ts = pd.Timestamp("2026-12-21 10:00:00", tz=ad.NY)
    idx = pd.DatetimeIndex([ts, ts, ts + pd.Timedelta(seconds=1), ts + pd.Timedelta(seconds=1)])
    tr = pd.DataFrame({"price": [100.0, 100.1, 100.1, 99.9], "size": [100] * 4,
                       "exchange": ["Q", "D", "Q", "D"], "conditions": [[], [], [], []]}, index=idx)
    out = ad.classify(tr)
    assert out["side"].tolist() == [0, 1, 1, -1]
