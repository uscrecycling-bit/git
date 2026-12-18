import pandas as pd
import pytest

from scripts.darkpool_metrics_chart import build_metrics


def test_metrics_use_twenty_observations_and_separate_data_cadence():
    weeks = pd.date_range("2025-01-06", periods=20, freq="W-MON")
    days = pd.bdate_range("2025-01-01", periods=20)
    ats = pd.DataFrame({"weekStartDate": weeks, "暗池股数": range(1, 21)})
    flow = pd.DataFrame({"日期": days, "场外占比": [0.2] * 19 + [0.4]})
    finra = pd.DataFrame({"date": days, "short": [20] * 19 + [40], "total": [100] * 20})

    out = build_metrics(ats, flow, finra)

    assert out["ats_volume"]["mean20"].iloc[-1] == 10.5
    assert out["off_exchange_ratio"]["mean20"].iloc[-1] == pytest.approx(0.21)
    assert out["short_ratio"]["mean20"].iloc[-1] == pytest.approx(0.21)


def test_missing_sources_are_omitted_without_fabricated_series():
    out = build_metrics(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    assert out == {}
