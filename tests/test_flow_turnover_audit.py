import pandas as pd
import pytest

from scripts.flow_turnover_audit import compare_turnover


def test_turnover_audit_uses_split_adjusted_bar_dollar_volume_and_preserves_gaps():
    idx = pd.to_datetime(["2026-01-02", "2026-01-05"])
    flow = pd.DataFrame({"成交额": [950.0, 800.0]}, index=idx)
    bars = pd.DataFrame({"Close": [10.0, 10.0], "Volume": [100.0, 100.0]}, index=idx)
    out = compare_turnover(flow, bars)
    assert out["ratio"].tolist() == pytest.approx([0.95, 0.8])
    assert out["official_turnover"].tolist() == [1000.0, 1000.0]


def test_turnover_audit_does_not_divide_by_zero():
    idx = pd.to_datetime(["2026-01-02"])
    out = compare_turnover(pd.DataFrame({"成交额": [2.0]}, index=idx),
                           pd.DataFrame({"Close": [0.0], "Volume": [100.0]}, index=idx))
    assert len(out) == 1 and pd.isna(out["ratio"].iloc[0])

