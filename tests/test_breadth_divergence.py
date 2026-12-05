import pandas as pd

from quant_lab import breadth_divergence as bd


def test_high_compares_with_previous_high_and_does_not_use_future():
    idx = pd.bdate_range("2024-01-01", periods=68)
    spy = pd.Series(100.0, index=idx)
    spy.iloc[3], spy.iloc[64], spy.iloc[65] = 105, 106, 200
    breadth = pd.DataFrame({"above_200d": .9, "mcclellan": .15, "coverage": 1.}, index=idx)
    breadth.iloc[64, :2] = [.7, .3]
    original = bd.latest(spy, breadth, idx[64])
    assert original["condition"] == "63 日新高"
    assert original["reference_date"] == idx[3].date().isoformat()
    assert original["above_200d"]["finding"] == "背离"
    assert original["mcclellan"]["finding"] == "同步"
    breadth.iloc[65:] = -500
    assert bd.latest(spy, breadth, idx[64]) == original


def test_low_with_missing_participation_and_no_false_flat_breakout():
    idx = pd.bdate_range("2024-01-01", periods=70)
    spy = pd.Series(110.0, index=idx)
    breadth = pd.DataFrame({"above_200d": .75, "mcclellan": 0., "coverage": 1.}, index=idx)
    assert bd.latest(spy, breadth, idx[-1])["condition"] == "无新高新低"
    spy.iloc[-1] = 103
    breadth.iloc[-1, 0] = None
    result = bd.latest(spy, breadth, idx[-1])
    assert result["condition"] == "63 日新低"
    assert result["above_200d"]["finding"] == "缺数据"
    assert result["mcclellan"]["finding"] == "持平"
