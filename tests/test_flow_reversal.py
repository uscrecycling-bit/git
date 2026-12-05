import importlib.util
from pathlib import Path

import pandas as pd


def module():
    path = Path(__file__).resolve().parents[1] / "examples/47_flow_reversal.py"
    spec = importlib.util.spec_from_file_location("flow_reversal", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_flow_classification_keeps_gaps_and_ignores_future():
    m = module()
    idx = pd.bdate_range("2026-05-01", periods=15)
    close = pd.Series([100 + x for x in range(15)], index=idx)
    flow = pd.Series(100., index=idx)
    turnover = pd.Series(1000., index=idx)
    flow.iloc[5] = None
    original = m.classify(close, flow, turnover)
    assert original.iloc[5:10].isna().all()
    assert original.iloc[10] == "up/in"
    flow.iloc[12:] *= -10
    pd.testing.assert_series_equal(original.iloc[:12], m.classify(close, flow, turnover).iloc[:12])


def test_cohorts_purge_labels_that_cross_split():
    m = module()
    d = pd.bdate_range("2026-05-01", periods=50)
    discovery, validation = m.cohorts(d, 5)
    assert all(d[d.get_loc(t) + 5] < m.SPLIT for t in discovery)
    assert all(d[d.get_loc(t) + 1] >= m.SPLIT for t in validation)
    assert len(discovery) + len(validation) < len(d) - 5
