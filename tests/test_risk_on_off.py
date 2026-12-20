import numpy as np
import pandas as pd

import scripts.risk_on_off as ro


def test_sign_three_way():
    idx = pd.RangeIndex(3)
    s = ro.sign(pd.Series([True, False, False], idx), pd.Series([False, False, True], idx))
    assert list(s) == [1, 0, -1]
    s2 = ro.sign(pd.Series([True, False], pd.RangeIndex(2)))
    assert list(s2) == [1, -1]


def test_ratio_item_uses_only_past():
    idx = pd.date_range("2020-01-01", periods=60, freq="B")
    a = pd.Series(np.r_[np.ones(55), np.full(5, 2.0)], idx)
    b = pd.Series(1.0, idx)
    r = ro.ratio_item(a, b)
    assert r.iloc[:49].isna().all()
    assert r.iloc[-1] == 1
    # 改动最后一天不影响前一天的值（无未来数据）
    a2 = a.copy()
    a2.iloc[-1] = 0.1
    assert ro.ratio_item(a2, b).iloc[-2] == r.iloc[-2]


def test_evaluate_table_shape():
    idx = pd.date_range("2020-01-01", periods=400, freq="B")
    rng = np.random.default_rng(0)
    f = pd.DataFrame({"score": rng.integers(-9, 10, 400).astype(float),
                      "fwd20": rng.normal(0.01, 0.03, 400), "fwd60": rng.normal(0.02, 0.05, 400)}, idx)
    lines = ro.evaluate(f)
    assert len(lines) == 5 and lines[2].startswith("| Risk On")
