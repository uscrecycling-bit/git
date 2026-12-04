import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def _m():
    spec = importlib.util.spec_from_file_location("e43", Path(__file__).resolve().parents[1] / "examples" / "43_breadth_market.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_thrust_and_breadth():
    m = _m()
    e = pd.Series([0.5, 0.38, 0.45, 0.55, 0.62, 0.63] + [0.6] * 20)
    t = m.thrust(e)
    assert bool(t.iloc[4]) and not bool(t.iloc[3])
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(0)
    c = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (300, 10)), axis=0)), index=idx, columns=list("ABCDEFGHIJ"))
    mask = pd.DataFrame(True, index=idx, columns=c.columns)
    mask.loc[:, "J"] = False
    b = m.breadth_series(c, mask)
    assert b["上涨占比"].dropna().between(0, 1).all()
    c2 = c.copy(); c2.iloc[200:] *= 2
    b2 = m.breadth_series(c2, mask)
    pd.testing.assert_frame_equal(b.iloc[:200], b2.iloc[:200])  # 不看未来


def test_member_mask_uses_past_list():
    m = _m()
    members = pd.DataFrame({"set": [{"A"}, {"A", "B"}]}, index=pd.to_datetime(["2020-01-01", "2020-01-10"]))
    idx = pd.bdate_range("2020-01-06", periods=6)
    mk = m.member_mask(members, idx, ["A", "B"])
    assert not mk.loc["2020-01-09", "B"] and mk.loc["2020-01-10", "B"]
