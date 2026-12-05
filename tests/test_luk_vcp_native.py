import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def module():
    path = Path(__file__).resolve().parents[1] / "examples/45_luk_vcp_native.py"
    spec = importlib.util.spec_from_file_location("luk_vcp_native", path)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    return study


def test_entry_day_low_only_updates_stop_after_the_close():
    study = module()
    o = np.array([100., 101., 100., 110.])
    l = np.array([99., 99., 96., 109.])
    c = np.array([100., 100., 97., 111.])
    trail = np.zeros(4)
    when, result = study.simulate(o, l, c, trail, 0, 5.)
    assert when == 2
    assert result < -.4
    assert study.simulate(o, np.array([99., 95., 96., 109.]), c, trail, 0, 5.)[0] == 1


def test_market_gate_does_not_use_later_breadth_or_panic_recovery():
    study = module()
    idx = pd.bdate_range("2022-01-01", periods=50)
    spy = pd.Series(10, index=idx)
    breadth = pd.Series([.36] * 34 + [.55] * 16, index=idx)
    ratio = pd.Series([1.2] * 34 + [.8] * 16, index=idx)
    states = study.environments(spy, breadth, ratio)
    assert not states["C_panic_recovery"].iloc[:34].any()
    assert not states["D_breadth_recovery"].iloc[:34].any()
    assert states["C_panic_recovery"].iloc[34] and states["D_breadth_recovery"].iloc[34]
