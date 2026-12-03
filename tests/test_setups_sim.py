import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("s24", Path(__file__).resolve().parents[1] / "examples" / "24_setups.py")
s24 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s24)


def test_simulate_stop_and_ema_exit():
    idx = pd.bdate_range("2024-01-01", periods=6)
    f = lambda v: pd.DataFrame({"A": v}, index=idx)  # noqa: E731
    o = f([10, 10.5, 11, 12, 12, 11])
    h = f([10.5, 11, 12, 12.5, 12.2, 11.2])
    l = f([9.5, 10.2, 10.8, 11.8, 11.0, 10.5])
    c = f([10.2, 10.8, 11.8, 12.2, 11.1, 10.8])
    e9 = f([10, 10.3, 10.6, 11.0, 11.5, 11.4])   # 第 4 天收盘 11.1 < 11.5 → 次日开盘 11 卖
    sig = f([False, True, False, False, False, False])
    tr = s24.simulate(o, h, l, c, e9, sig)
    r = tr.iloc[0]
    assert r["买入"] == 11 and r["止损"] == 10.2 and r["卖出"] == 11
    assert abs(r["R"] - (11 - 11 - 0.001 * 22) / 0.8) < 1e-9

    l2 = l.copy(); l2.iloc[3, 0] = 10.0             # 第 3 天盘中破止损 10.2
    tr2 = s24.simulate(o, h, l2, c, e9, sig)
    assert tr2.iloc[0]["卖出"] == 10.2 and tr2.iloc[0]["R"] < -1
