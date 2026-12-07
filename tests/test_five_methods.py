import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import resonance_board as rb  # noqa: E402


def _df(close):
    idx = pd.bdate_range("2025-01-01", periods=len(close))
    c = pd.Series(close, index=idx, dtype=float)
    return pd.DataFrame({"Open": c, "High": c * 1.005, "Low": c * .995, "Close": c, "Volume": 1e6}, index=idx)


def test_dow_up_down():
    t = np.arange(200)
    up = 100 + .3 * t + 5 * np.sin(t / 6)
    assert rb.dow(_df(up)) == "上升"
    assert rb.dow(_df(up[::-1].copy())) == "下降"


def test_vcp_needs_uptrend():
    t = np.arange(260)
    down = 200 - .3 * t
    assert rb.vcp(_df(down)) == ""


def test_five_methods_count():
    x = pd.Series({"书本": "趋势模板、放量突破", "威科夫": "吸筹（区间下沿）", "道氏": "上升", "VCP": "", "阶段": "②上升", "RS评级": 90})
    s, n = rb.five_methods(x)
    assert n == 5 and "欧奈尔RS90 突破" in s and s.startswith("道氏上升")
