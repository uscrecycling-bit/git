import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hot_lists as hl  # noqa: E402


def _frame(trend, n=120, seed=0):
    rng = np.random.default_rng(seed)
    c = pd.Series(100 * np.cumprod(1 + trend + rng.normal(0, 0.005, n)), index=pd.bdate_range("2026-06-01", periods=n))
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c * 1.005, "Volume": 1e6})


def test_hot_etfs_ranks_uptrend_first_and_flags_inverse():
    frames = {"XLK": _frame(0.004), "XLE": _frame(-0.003, seed=1), "SQQQ": _frame(0.002, seed=2)}
    x = hl.hot_etfs(frames, top=3)
    assert x.iloc[0]["代码"] == "XLK"
    md = hl.render(x, pd.DataFrame())
    assert "SQQQ ⚠️" in md and "十倍股" in md
