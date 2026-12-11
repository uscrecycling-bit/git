import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("mfb", Path(__file__).resolve().parents[1] / "scripts/main_force_board.py")
mfb = importlib.util.module_from_spec(spec); spec.loader.exec_module(mfb)


def test_classify_buckets():
    base = {"大单5日占成交%": 1.0}
    assert mfb.classify({**base, "大单5日$M": 50, "5日涨跌%": -3}) == "🟢 吸筹"
    assert mfb.classify({**base, "大单5日$M": 50, "5日涨跌%": 2, "上50日": True}) == "✅ 拉升"
    assert mfb.classify({**base, "大单5日$M": 50, "5日涨跌%": 2, "上50日": False}) == "🟡 资金先行"
    assert mfb.classify({"大单5日占成交%": -1.0, "大单5日$M": -50, "5日涨跌%": 2}) == "🟠 派发"
    assert mfb.classify({"大单5日占成交%": -1.0, "大单5日$M": -50, "5日涨跌%": -2, "上50日": False}) == "🔴 出逃"
    assert mfb.classify({"大单5日占成交%": 0.1, "大单5日$M": 5, "5日涨跌%": -2}) == "➖ 中性"


def test_flow_stats_streak_and_share():
    n = 30
    f = pd.DataFrame({"日期": [f"d{i:02d}" for i in range(n)], "收盘": np.linspace(100, 110, n),
                      "成交额": [1e9] * n, "主动净流入": [0] * n,
                      "大单净买": [-1e6] * (n - 3) + [2e6, 3e6, 4e6], "拆单净买": [0] * n})
    s = mfb.flow_stats(f)
    assert s["连续"] == 3 and round(s["大单5日$M"]) == 7
    assert abs(s["大单5日占成交%"] - 100 * 7e6 / 5e9) < 1e-9


def test_technical_uptrend_stage():
    c = pd.Series(np.linspace(50, 150, 260))
    k = pd.DataFrame({"Close": c, "High": c + 1, "Low": c - 1})
    t = mfb.technical(k)
    assert t["阶段"] == "②上升" and t["上50日"] and t["上200日"]


def test_footprint_accumulation_on_up_volume():
    n = 120
    c = pd.Series(100 + np.cumsum(np.where(np.arange(n) % 2 == 0, 1.0, -0.8)))
    up = c.diff() > 0
    v = pd.Series(np.where(up, 3e6, 1e6))
    k = pd.DataFrame({"Close": c, "High": c + 0.2, "Low": c - 1.0, "Volume": v})
    f = mfb.footprint(k)
    assert f["量比UD"] > 1.2 and f["CMF"] > 0.05 and f["量价分"] >= 2 and f["量价"] == "🟢 量价吸筹"
