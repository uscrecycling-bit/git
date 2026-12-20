import numpy as np
import pandas as pd

from quant_lab import turtle as tt


def frame(close, spread=1.0):
    idx = pd.date_range("2024-01-01", periods=len(close), freq="B")
    c = pd.Series(close, idx, dtype=float)
    return pd.DataFrame({"Open": c, "High": c + spread, "Low": c - spread, "Close": c})


def test_breakout_enters_next_open_and_exits_on_channel():
    flat = [100.0] * 60
    up = list(np.linspace(102, 130, 20))
    down = list(np.linspace(129, 100, 15))
    d = frame(flat + up + down)
    r = tt.replay(d, "S2")
    tr = r["trades"]
    assert len(tr) == 1
    assert tr["signal"].iloc[0] == d.index[60]  # 第一根突破 55 日高的收盘
    assert tr["units"].iloc[0] == tt.MAX_UNITS  # 一路上涨，加满 4 个 Unit
    assert r["units"] == 0


def test_signal_on_last_day_reports_entry_without_future():
    d = frame([100.0] * 60 + [105.0])
    r = tt.replay(d, "S2")
    assert r["event"] == "入场" and r["units"] == 1
    assert np.isclose(r["stop"], 105.0 - 2 * r["N"])
    # 只截掉最后一天，前一天不应出现入场
    assert tt.replay(d.iloc[:-1], "S2")["event"] == ""


def test_s1_skip_after_winner():
    flat = [100.0] * 30
    win = list(np.linspace(102, 130, 15)) + list(np.linspace(129, 115, 10))
    base = [115.0] * 25
    again = [135.0]
    r = tt.replay(frame(flat + win + base + again), "S1")
    assert len(r["trades"]) == 1 and r["trades"]["ret"].iloc[0] > 0
    assert r["event"] == "跳过（上笔盈利）"


def test_n_atr_matches_wilder():
    d = frame([100.0] * 30, spread=2.0)
    assert np.isclose(tt.n_atr(d).iloc[-1], 4.0)
