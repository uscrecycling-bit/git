"""成交量监控测试，不需要联网。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from quant_lab import volume_monitor as vm  # noqa: E402


def series(last_vol, last_chg, n=30, base_vol=1_000_000):
    idx = pd.bdate_range("2024-01-01", periods=n)
    close = np.full(n, 100.0)
    close[-1] = 100 * (1 + last_chg)
    vol = np.full(n, float(base_vol))
    vol[::2] *= 1.1  # 加一点波动，让标准差不为 0
    vol[-1] = last_vol
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": vol}, index=idx)


def test_snapshot_and_flags():
    prices = {
        "UP": series(3_000_000, 0.04),
        "DOWN": series(2_500_000, -0.03),
        "FLAT": series(2_200_000, 0.0),
        "QUIET": series(300_000, 0.01),
        "NORMAL": series(1_050_000, 0.01),
        "SHORT": series(1_000_000, 0.0, n=10),  # 数据不够 20 天，跳过
    }
    t = vm.flag(vm.volume_snapshot(prices, lookback=20))
    sig = dict(zip(t["代码"], t["信号"]))
    assert sig == {"UP": "放量上涨", "DOWN": "放量下跌", "FLAT": "放量平盘", "QUIET": "缩量", "NORMAL": ""}
    assert t["代码"].iloc[0] == "UP"  # 按量比从高到低排
    up = t[t["代码"] == "UP"].iloc[0]
    assert abs(up["量比"] - 3_000_000 / 1_050_000) < 1e-9  # 均量不含当天


def test_report_and_message():
    t = vm.flag(vm.volume_snapshot({"UP": series(3_000_000, 0.04), "NORMAL": series(1_050_000, 0.0)}))
    md = vm.to_markdown(t)
    assert "异常（1 只）" in md and "**UP** 放量上涨" in md
    msg = vm.discord_message(t)
    assert "UP 放量上涨" in msg and "NORMAL" not in msg
    calm = vm.flag(vm.volume_snapshot({"NORMAL": series(1_050_000, 0.0)}))
    assert "没有异常" in vm.discord_message(calm)


def test_read_watchlist(tmp_path):
    from daily_volume import read_watchlist

    f = tmp_path / "w.txt"
    f.write_text("# 注释\nspy\n\nQQQ  # 行尾注释\nSPY\n", encoding="utf-8")
    assert read_watchlist(f) == ["SPY", "QQQ"]
    assert len(read_watchlist(ROOT / "watchlist.txt")) == 22
