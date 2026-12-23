import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import discord_daily_brief as b  # noqa: E402


def row(t, s="S1", ev=None, u=0, avg=None, stop=None, close=100.0, brk=120.0, gap=-0.17):
    return {"代码": t, "系统": s, "日期": "2026-12-22", "收盘": close, "事件": ev, "持仓Unit": u, "均价": avg, "止损": stop, "突破价": brk, "距突破": gap}


def test_sections_and_merging():
    ts = pd.DataFrame([row("META", ev="加仓", u=2, avg=95, stop=90), row("AVGO", "S1", u=2, avg=98, stop=88), row("AVGO", "S2", u=2, avg=98, stop=88),
                       row("SNPS", ev="止损", u=1, avg=110, stop=101), row("SPY", brk=101.4, gap=-0.0138), row("NVDA"), row("HCA", ev="入场", u=1, avg=100, stop=95),
                       row("TSLA", ev="离场", u=1, avg=90, stop=85)])
    s = b.turtle_text(ts, ["TSLA", "META", "AVGO", "SPY", "NVDA"])
    assert "➕ **META** S1 加仓" in s and "🔴 **TSLA** S1 离场" in s
    assert s.count("• AVGO") == 1 and "AVGO S1+S2　2 份　现价 100.00（+2.0%）　止损 88.00" in s
    assert "• TSLA" not in s                                  # 已离场的不再列为持仓
    assert "SPY S1 101.40（差 1.4%）" in s and "NVDA" not in s
    assert "其他新入场** 1 只：HCA" in s and "其他离场 / 止损** 1 只：SNPS" in s


def test_quiet_day_and_length_limit():
    assert "没有" in b.turtle_text(pd.DataFrame([row("NVDA")]), ["NVDA"])
    names = [f"AB{i}" for i in range(20)]
    s = b.turtle_text(pd.DataFrame([row(t, ev="加仓", u=4, avg=1234.5, stop=1111.1, close=1300.0, brk=1400.0) for t in names[:16]]), names)
    assert len(s) < 1990
