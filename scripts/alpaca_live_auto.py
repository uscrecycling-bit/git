"""Alpaca 盘中监控自动版：程序自己按时点取数、出图、发 Discord，不经过 Claude，不消耗 Claude 用量（用户 2026-12-23 要求节省用量）。

python scripts/alpaca_live_auto.py --until 12:30 [--continued]   # 等到各时点发报告
python scripts/alpaca_live_auto.py --now                         # 马上发一份（测试）

公开日志只写时点和“已发送 / 失败”，不写行情。--continued = 上一班已把之前的时点发完。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import alpaca_live_monitor as am  # noqa: E402

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_monitor as lm  # noqa: E402
from quant_lab import sip_sessions as ss  # noqa: E402

LAG = pd.Timedelta(seconds=90)  # 时点过后稍等：成交记录到齐，option-sides.yml 也把录到的报价传好


def todo(now: pd.Timestamp, until: str) -> list[pd.Timestamp]:
    slots = [now.normalize() + pd.Timedelta(f"{s}:00") for s in lm.SLOTS]
    return [t for t in slots if now < t + LAG and t <= now.normalize() + pd.Timedelta(f"{until}:00")]


def missed(now: pd.Timestamp, continued: bool) -> bool:
    """前面有时点没人发过：第一份改成开盘至今，宁可重复也不漏。"""
    return not continued and now >= now.normalize() + pd.Timedelta(f"{lm.SLOTS[0]}:00") + LAG


def report(manual: bool) -> str:
    """失败重试一次；仍失败也发一句到 Discord，不静默。"""
    got: dict = {}
    for last in (False, True):
        try:
            raw = lm.collect(pd.Timestamp.now(tz=ad.NY), am.names(), manual)
            got = lm.render(raw)
            if raw["status"] == "ok":
                am.attach(raw, got)
            break
        except Exception as exc:
            if last:
                got = {"push": True, "text": f"Alpaca 盘中监控这次没跑成：{ss.fetch_error(exc)}"}
            else:
                time.sleep(60)
    return am.share(got) if got["push"] else "没有新内容，不发"


def bad(state: str) -> bool:
    return state.startswith(("失败", "没有设置"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default="16:30")
    ap.add_argument("--continued", action="store_true")
    ap.add_argument("--now", action="store_true")
    a = ap.parse_args()
    if a.now:
        state = report(True)
        print(state)
        return int(bad(state))
    now = pd.Timestamp.now(tz=ad.NY)
    day = str(now.date())
    if not ss.session_schedule(day, day):
        print("非交易日")
        return 0
    slots, late, ok = todo(now, a.until), missed(now, a.continued), True
    if not slots:
        print("这一班没有要发的时点")
        return 0
    for t in slots:
        time.sleep(max(0.0, (t + LAG - pd.Timestamp.now(tz=ad.NY)).total_seconds()))
        state = report(late)
        late, ok = False, not bad(state)
        print(f"{t:%H:%M} {state}", flush=True)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"done={str(ok).lower()}\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
