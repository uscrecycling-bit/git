"""每日收盘简报推到 Discord（DISCORD_WEBHOOK_URL）：Risk On/Off + 趋势卡 + 海龟新信号。只发文字，不打印网址。

数据：data/risk_on_off.csv、data/trend_cards.csv、data/turtle_scan.csv、turtle_watchlist.txt（全部是我们自己算的派生结果）。
用法：python scripts/discord_daily_brief.py [--dry-run]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read_list(name):
    p = ROOT / name
    if not p.exists():
        return []
    return [t.strip().upper() for line in p.read_text().splitlines() for t in line.split("#")[0].replace(",", " ").split() if t.strip()]


def build() -> list[str]:
    msgs = []
    ro = pd.read_csv(ROOT / "data" / "risk_on_off.csv").dropna(subset=["score"])
    last = ro.iloc[-1]
    prev = ro["score"].iloc[-6] if len(ro) > 5 else float("nan")
    icon = {"Risk On": "🟢", "Risk Off": "🔴"}.get(last["state"], "🟡")
    head = [f"📊 **SQRC 收盘简报 · {last['date']}**",
            f"{icon} 大盘 **{last['state']}**　总分 {last['score']:+.0f}/9（5 日前 {prev:+.0f}）"]
    tc = pd.read_csv(ROOT / "data" / "trend_cards.csv")
    wl = read_list("turtle_watchlist.txt")
    order = ["SPY", "QQQ", "IWM"] + [t for t in wl if t not in ("SPY", "QQQ", "IWM")]
    tc = tc.set_index("代码")
    lines = []
    for t in order:
        if t not in tc.index:
            continue
        r = tc.loc[t]
        dot = lambda n: ("🟢" if r["收盘"] > r[f"DMA{n}"] else "🔴") if pd.notna(r[f"DMA{n}"]) else "—"
        trend = "Bull" if str(r["趋势"]).startswith("Bull") else ("Bear" if str(r["趋势"]).startswith("Bear") else "—")
        stack = f" {r['排列']}" if isinstance(r["排列"], str) and r["排列"] else ""
        lines.append(f"{t:<5}{r['收盘']:>9.2f} {r['涨跌%']:+6.2f}%  {trend}{stack:<10} 20{dot(20)}60{dot(60)}200{dot(200)}  {r['EWT'] if isinstance(r['EWT'], str) else ''}")
    msgs.append("\n".join(head + ["```", "代码      收盘    涨跌   趋势        均线(价在上🟢)  EWT", *lines, "```"]))
    ts = pd.read_csv(ROOT / "data" / "turtle_scan.csv")
    new = ts[ts["事件"] == "入场"]
    wl_ev = ts[ts["代码"].isin(wl) & ts["事件"].notna() & (ts["事件"] != "")]
    t_lines = []
    if len(wl_ev):
        t_lines.append("Watchlist：" + "；".join(f"{r['代码']} {r['系统']} {r['事件']}" + (f"（止损 {r['止损']:g}）" if pd.notna(r["止损"]) else "") for _, r in wl_ev.iterrows()))
    if len(new):
        top = new.drop_duplicates("代码").head(12)["代码"].tolist()
        t_lines.append(f"今日新入场 {new['代码'].nunique()} 只：{', '.join(top)}{' …' if new['代码'].nunique() > 12 else ''}")
    msgs.append("🐢 **海龟信号**（Trend Following · 观察 0 票）\n" + ("\n".join(t_lines) if t_lines else "今日无新信号"))
    msgs[-1] += "\n-# 趋势 = 收盘相对 200 日线；EWT 为规则化波浪（观察）。不构成投资建议。"
    return msgs


def main() -> int:
    msgs = build()
    if "--dry-run" in sys.argv:
        print("\n\n".join(msgs))
        return 0
    url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if not url:
        print("没有 DISCORD_WEBHOOK_URL，跳过推送")
        return 0
    import requests
    for m in msgs:
        r = requests.post(url, json={"content": m[:1990], "allowed_mentions": {"parse": []}}, timeout=20)
        if r.status_code >= 300:
            print(f"推送失败 HTTP {r.status_code}")
            return 1
    print(f"收盘简报已推送 {len(msgs)} 条")
    return 0


if __name__ == "__main__":
    sys.exit(main())
