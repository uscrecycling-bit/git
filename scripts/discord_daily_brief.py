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


def turtle_text(ts: pd.DataFrame, names: list[str]) -> str:
    """海龟信号：重点股今天的变化 → 模拟持仓 → 快到突破价的 → 全市场新入场 / 离场。同一只两套系统都有时，突破价和止损相同就合并。"""
    ts = ts.assign(事件=ts["事件"].fillna(""))
    mine = ts[ts["代码"].isin(names)].sort_values("代码", key=lambda c: c.map({t: i for i, t in enumerate(names)}), kind="stable")
    n = lambda v: f"{v:.2f}" if pd.notna(v) else "—"  # noqa: E731
    act = {"入场": "🆕", "加仓": "➕", "离场": "🔴", "止损": "🔴"}
    L = [f"🐢 **海龟信号 · {ts['日期'].max()} 收盘**（重点股 {mine['代码'].nunique()} 只）"]
    ev = mine[mine["事件"].isin(act)]
    L += ["**今天的变化**"] + ([f"{act[r['事件']]} **{r['代码']}** {r['系统']} {r['事件']}　收盘 {n(r['收盘'])}　止损 {n(r['止损'])}" for _, r in ev.iterrows()] or ["没有"])
    hold = mine[(mine["持仓Unit"] > 0) & ~mine["事件"].isin(["离场", "止损"])]
    if len(hold):
        L.append("**模拟持仓**（不是你的账户）")
        for (t, u, avg, stop, nxt), g in hold.groupby(["代码", "持仓Unit", "均价", "止损", "突破价"], sort=False):
            r = g.iloc[0]
            L.append(f"• {t} {'+'.join(g['系统'])}　{u:g} 份　现价 {n(r['收盘'])}（{r['收盘'] / avg - 1:+.1%}）　止损 {n(stop)}　突破价 {n(nxt)}")
    near = mine[(mine["持仓Unit"] == 0) & (mine["事件"] == "") & mine["距突破"].between(-0.03, 0)]
    if len(near):
        L.append("**快到突破价**（3% 以内）：" + "；".join(f"{r['代码']} {r['系统']} {n(r['突破价'])}（差 {-r['距突破']:.1%}）" for _, r in near.iterrows()))
    rest = ts[~ts["代码"].isin(names)]
    for title, kinds in (("其他新入场", ["入场"]), ("其他离场 / 止损", ["离场", "止损"])):
        x = rest[rest["事件"].isin(kinds)].drop_duplicates("代码")
        if len(x):
            L.append(f"**{title}** {len(x)} 只：" + "、".join(x["代码"].head(12)) + (" …" if len(x) > 12 else ""))
    L.append("-# S1 = 20 日突破，S2 = 55 日突破；收盘确认，次日开盘执行。历史胜率多在 2–4 成，靠少数大涨。观察 0 票。")
    return "\n".join(L)


def footprint_text(frame: pd.DataFrame) -> str:
    if frame is None or frame.empty or "标签" not in frame:
        return ""
    day = str(frame["日期"].astype(str).max())
    today = frame.loc[frame["日期"].astype(str).eq(day)].copy()
    today["标签"] = today["标签"].fillna("")
    hits = today.loc[today["标签"].astype(str).str.len() > 0]
    lines = [f"📍 **关键价位 · {day}**（观察，0 票）"]
    if hits.empty:
        lines.append("今天没有吸收、承接或衰竭。")
    else:
        for row in hits.head(12).itertuples(index=False):
            lines.append(f"• {row.代码} {float(row.价位):g} {row.角色} {row.标签}")
    lines.append("-# 用现有涨跌法拆逐笔。没有回测，不构成投资建议。")
    return "\n".join(lines)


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
    msgs.append(turtle_text(ts, list(dict.fromkeys(wl + read_list("focus.txt")))))
    msgs[-1] += "\n-# 趋势 = 收盘相对 200 日线；EWT 为规则化波浪（观察）。不构成投资建议。"
    footprint = ROOT / "data" / "level_footprint.csv"
    if footprint.is_file():
        text = footprint_text(pd.read_csv(footprint))
        if text:
            msgs.append(text)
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
