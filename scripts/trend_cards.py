"""趋势卡（仿幸运老师 Market Dashboard 卡片）：价格、涨跌、趋势、EWT 波浪标签、20/60/200DMA。

python scripts/trend_cards.py → data/trend_cards.csv、shared/趋势卡.md
趋势规则（我们的版本，口径公开；老师的精确定义未知）：
  Bullish Trend = 收盘 > 200DMA；Bearish Trend = 收盘 < 200DMA；不足 200 天看 60DMA 并标注。
  BullStack = 20 > 60 > 200；BearStack = 20 < 60 < 200。
EWT 标签来自 data/elliott_scan.csv（规则化波浪，💭 观察，回测无区分力）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KL = ROOT / "data" / "kline"
INDEX = ["SPY", "QQQ", "IWM", "DIA", "SMH"]


def read_list(name):
    p = ROOT / name
    if not p.exists():
        return []
    return [t.strip().upper() for line in p.read_text().splitlines() for t in line.split("#")[0].replace(",", " ").split() if t.strip()]


def card(t: str, ew: dict) -> dict | None:
    p = KL / f"{t}.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, index_col=0, parse_dates=True)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    c = d["Close"].dropna()
    if len(c) < 21:
        return None
    ma = {n: (c.rolling(n).mean().iloc[-1] if len(c) >= n else np.nan) for n in (20, 60, 200)}
    last, prev = c.iloc[-1], c.iloc[-2]
    if pd.notna(ma[200]):
        trend, basis = ("Bullish Trend" if last > ma[200] else "Bearish Trend"), "200DMA"
    elif pd.notna(ma[60]):
        trend, basis = ("Bullish Trend" if last > ma[60] else "Bearish Trend"), "60DMA（不足 200 天）"
    else:
        trend, basis = "", "历史不足"
    stack = ""
    if all(pd.notna(ma[n]) for n in (20, 60, 200)):
        stack = "BullStack" if ma[20] > ma[60] > ma[200] else ("BearStack" if ma[20] < ma[60] < ma[200] else "")
    hi = d["High"].tail(252).max()
    e = ew.get(t, {})
    return {"代码": t, "日期": c.index[-1].date().isoformat(), "收盘": round(last, 2), "涨跌%": round((last / prev - 1) * 100, 2),
            "趋势": trend, "趋势依据": basis, "排列": stack,
            "EWT": e.get("标签", ""), "EWT状态": e.get("状态", ""),
            "DMA20": round(ma[20], 2), "DMA60": round(ma[60], 2) if pd.notna(ma[60]) else np.nan,
            "DMA200": round(ma[200], 2) if pd.notna(ma[200]) else np.nan,
            "距52周高%": round((last / hi - 1) * 100, 1)}


def main() -> int:
    ew = {}
    p = ROOT / "data" / "elliott_scan.csv"
    if p.exists():
        ew = pd.read_csv(p).set_index("代码")[["标签", "状态"]].to_dict("index")
    seen, rows = set(), []
    for t in INDEX + read_list("turtle_watchlist.txt") + read_list("focus.txt"):
        if t in seen:
            continue
        seen.add(t)
        r = card(t, ew)
        if r:
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "data" / "trend_cards.csv", index=False)

    def ma_txt(r, n):
        v = r[f"DMA{n}"]
        if pd.isna(v):
            return f"{n}DMA —"
        return f"{n}DMA {v:g}{'🟢' if r['收盘'] > v else '🔴'}"

    md = [f"# 趋势卡（{df['日期'].max()} 收盘）", "",
          "趋势 = 收盘相对 200 日线（不足 200 天用 60 日线）；🟢 价格在该均线之上、🔴 在之下；EWT 为规则化波浪标签（💭 观察）。", ""]
    for _, r in df.iterrows():
        arrow = "▲" if r["涨跌%"] >= 0 else "▼"
        md += [f"**{r['代码']}**　{r['收盘']:g} {arrow} {r['涨跌%']:+.2f}%　**{r['趋势']}** {r['排列']}",
               f"EWT: {r['EWT']}（{r['EWT状态']}）　{ma_txt(r, 20)} · {ma_txt(r, 60)} · {ma_txt(r, 200)}　距 52 周高 {r['距52周高%']:+.1f}%", ""]
    md += ["不构成投资建议。", ""]
    (ROOT / "shared" / "趋势卡.md").write_text("\n".join(md), encoding="utf-8")
    print(f"趋势卡：{len(df)} 只")
    return 0


if __name__ == "__main__":
    sys.exit(main())
