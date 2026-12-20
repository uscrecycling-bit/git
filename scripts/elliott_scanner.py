"""波浪（Elliott Wave）Scanner：每天收盘后给指数、海龟 Watchlist、重点股和流动性前 500 只打波浪标签。

输出：shared/波浪信号.md、data/elliott_scan.csv；“新上升浪 UW1 开始”写入 data/signals/波浪.csv（观察 0 票）。
规则见 quant_lab/elliott.py。只用最近 600 根日 K（计数回看 250 天），每只只算最后两天。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import elliott as ew  # noqa: E402

KL = ROOT / "data" / "kline"
OUT_MD = ROOT / "shared" / "波浪信号.md"
OUT_CSV = ROOT / "data" / "elliott_scan.csv"
SIG = ROOT / "data" / "signals" / "波浪.csv"
INDEX = ["SPY", "QQQ", "IWM", "DIA", "SMH", "SOXX"]
ARROW = {("U", "1"): "↑", ("U", "2"): "↓", ("U", "3"): "↑", ("U", "4"): "↓", ("U", "5"): "↑", ("U", "A"): "↓", ("U", "B"): "↑", ("U", "C"): "↓",
         ("D", "1"): "↓", ("D", "2"): "↑", ("D", "3"): "↓", ("D", "4"): "↑", ("D", "5"): "↓", ("D", "A"): "↑", ("D", "B"): "↓", ("D", "C"): "↑"}


def read_list(name):
    p = ROOT / name
    if not p.exists():
        return []
    return [t.strip().upper() for line in p.read_text().splitlines() for t in line.split("#")[0].replace(",", " ").split() if t.strip()]


def label_last(t: str, bars: int = 600) -> dict | None:
    p = KL / f"{t}.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, index_col=0, parse_dates=True)
    d = d[~d.index.duplicated(keep="last")].sort_index()[["Open", "High", "Low", "Close"]].dropna().iloc[-bars:]
    if len(d) < 120:
        return None
    piv = ew.zigzag(d, 3.0)
    h, l, c = d["High"].to_numpy(), d["Low"].to_numpy(), d["Close"].to_numpy()
    a = ew.atr(d).to_numpy()
    now = ew.count_at(piv, len(d) - 1, h, l, c=c, a=a)
    prev = ew.count_at(piv, len(d) - 2, h, l, c=c, a=a)
    if not now["label"]:
        return None
    status = "weak" if now["weak"] else ("provisional" if now.get("early") or now["provisional"] else "confirmed")
    return {"代码": t, "日期": d.index[-1].date().isoformat(), "收盘": round(c[-1], 2), "标签": now["label"],
            "计数": now["dir"], "浪": now["wave"], "方向": ARROW.get((now["dir"], now["wave"]), ""),
            "状态": status, "昨日标签": prev["label"],
            "新上升浪": now["dir"] == "U" and now["wave"] == "1" and not (prev["dir"] == "U" and prev["wave"] == "1")}


def main() -> int:
    wl, focus = read_list("turtle_watchlist.txt"), read_list("focus.txt")
    liq = pd.read_csv(ROOT / "data" / "universe_liquid.csv")["代码"].head(500).tolist()
    seen, rows = set(), []
    for t in INDEX + wl + focus + liq:
        if t in seen:
            continue
        seen.add(t)
        r = label_last(t)
        if r:
            r["分组"] = "指数" if t in INDEX else ("Watchlist" if t in wl else ("重点股" if t in focus else ""))
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    day = df["日期"].max()

    def table(x):
        out = ["| 代码 | 收盘 | 波浪标签 | 当前方向 | 状态 | 昨日 |", "|---|---|---|---|---|---|"]
        for _, r in x.iterrows():
            out.append(f"| {r['代码']} | {r['收盘']} | {r['标签']} | {r['方向']} | {r['状态']} | {r['昨日标签']} |")
        return out

    new = df[df["新上升浪"]]
    md = [f"# 波浪信号（{day} 收盘）", "",
          "规则化艾略特波浪：ATR ZigZag（3×ATR20）确认拐点 → 从近 250 天最高 / 最低点起数 1-2-3-4-5-A-B-C；"
          "U = 上升计数、D = 下降计数，W3 = 第 3 浪，D5 = 这一浪第 5 个交易日；provisional = 这一浪未被反向拐点确认，weak = 违反铁律。💭 观察 0 票。", "",
          "## 📈 指数", ""] + table(df[df["分组"] == "指数"])
    md += ["", "## 🐢 我的 Watchlist", ""] + table(df[df["分组"] == "Watchlist"])
    md += ["", "## ⭐ 重点股", ""] + table(df[df["分组"] == "重点股"])
    md += ["", f"## 🆕 今天开始新上升浪（UW1，{len(new)} 只）", ""] + (table(new) if len(new) else ["（无）"])
    md += ["", "## 📐 历史检验（流动性前 500 只，2017–2026，信号日收盘 → 次日开盘入场，单边 0.10%，相对等权池超额，NW t）", "",
           "| 信号 | 发现期 60 日超额 | 验证期 60 日超额 | 结论 |", "|---|---|---|---|",
           "| UW1 开始（新上升浪） | +1.06%（t 3.39） | +1.26%（t 2.19） | 验证期未达 p<0.01 |",
           "| UW3 确认（经典第 3 浪入场） | +1.35%（t 3.02） | +2.05%（t 1.22） | 验证期不显著 |",
           "| UW5 开始 | +0.71%（t 2.25） | +1.77%（t 2.79） | 发现期不显著 |",
           "| DWC 开始（下降计数的 C 浪反弹） | +0.69%（t 0.59） | +0.93%（t 0.55） | 无效 |",
           "| DW3 开始（下降第 3 浪，理论上看空） | +2.01%（t 2.69） | +1.86%（t 2.38） | 看空的浪之后反而和看多的浪一样涨 |",
           "", "**结论：** 各种浪之后 60 日超额都在 +1% 到 +2%，看多浪和看空浪没有区别，说明这套规则化的浪型**分不出好坏**，"
           "超额主要来自股票池本身（当前名单，有幸存者偏差）。波浪标签目前只作描述语言和与老师 Dashboard 对照，不作买卖信号。",
           "", "波浪计数有多种合理数法，本模型只是其中一种固定规则；和人工数浪可能不同。", "", "不构成投资建议。", ""]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    if len(new):
        sig = pd.DataFrame({"日期": new["日期"], "代码": new["代码"], "方向": "多", "强度": 50, "止损": np.nan, "模型": "波浪", "状态": "观察"})
        if SIG.exists() and SIG.stat().st_size:
            sig = pd.concat([pd.read_csv(SIG, dtype={"日期": str}), sig], ignore_index=True).drop_duplicates(["日期", "代码"], keep="last")
        sig.to_csv(SIG, index=False)
    print(f"波浪：{len(df)} 只，新上升浪 {len(new)} 只")
    return 0


if __name__ == "__main__":
    sys.exit(main())
