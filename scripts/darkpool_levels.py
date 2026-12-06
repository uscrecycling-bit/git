"""暗池大单价位：用主力资金数据（data/flow，Alpaca 逐笔派生）里每天的场外大宗金额和大宗均价，
把近 60 个交易日按 1% 价格档累加，金额最多的 3 档就是“暗池大单价位”。
在现价下方 = 支撑，上方 = 阻力。观察用（0 票），没有回测。

输出：data/darkpool/levels.csv、shared/暗池价位.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAYS, BIN, TOP = 60, 0.01, 3


def levels(df: pd.DataFrame) -> list[tuple[float, float, float]]:
    """返回 [(价位, 金额, 占比)]，按金额从大到小。"""
    d = df.dropna(subset=["场外大宗", "大宗均价"]).tail(DAYS)
    d = d[(d["场外大宗"] > 0) & (d["大宗均价"] > 0)]
    if len(d) < 10:
        return []
    ref = float(d["收盘"].iloc[-1])
    step = ref * BIN
    b = np.round(d["大宗均价"] / step).astype(int)
    g = d.groupby(b)["场外大宗"].sum().sort_values(ascending=False)
    tot = g.sum()
    return [(float(k * step), float(v), float(v / tot)) for k, v in g.head(TOP).items()]


def main() -> int:
    rows = []
    for f in sorted((ROOT / "data" / "flow").glob("*.csv")):
        df = pd.read_csv(f)
        if not {"场外大宗", "大宗均价", "收盘"} <= set(df.columns):
            continue
        lv = levels(df)
        if not lv:
            continue
        close = float(df["收盘"].dropna().iloc[-1])
        for i, (p, amt, sh) in enumerate(lv, 1):
            rows.append({"日期": df["日期"].iloc[-1], "代码": f.stem, "收盘": round(close, 2), "名次": i,
                         "价位": round(p, 2), "金额": round(amt), "占比": round(sh, 3),
                         "位置": "现价附近" if abs(p / close - 1) < 0.006 else ("支撑" if p < close else "阻力"),
                         "距离%": round((p / close - 1) * 100, 1)})
    out = pd.DataFrame(rows)
    (ROOT / "data" / "darkpool").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "data" / "darkpool" / "levels.csv", index=False)
    md = ["# 暗池大单价位", "",
          f"近 {DAYS} 个交易日场外大宗成交按 1% 价格档累加，金额最多的 3 档。现价下方 = 支撑，上方 = 阻力。",
          "💭 观察用，未回测；数据来自主力资金（Alpaca 逐笔派生），覆盖随回补扩大。", ""]
    if len(out):
        day = out["日期"].max()
        md += [f"更新：{day}，{out['代码'].nunique()} 只", "", "| 代码 | 收盘 | 最近支撑（暗池） | 最近阻力（暗池） | 金额最大一档 |", "|---|---|---|---|---|"]
        for t, g in out.groupby("代码"):
            s = g[g["位置"] == "支撑"].sort_values("距离%", ascending=False).head(1)
            r = g[g["位置"] == "阻力"].sort_values("距离%").head(1)
            top = g.iloc[0]
            fmt = lambda x: f"{x['价位'].iloc[0]:g}（{x['距离%'].iloc[0]:+.1f}%）" if len(x) else "—"
            md.append(f"| {t} | {g['收盘'].iloc[0]:g} | {fmt(s)} | {fmt(r)} | {top['价位']:g}（占 {top['占比']:.0%}） |")
    md += ["", "不构成投资建议。", ""]
    (ROOT / "shared" / "暗池价位.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[暗池价位] {out['代码'].nunique() if len(out) else 0} 只")
    return 0


if __name__ == "__main__":
    sys.exit(main())
