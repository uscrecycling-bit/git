"""纸面交易复盘：把扫描器发过的每个信号（data/scanner/*.csv）按同样规则自动跟踪到底，
统计真实胜率、平均 R、期望 → shared/信号复盘.md。复盘层：表现变差的形态降权或淘汰。不构成投资建议。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab import scanners as sc  # noqa: E402


def load_signals() -> pd.DataFrame:
    rows = []
    for f in sorted((ROOT / "data" / "scanner").glob("*.csv")):
        d = pd.read_csv(f)
        if d.empty:
            continue
        if "止损(当日低)" in d:
            d = d.rename(columns={"止损(当日低)": "止损"})
        rows.append(d[["日期", "代码", "形态", "收盘", "止损"]])
    if not rows:
        return pd.DataFrame(columns=["日期", "代码", "形态", "收盘", "止损"])
    s = pd.concat(rows, ignore_index=True)
    s["日期"] = pd.to_datetime(s["日期"])
    return s.drop_duplicates(["日期", "代码", "形态"]).sort_values("日期")


def main():
    S = load_signals()
    out = ["# 信号复盘（纸面交易）", "",
           "> 扫描器每个信号按回测同样的规则自动跟踪：次日开盘买、止损 = 信号里的止损价、Luk 形态跌破 9EMA 出场、VCP 跌破 21EMA 出场、最多 60 天。",
           "> 这是真实的样本外成绩，比回测更可信。不构成投资建议。", ""]
    if S.empty:
        out.append("还没有信号记录。")
    else:
        px = pm.download_prices(sorted(S["代码"].unique()), (S["日期"].min() - pd.Timedelta(days=60)).strftime("%Y-%m-%d"))
        res = []
        for _, r in S.iterrows():
            t = r["代码"]
            if t not in px["Close"]:
                continue
            o, l, c = px["Open"][t].dropna(), px["Low"][t].dropna(), px["Close"][t].dropna()
            trail = sc.ema(c, 21 if r["形态"] == "VCP突破" else 9)
            res.append({**r.to_dict(), **sc.trade_outcome(o, l, c, trail, r["日期"], float(r["止损"]))})
        R = pd.DataFrame(res)
        closed = R[R["状态"].isin(["止损", "跌破均线出场", "到期"])]
        out += ["## 汇总（已平仓）", "", "| 形态 | 笔数 | 胜率 | 平均赢R | 平均亏R | 期望R |", "|---|---:|---:|---:|---:|---:|"]
        for name, g in closed.groupby("形态"):
            w, ls = g[g["R"] > 0], g[g["R"] <= 0]
            out.append(f"| {name} | {len(g)} | {len(w) / len(g):.0%} | {w['R'].mean() if len(w) else 0:+.2f} | "
                       f"{ls['R'].mean() if len(ls) else 0:+.2f} | {g['R'].mean():+.2f} |")
        if closed.empty:
            out.append("| （还没有平仓的交易） | | | | | |")
        out += ["", "## 每笔明细（最新在上）", "", "| 信号日 | 代码 | 形态 | 状态 | 买入 | 止损 | 现价/卖出 | R | 天 |", "|---|---|---|---|---:|---:|---:|---:|---:|"]
        for _, r in R.sort_values("日期", ascending=False).head(60).iterrows():
            last = r.get("卖出") if pd.notna(r.get("卖出", np.nan)) else r.get("现价", np.nan)
            f = lambda x, p="{:.2f}": p.format(x) if pd.notna(x) else "—"  # noqa: E731
            out.append(f"| {r['日期']:%m-%d} | {r['代码']} | {r['形态']} | {r['状态']} | {f(r.get('买入'))} | {r['止损']:.2f} | "
                       f"{f(last)} | {f(r.get('R'), '{:+.2f}')} | {f(r.get('持有天'), '{:.0f}')} |")
    (ROOT / "shared" / "信号复盘.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
