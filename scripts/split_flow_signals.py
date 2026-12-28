"""拆单监控（用户 2026-12-06：“主力资金有些分开买入，也要注意”）。

问题：主力资金常把大单拆成很多小单（算法单、冰山单），我们的“大单”（单笔 ≥20 万美元）抓不到。
两层办法，都读 data/flow/<代码>.csv（GitHub 主力资金工作流逐笔算出的每日汇总）：
1. 历史可算（一年）：中小单净买 = 主动净流入 − 大单净买。
   - 拆单吸筹：近 5 天里中小单净买为正 ≥4 天，5 日合计 ≥ 5 日成交额 2%，5 日涨跌在 ±3% 内（价格没动），
     且同期大单净买不到中小单的一半——“大单看不出来，但一直有人在一点点买”。
   - 拆单派发：反过来。
2. 2026-12-06 起新增逐笔指标（旧日期为空）：拆单净买（同一分钟同样股数 ≥5 笔的成交，按方向加总）、中单净买（5 万–20 万）。
输出：shared/拆单监控.md、data/signals/拆单吸筹.csv（观察，0 票）。💭 未回测，不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FLOW = ROOT / "data" / "flow"


def signals(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_index()
    x = pd.DataFrame(index=d.index)
    small = d["主动净流入"] - d["大单净买"]
    x["中小单净买"] = small
    x["5日中小单"] = small.rolling(5).sum()
    x["5日大单"] = d["大单净买"].rolling(5).sum()
    x["5日成交额"] = d["成交额"].rolling(5).sum()
    x["5日涨跌"] = d["收盘"].pct_change(5)
    pos, neg = (small > 0).rolling(5).sum(), (small < 0).rolling(5).sum()
    flat = x["5日涨跌"].abs() <= 0.03
    strong = x["5日中小单"].abs() >= 0.02 * x["5日成交额"]
    x["拆单吸筹"] = (pos >= 4) & flat & strong & (x["5日中小单"] > 0) & (x["5日大单"] < 0.5 * x["5日中小单"])
    x["拆单派发"] = (neg >= 4) & flat & strong & (x["5日中小单"] < 0) & (x["5日大单"] > 0.5 * x["5日中小单"])
    for c in ("拆单净买", "中单净买"):
        x[c] = d[c] if c in d else np.nan
    x["5日拆单净买"] = x["拆单净买"].rolling(5, min_periods=1).sum()
    from quant_lab.opex_calendar import rolling_flow_dual
    dual = rolling_flow_dual(d, windows=(1, 5, 20, 60))
    if not dual.empty:
        for col in dual.columns:
            if col != "日期":
                x[col] = dual[col].reindex(x.index)
    return x


def main() -> int:
    focus = ROOT / "focus.txt"
    fl = [s.split("#")[0].strip().upper() for s in focus.read_text(encoding="utf-8").splitlines() if s.split("#")[0].strip()] if focus.is_file() else []
    rows, hits = [], []
    for f in sorted(FLOW.glob("*.csv")):
        try:
            d = pd.read_csv(f, index_col=0, parse_dates=True)
        except Exception:  # noqa: BLE001
            continue
        if len(d) < 10 or not {"主动净流入", "大单净买", "成交额", "收盘"}.issubset(d.columns):
            continue
        x = signals(d)
        last = x.iloc[-1]
        r = {"代码": f.stem, "日期": x.index[-1], "5日中小单$M": last["5日中小单"] / 1e6, "5日大单$M": last["5日大单"] / 1e6,
             "5日涨跌": last["5日涨跌"], "5日拆单$M": last["5日拆单净买"] / 1e6 if pd.notna(last["5日拆单净买"]) else np.nan,
             "信号": "拆单吸筹" if last["拆单吸筹"] else "拆单派发" if last["拆单派发"] else ""}
        rows.append(r)
        if r["信号"]:
            hits.append({"日期": f"{r['日期']:%Y-%m-%d}", "代码": r["代码"], "方向": "多" if r["信号"] == "拆单吸筹" else "空",
                         "强度": round(abs(r["5日中小单$M"])), "止损": "", "模型": "拆单监控", "状态": "观察"})
    t = pd.DataFrame(rows)
    if t.empty:
        print("拆单监控：没有数据")
        return 0
    fmt = lambda v, f: "—" if pd.isna(v) else f.format(v)  # noqa: E731

    def table(df):
        L = ["| 股票 | 日期 | 5 日中小单净买 | 5 日大单净买 | 5 日涨跌 | 5 日拆单净买 | 信号 |", "|---|---|---:|---:|---:|---:|---|"]
        for _, r in df.iterrows():
            L.append(f"| {r['代码']} | {r['日期']:%m-%d} | {fmt(r['5日中小单$M'], '{:+,.0f}M')} | {fmt(r['5日大单$M'], '{:+,.0f}M')} | "
                     f"{fmt(r['5日涨跌'], '{:+.1%}')} | {fmt(r['5日拆单$M'], '{:+,.1f}M')} | {r['信号'] or '—'} |")
        return L

    L = ["# 拆单监控（主力分开买入 / 卖出）", "",
         f"更新：{t['日期'].max():%Y-%m-%d}，覆盖主力资金库 {len(t)} 只（Alpaca 逐笔，GitHub 每天计算）。💭 观察，未回测，不构成投资建议。", "",
         "**拆单吸筹** = 近 5 天至少 4 天中小单（单笔 <20 万美元）净买入、5 日合计 ≥ 成交额 2%、股价 5 日涨跌在 ±3% 内、大单却没怎么买——有人在悄悄分批买。"
         "**拆单派发**反过来。“5 日拆单净买”= 同一分钟同样股数 ≥5 笔的算法单（2026-12-06 起才有）。", "",
         "## 关注股", ""]
    L += table(t[t["代码"].isin(fl)].set_index("代码").reindex(fl).dropna(subset=["日期"]).reset_index())
    for name in ("拆单吸筹", "拆单派发"):
        s = t[t["信号"] == name].sort_values("5日中小单$M", ascending=(name == "拆单派发"))
        L += ["", f"## 今天出现「{name}」（{len(s)} 只）", ""] + (table(s) if len(s) else ["没有。"])
    (ROOT / "shared" / "拆单监控.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    if hits:
        out = ROOT / "data" / "signals" / "拆单吸筹.csv"
        new = pd.DataFrame(hits)
        if out.is_file():
            new = pd.concat([pd.read_csv(out, dtype=str), new.astype(str)]).drop_duplicates(["日期", "代码"], keep="last")
        new.to_csv(out, index=False)
    print(f"拆单监控：{len(t)} 只，吸筹 {int((t['信号'] == '拆单吸筹').sum())}，派发 {int((t['信号'] == '拆单派发').sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
