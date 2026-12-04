"""#61 CFTC 期货持仓能否预测大盘？（统一检验标准 v2）
信号：E-mini 标普的杠杆基金 / 资管净占比，在过去 3 年中的百分位（≤10% 极端看空，≥90% 极端看多）。
对齐：根据 CFTC 发布日历，在发布日之后的第一个交易日开盘买入 SPY，持有 20 / 60 个交易日。
对比：同一批可核验发布日后的无条件收益。发现期 2010–2017，验证期 2018 起；跨期样本剔除；Newey-West t。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from quant_lab import backtest_utils as bu
from quant_lab import free_data as fd
from quant_lab.pro_model import download_prices

SPLIT = pd.Timestamp("2018-01-01")
COST = 0.001 * 2

px = download_prices(["SPY"], "2009-01-01")
o, c = px["Open"]["SPY"].dropna(), px["Close"]["SPY"].dropna()
days = o.index
out = ["# #61 CFTC 期货持仓 → SPY 前瞻收益", ""]

for mkt in ["ES", "NQ"]:
    d = fd.cot_tff(mkt, "2006-01-01")
    if d.empty:
        out.append(f"- {mkt}：无 COT 数据")
        continue
    n_ver = int(d["可用日"].notna().sum())
    # 官方日历只覆盖近一年多，不够做历史检验；主检验用“日历优先、其余按规则推算”的发布日，
    # 停摆补发期剔除。另报告只用已核实日期的样本数（Codex PR #4 的严格口径）。
    verified = d.dropna(subset=["可用日_推算"]).copy()
    verified["可用日"] = verified["可用日_推算"]
    verified = verified.sort_values("可用日", kind="stable")
    out.append(f"- {mkt}：官方日历核实 {n_ver}/{len(d)} 份；规则推算补足后可用 {len(verified)} 份（停摆补发期剔除）。")
    for g in fd.COT_GROUPS:
        col = f"{g}净占比"
        if col not in verified:
            continue
        pr = fd.pct_rank_trailing(verified[col])
        ev = pd.DataFrame({"pr": pr, "avail": verified["可用日"]}).dropna()
        # 可用日之后第一个交易日开盘入场
        ev["i"] = days.searchsorted(ev["avail"], side="right")
        for H in (20, 60):
            ok = ev["i"] + H < len(days)
            e = ev[ok].copy()
            e["entry"] = days[e["i"]]
            e["exit"] = days[e["i"] + H]
            e["ret"] = o.reindex(e["exit"]).values / o.reindex(e["entry"]).values - 1 - COST
            e = e.dropna(subset=["ret"])
            disc = e[e["exit"] < SPLIT]
            val = e[e["entry"] >= SPLIT]
            lags = max(1, H // 5)
            for nm, m in [("≤10%", lambda x: x["pr"] <= 0.10), ("≥90%", lambda x: x["pr"] >= 0.90)]:
                row = []
                for tag, s in [("发现", disc), ("验证", val)]:
                    sel = s[m(s)]
                    ex = sel["ret"] - s["ret"].mean()
                    t = bu.newey_west_t(ex.values, lags) if len(sel) > 5 else np.nan
                    row.append(f"{tag} n={len(sel)} 均值 {sel['ret'].mean():+.2%} vs 基准 {s['ret'].mean():+.2%} t={t:.2f}")
                out.append(f"- {mkt} {g} {nm} 持有{H}日：" + "；".join(row))
    out.append("")
out += ["判定：发现期和验证期同向、验证期 t ≥ 2 才算有效。",
        "发布日：日历未覆盖的用规则推算（周五 15:30，假日顺延，停摆补发剔除），在下一个开盘成交；属保守近似。",
        "注意：样本是周频，重叠持有期已用 Newey-West 调整，但独立事件数少，结论偏保守。"]
txt = "\n".join(out)
print(txt)
os.makedirs("backtests/results", exist_ok=True)
open("backtests/results/38_cot_test.txt", "w", encoding="utf-8").write(txt + "\n")
