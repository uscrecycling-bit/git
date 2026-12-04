"""CFTC 期货持仓周报：E-mini 标普 / 纳指的资管、杠杆基金、交易商净持仓 → shared/期货持仓.md
只保存派生指标（净持仓、占比、3 年百分位）。不构成投资建议。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

from quant_lab import free_data as fd

lines = ["# 期货持仓（CFTC COT，金融期货）", "",
         "报告日与发布日期分别记录。CFTC 日历未覆盖的发布日期留空。百分位按近 156 份历史报告计算。",
         "**状态：观察**——还没通过统一检验（见 examples/38_cot_test.py），只作参考。", ""]
os.makedirs("data/macro", exist_ok=True)
for mkt, label in [("ES", "E-mini 标普 500"), ("NQ", "E-mini 纳指 100")]:
    try:
        d = fd.cot_tff(mkt, "2010-01-01")
    except Exception as e:  # noqa: BLE001
        lines += [f"## {label}", f"取数失败：{e}", ""]
        continue
    keep = [c for c in d.columns if c.endswith("净占比")]
    for c in keep:
        d[c.replace("净占比", "百分位")] = fd.pct_rank_trailing(d[c])
    d.to_csv(f"data/macro/cot_{mkt.lower()}.csv", encoding="utf-8")
    last, prev = d.iloc[-1], d.iloc[-2]
    lines += [f"## {label}（报告日 {d.index[-1]:%Y-%m-%d}）", "",
              "| 交易者 | 净持仓（张） | 周变化 | 占未平仓 | 3 年百分位 |", "|---|---|---|---|---|"]
    for g in fd.COT_GROUPS:
        if f"{g}净持仓" in d:
            lines.append(f"| {g} | {last[f'{g}净持仓']:,.0f} | {last[f'{g}净持仓'] - prev[f'{g}净持仓']:+,.0f} | "
                         f"{last[f'{g}净占比']:.1%} | {last[f'{g}百分位']:.0%} |")
    lines.append("")
lines += ["读法：资管（养老金、共同基金）偏长期配置；杠杆基金（对冲基金、CTA）偏短线和对冲，"
          "极端净空常出现在恐慌附近。是否有预测力，以 38 号检验结果为准。"]
open("shared/期货持仓.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
