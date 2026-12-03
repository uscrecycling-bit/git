"""模型分数 → 看多 / 看跌概率（校准）：用 ML v3 的历史分数（backtests/results/ml_v3_scores.csv.gz，前进式样本外），
按每月分数分成 5 档，统计下一个月：
  跑赢概率   个股收益高于当月全部股票中位数的比例（相对看多）
  上涨概率   个股绝对收益 > 0 的比例
  平均超额   相对中位数的平均超额收益
分发现期（2013–2020）和验证期（2021 起）两段，只有验证期算数。输出 backtests/results/calibration.csv。不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import pro_model as pm  # noqa: E402


def main():
    S = pd.read_csv(ROOT / "backtests" / "results" / "ml_v3_scores.csv.gz", index_col=0, parse_dates=True)
    tick = list(S.columns)
    px = pm.download_prices(tick, "2012-06-01")
    op = px["Open"]
    dates = S.index
    fwd = pm.period_returns(op, pd.DatetimeIndex(list(dates) + [op.index[-1]]))
    rows = []
    for d in dates:
        if d not in fwd.index:
            continue
        s, r = S.loc[d].dropna(), fwd.loc[d].reindex(S.columns)
        ok = s.index.intersection(r.dropna().index)
        if len(ok) < 100:
            continue
        s, r = s[ok], r[ok]
        q = pd.qcut(s.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
        med = r.median()
        for k in range(1, 6):
            x = r[q == k]
            rows.append({"date": d, "档": k, "跑赢": (x > med).mean(), "上涨": (x > 0).mean(), "超额": (x - med).mean(), "n": len(x)})
    R = pd.DataFrame(rows)
    out = []
    print("===== 模型分数校准：按分数分 5 档（5 = 最好），下一个月的结果 =====\n")
    for label, sl in (("2013–2020（发现期）", R["date"] < "2021-01-01"), ("2021 起（验证期）", R["date"] >= "2021-01-01")):
        g = R[sl].groupby("档")
        t = g.agg(月数=("date", "nunique"), 跑赢概率=("跑赢", "mean"), 上涨概率=("上涨", "mean"), 平均超额=("超额", "mean"))
        se = g["跑赢"].std() / np.sqrt(g["跑赢"].count())
        t["跑赢概率_t"] = (t["跑赢概率"] - 0.5) / se
        print(label)
        print(t.to_string(float_format=lambda v: f"{v:.3f}"))
        print()
        t["期间"] = label
        out.append(t.reset_index())
    pd.concat(out).to_csv(ROOT / "backtests" / "results" / "calibration.csv", index=False, encoding="utf-8-sig")
    print("说明：跑赢概率 50% = 没有信息；t 为相对 50% 的 t 值。只有验证期算真实成绩。不构成投资建议。")


if __name__ == "__main__":
    main()
