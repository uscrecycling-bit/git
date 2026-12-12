"""SEE Issue #86/#90/#87 研究：SPY 20 日上涨概率预测的校准、漂移与压力状态误差集中。

只读 data/forecast/spy_oos.csv（Alpaca 派生的样本外预测存档），不拟合、不改权重。
用法：python backtests/see_forecast_audit.py > backtests/SEE预测校准审计-2026-12-12.md 的数据部分
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simons_evolution.forecast_review import load_forecasts, matured_rows  # noqa: E402
from quant_lab.mre import newey_west_t  # noqa: E402

H = 20
SPLIT = "2021-01-01"  # 发现期 / 验证期分界（与统一训练方案一致）


def nw(x: pd.Series, lag: int = H) -> dict:
    from scipy.stats import norm
    t = float(newey_west_t(x.dropna().to_numpy(float), lags=lag))
    return {"nw_t": round(t, 2), "p": round(float(2 * (1 - norm.cdf(abs(t)))), 4)}


def loss_diff_stats(d: pd.Series) -> dict:
    """d = 模型 Brier 损失 − 基准 Brier 损失；>0 代表模型更差。"""
    out = {"n": int(d.notna().sum()), "mean": round(float(d.mean()), 5)}
    out.update(nw(d))
    # 不重叠：20 个起点各取每 20 行一个，取平均 t
    ts = []
    for k in range(H):
        s = d.iloc[k::H].dropna().to_numpy(float)
        if len(s) > 5:
            ts.append(s.mean() / (s.std(ddof=1) / np.sqrt(len(s))))
    out["nonoverlap_t_mean"] = round(float(np.mean(ts)), 2)
    out["nonoverlap_n"] = int(len(d.iloc[0::H].dropna()))
    return out


def main() -> None:
    f = matured_rows(load_forecasts(ROOT / "data/forecast/spy_oos.csv"), horizon_sessions=H)
    p, b, y = f["预测上涨20"], f["基准上涨20"], f["上涨20"]
    lp, lb = (p - y) ** 2, (b - y) ** 2
    d = lp - lb
    print(f"样本 {f.index.min().date()}–{f.index.max().date()}，成熟 {len(f)} 条")
    for name, m in [("全样本", slice(None)), ("发现期<2021", f.index < SPLIT), ("验证期≥2021", f.index >= SPLIT),
                    ("最近252", f.index >= f.index[-252])]:
        dd = d[m] if not isinstance(m, slice) else d
        skill = 1 - lp[m].mean() / lb[m].mean() if not isinstance(m, slice) else 1 - lp.mean() / lb.mean()
        print(name, "Brier技能", round(float(skill), 4), loss_diff_stats(dd))
    # 校准：分箱 + 校准截距/斜率（y ~ a + b·p，仅诊断）
    bins = pd.cut(p, [0, .4, .5, .6, .7, 1], right=False)
    print(pd.DataFrame({"n": y.groupby(bins, observed=False).size(), "均值概率": p.groupby(bins, observed=False).mean(),
                        "实际上涨率": y.groupby(bins, observed=False).mean(),
                        "基准均值": b.groupby(bins, observed=False).mean()}).round(3).to_string())
    for name, m in [("发现期", f.index < SPLIT), ("验证期", f.index >= SPLIT)]:
        X = np.column_stack([np.ones(m.sum()), p[m]])
        coef = np.linalg.lstsq(X, y[m].to_numpy(float), rcond=None)[0]
        print(name, "校准 y=a+b·p", np.round(coef, 3), "平均偏差 p−y", round(float((p[m] - y[m]).mean()), 4))
    # 漂移：逐年 Brier 技能
    yr = pd.DataFrame({"lp": lp, "lb": lb}).groupby(f.index.year).mean()
    yr["技能"] = 1 - yr.lp / yr.lb
    print(yr.round(4).to_string())
    roll = (1 - lp.rolling(252).mean() / lb.rolling(252).mean()).dropna()
    print("滚动252日技能：<0 的比例", round(float((roll < 0).mean()), 3), "最近", round(float(roll.iloc[-1]), 4),
          "最小", round(float(roll.min()), 4), "最大", round(float(roll.max()), 4))

    # #87 压力状态（只用预测当日字段）
    stress = (f["预测大跌20"] >= 0.40) | (f["预测波动20"] >= 0.20)
    print("压力状态样本", int(stress.sum()), "/", len(f))
    for name, m in [("全样本", np.ones(len(f), bool)), ("发现期", f.index < SPLIT), ("验证期", f.index >= SPLIT)]:
        s = stress[m].astype(float)
        L = lp[m]
        X = np.column_stack([np.ones(len(s)), s])
        coef = np.linalg.lstsq(X, L.to_numpy(float), rcond=None)[0]
        resid = L.to_numpy(float) - X @ coef
        # NW 回归 t（Bartlett, lag=H）
        T = len(resid)
        u = X * resid[:, None]
        S = u.T @ u
        for l in range(1, H + 1):
            w = 1 - l / (H + 1)
            G = u[l:].T @ u[:-l]
            S += w * (G + G.T)
        XtXi = np.linalg.inv(X.T @ X)
        V = XtXi @ S @ XtXi
        t = coef[1] / np.sqrt(V[1, 1])
        from scipy.stats import norm
        print(name, f"n={T} 压力n={int(s.sum())} 压力组Brier={L[s.astype(bool)].mean():.4f} 其余={L[~s.astype(bool)].mean():.4f} "
              f"差={coef[1]:+.4f} NW t={t:.2f} p={2*(1-norm.cdf(abs(t))):.3f}")
        # 压力组内模型 vs 基准
        if s.sum() > 20:
            print("   压力组 模型−基准损失", loss_diff_stats(d[m][s.astype(bool).to_numpy()]))


if __name__ == "__main__":
    main()
