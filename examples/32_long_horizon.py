"""长周期经典因子（持有 3 / 6 / 12 个月）的公平检验：

因子（每季度末计算，只用当时数据）：
  动量 12-1（过去 12 个月涨幅，去掉最近 1 个月）、质量（毛利 / 总资产，SEC 当时已申报）、价值（盈利收益率）、
  低波动（过去 1 年日波动率，越低越好）、综合（四个因子分位的平均）
组合：每季度末，当时的 S&P 500 成分股里因子最好的 20%，等权；次日开盘买入，持有 H 个月后次日开盘卖出；单边扣 0.10%。
基准：同一批股票（同池）等权，同样买卖时点。
统计：每个季度的"前 20% − 等权"超额；为避免重叠，t 值只用间隔 ≥ H 的批次。发现期 2013–2020，验证期 2021 起。
不构成投资建议。
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import backtest_utils as bu  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402

SPLIT = pd.Timestamp("2021-01-01")
COST = 0.001


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    he = load("he", "18_honest_eval.py")
    members = he.load_members()
    uni = sorted(set().union(*members["set"]))
    START = os.getenv("LH_START", "2013-01-01")  # SEC XBRL 2009–2011 才全面强制，最早约 2010
    px = pm.download_prices(uni, (pd.Timestamp(START) - pd.DateOffset(months=19)).strftime("%Y-%m-%d"))
    o, c = px["Open"], px["Close"]
    raw = px.get("RawClose", c)
    idx = c.index
    qe = pd.Series(idx, index=idx).groupby(idx.to_period("Q")).last()
    rebal = pd.DatetimeIndex(qe.values)
    rebal = rebal[rebal >= pd.Timestamp(START)]

    mom = (c.shift(21) / c.shift(252) - 1).reindex(rebal)
    vol = c.pct_change().rolling(252, min_periods=200).std().reindex(rebal)
    factors = {"动量 12-1": mom, "低波动": -vol}
    try:
        f19 = load("f19", "19_fundamental_factors.py")
        _, panels = f19.fundamental_panels({"rebal": rebal, "cols": c.columns, "raw_close": raw})
        factors["质量（毛利/资产）"] = panels["盈利能力"]
        factors["价值（盈利收益率）"] = panels["盈利收益率"]
    except Exception as e:  # noqa: BLE001
        print(f"财报因子取不到（{e}），只测价格类因子")

    def in_members(d):
        i = members.index.searchsorted(d, side="right") - 1
        return members["set"].iloc[i] if i >= 0 else set()

    ranks = {k: v.rank(axis=1, pct=True) for k, v in factors.items()}
    ranks["综合"] = pd.concat(ranks.values()).groupby(level=0).mean()
    cov = {k: float(v.notna().mean(axis=1).loc[:"2013-01-01"].mean()) for k, v in factors.items()} if START < "2013" else {}
    L = [f"===== 长周期经典因子：前 20% vs 同池等权（当时成分股、次日开盘成交、扣成本；起点 {START}）=====",
         ("2013 年前因子覆盖率（有值的股票比例）：" + "，".join(f"{k} {v:.0%}" for k, v in cov.items())) if cov else "", ""]
    for H in (3, 6, 12):
        L.append(f"━━ 持有 {H} 个月 ━━")
        for name, rk in ranks.items():
            rows = []
            for d in rebal:
                a = idx.searchsorted(d, side="right")
                end = d + pd.DateOffset(months=H)
                b = idx.searchsorted(end, side="right")
                if b >= len(idx) or a >= len(idx):
                    continue
                mem = in_members(d)
                s = rk.loc[d].dropna() if d in rk.index else pd.Series(dtype=float)
                # 只用买入日能拿到的信息选股（买入日有开盘价）；持有期内退市的照样算（ChatGPT 审查：不能用期末价格筛股票）
                cols = [t for t in s.index if t in mem and np.isfinite(o.iat[a, o.columns.get_loc(t)])]
                if len(cols) < 150:
                    continue
                exit_px = bu.exit_prices(o, c, a, b, cols)
                r = exit_px / o.iloc[a][cols] - 1
                n_del = int((~np.isfinite(o.iloc[b][cols].values.astype(float))).sum())
                top = s[cols] >= s[cols].quantile(0.8)
                # 策略和基准都按单边 0.10% 买卖一次（同口径），超额里成本相互抵消
                rows.append({"d": d, "ex": (r[top].mean() - 2 * COST) - (r.mean() - 2 * COST), "n_del": n_del})
            if not rows:
                continue
            full = pd.DataFrame(rows).set_index("d")
            df = full["ex"]
            disc, val = bu.split_cohorts(df.index, H, SPLIT, sessions=o.index)  # 跨越分界的批次两边都不用
            parts = []
            for lab, part in (("发现期", df[disc]), ("验证期", df[val])):
                step = max(1, H // 3)
                nono = part.iloc[::step]
                t = nono.mean() / nono.std() * np.sqrt(len(nono)) if len(nono) > 2 and nono.std() > 0 else np.nan
                nw = bu.newey_west_t(part, max(0, H // 3 - 1))
                ann = (1 + part.mean()) ** (12 / H) - 1
                parts.append(f"{lab} {len(part)} 批 超额 {part.mean():+.2%}/期（年化约 {ann:+.1%}，t {t:+.1f}，NW-t {nw:+.1f}，跑赢 {(part > 0).mean():.0%}）")
            parts.append(f"持有期内退市平均 {full['n_del'].mean():.1f} 只/批")
            L.append(f"  {name:<14} " + "；".join(parts))
        L.append("")
    L += ["怎么读：发现期和验证期都为正、验证期 t ≥ 2，才算这个因子在长周期上有效。不构成投资建议。"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
