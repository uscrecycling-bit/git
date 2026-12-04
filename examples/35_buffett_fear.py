"""学习 W3Data MegaFG 的理念（巴菲特：别人恐惧时贪婪），用我们自己的、公开的算法检验：
"个股极度恐惧 + 便宜（价值）+ 好公司（质量）" 是否在之后 3/6 个月跑赢。

个股恐惧贪婪（0–100，越低越恐惧；每月末只用当时数据）= 下面四项在股票池里分位的平均：
  52 周区间位置（(收盘−52 周低) / (52 周高−52 周低)）、RSI(14)、收盘 / 200 日线、20 日涨幅
规则（每月末，当时的 S&P 500 成分股；次日开盘买，持有 H 个月后次日开盘卖；单边 0.10%）：
  A 只看恐惧：恐惧贪婪最低 20%
  B 恐惧 + 价值：恐惧最低 20% 且 盈利收益率在前 50%
  C 恐惧 + 价值 + 质量（巴菲特式）：再加 毛利/资产 在前 50%
  D 只看价值（对照）：盈利收益率前 20%
基准：同池等权。发现期 2013–2020，验证期 2021 起。不构成投资建议。
"""
from __future__ import annotations

import importlib.util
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


def rsi(c: pd.DataFrame, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def main():
    he = load("he", "18_honest_eval.py")
    members = he.load_members()
    uni = sorted(set().union(*members["set"]))
    px = pm.download_prices(uni, "2011-06-01")
    o, c = px["Open"], px["Close"]
    raw = px.get("RawClose", c)
    idx = c.index
    me = pd.DatetimeIndex(pd.Series(idx, index=idx).groupby(idx.to_period("M")).last().values)
    rebal = me[me >= pd.Timestamp("2013-01-01")]
    hi, lo = c.rolling(252, min_periods=200).max(), c.rolling(252, min_periods=200).min()
    parts = [((c - lo) / (hi - lo).replace(0, np.nan)), rsi(c), c / c.rolling(200, min_periods=150).mean(), c / c.shift(20) - 1]
    f19 = load("f19", "19_fundamental_factors.py")
    _, panels = f19.fundamental_panels({"rebal": rebal, "cols": c.columns, "raw_close": raw})
    val, qual = panels["盈利收益率"], panels["盈利能力"]

    def mem_at(d):
        i = members.index.searchsorted(d, side="right") - 1
        return members["set"].iloc[i] if i >= 0 else set()

    L = ["===== 学习 W3Data MegaFG：巴菲特式「恐惧中买便宜的好公司」（S&P 500 当时成分，月度）=====", ""]
    res = {k: {3: [], 6: []} for k in ("A 只看恐惧", "B 恐惧+价值", "C 恐惧+价值+质量", "D 只看价值（对照）")}
    last_pick = {}
    for d in rebal:
        a = idx.searchsorted(d, side="right")
        mem = mem_at(d)
        cols = [t for t in c.columns if t in mem and np.isfinite(c.at[d, t])]
        if len(cols) < 200:
            continue
        fg = pd.concat([p.loc[d, cols].rank(pct=True) for p in parts], axis=1).mean(axis=1) * 100
        v = val.loc[d, cols].rank(pct=True) if d in val.index else pd.Series(np.nan, index=cols)
        q = qual.loc[d, cols].rank(pct=True) if d in qual.index else pd.Series(np.nan, index=cols)
        fear = fg <= fg.quantile(0.2)
        picks = {"A 只看恐惧": fear, "B 恐惧+价值": fear & (v >= 0.5), "C 恐惧+价值+质量": fear & (v >= 0.5) & (q >= 0.5),
                 "D 只看价值（对照）": v >= 0.8}
        last_pick = {k: sorted(fg[m].index)[:15] for k, m in picks.items()}
        for H in (3, 6):
            b = idx.searchsorted(d + pd.DateOffset(months=H), side="right")
            if b >= len(idx) or a >= len(idx):
                continue
            ok = [t for t in cols if np.isfinite(o.iat[a, o.columns.get_loc(t)])]
            r = bu.exit_prices(o, c, a, b, ok) / o.iloc[a][ok] - 1  # 持有期内退市的按最后有效价计（不删）
            for k, m in picks.items():
                sel = [t for t in m[m].index if t in r.index]
                if len(sel) >= 5:
                    res[k][H].append((d, r[sel].mean() - r.mean() - 2 * COST, len(sel)))
    for H in (3, 6):
        L.append(f"━━ 持有 {H} 个月（每月一批，批次重叠；t 只用间隔 {H} 个月的批次）━━")
        for k, rows in res.items():
            if not rows[H]:
                continue
            df = pd.DataFrame(rows[H], columns=["d", "ex", "n"]).set_index("d")
            out = []
            disc, val = bu.split_cohorts(df.index, H, SPLIT, sessions=o.index)
            for lab, part in (("发现期", df[disc]), ("验证期", df[val])):
                nono = part["ex"].iloc[::H]
                t = nono.mean() / nono.std() * np.sqrt(len(nono)) if len(nono) > 2 and nono.std() > 0 else np.nan
                out.append(f"{lab} 超额 {part['ex'].mean():+.2%}/批（年化约 {(1 + part['ex'].mean()) ** (12 / H) - 1:+.1%}，t {t:+.1f}，"
                           f"跑赢 {(part['ex'] > 0).mean():.0%}，平均 {part['n'].mean():.0f} 只）")
            L.append(f"  {k:<16} " + "；".join(out))
        L.append("")
    L.append("本月入选（巴菲特式 C，最多 15 只）：" + "、".join(last_pick.get("C 恐惧+价值+质量", [])))
    L += ["", "怎么读：C 要比 A（只看恐惧）和 D（只看价值）都好，而且两段都为正，才说明「恐惧 + 价值 + 质量」组合有增量。不构成投资建议。"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
