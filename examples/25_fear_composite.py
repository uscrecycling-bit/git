"""恐慌综合指数（大盘择时）：把几个各自偏弱的恐慌信号合成一个，用 1993 年以来的长历史检验。

成分（每天只用当天及以前的数据，越大 = 越恐慌）：
  ① VIX 在过去 252 天的分位
  ② VIX / VIX3M（期限倒挂程度；2007 年前没有 VIX3M，就只用其他成分）
  ③ SPY 离 52 周高点的跌幅
  ④ SPY 低于 200 日线的幅度
综合 = 可用成分分位的平均（0–100）。
检验：
  A 分档：综合分位五档 → 之后 20/60/120 天 SPY 收益（非重叠抽样，每 20 天取一次）
  B 事件："恐慌高峰后回落"——综合 ≥ 80 之后首次跌回 60 以下，之后 60/120 天收益和胜率
发现期 1993–2010，验证期 2011 起。不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab.data import load_fred  # noqa: E402

SPLIT = pd.Timestamp("2011-01-01")


def pct_rank(s: pd.Series, n: int = 252) -> pd.Series:
    return s.rolling(n, min_periods=int(n * 0.8)).apply(lambda x: (x[:-1] < x[-1]).mean() * 100, raw=True)


def build():
    spy = pm.download_prices(["SPY"], "1993-01-29")["Close"]["SPY"].dropna()
    vix = load_fred("VIXCLS", "1992-01-01").reindex(spy.index).ffill()
    try:
        v3 = load_fred("VXVCLS", "2007-01-01").reindex(spy.index).ffill()
    except Exception:  # noqa: BLE001
        v3 = pd.Series(np.nan, index=spy.index)
    parts = pd.DataFrame(index=spy.index)
    parts["VIX分位"] = pct_rank(vix)
    parts["期限倒挂"] = pct_rank(vix / v3)
    parts["离高点跌幅"] = pct_rank(1 - spy / spy.rolling(252, min_periods=200).max())
    parts["低于200日线"] = pct_rank(-(spy / spy.rolling(200, min_periods=150).mean() - 1))
    comp = parts.mean(axis=1, skipna=True).where(parts.notna().sum(axis=1) >= 3)
    return spy, parts, comp


def fwd(spy, n):
    return spy.shift(-n) / spy - 1


def table_quintiles(spy, comp, L):
    for name, a, b in (("发现期 1993–2010", None, SPLIT), ("验证期 2011 起", SPLIT, None)):
        idx = comp.loc[a:b].dropna().index[::20]  # 非重叠抽样
        L.append(f"\n  {name}（每 20 天取一个样本，共 {len(idx)} 个）")
        L.append("  档位            样本   20天均值  60天均值  120天均值  120天胜率")
        q = pd.cut(comp.loc[idx], [-1, 20, 40, 60, 80, 101], labels=["最贪婪 0–20", "20–40", "40–60", "60–80", "最恐慌 80–100"])
        for lab in q.cat.categories:
            ii = q[q == lab].index
            if len(ii) < 5:
                continue
            f20, f60, f120 = (fwd(spy, n).loc[ii] for n in (20, 60, 120))
            L.append(f"  {lab:<14} {len(ii):4d}   {f20.mean():+6.2%}   {f60.mean():+6.2%}   {f120.mean():+7.2%}    {(f120 > 0).mean():.0%}")
    base = fwd(spy, 120).iloc[::20].dropna()
    L.append(f"\n  基准：任意时点 120 天均值 {base.mean():+.2%}，胜率 {(base > 0).mean():.0%}")


def events(spy, comp, L, hi=80, lo=60, cooldown=60):
    ev, armed, last = [], False, None
    for d, v in comp.dropna().items():
        if v >= hi:
            armed = True
        elif armed and v < lo and (last is None or (d - last).days > cooldown * 1.4):
            ev.append(d)
            armed, last = False, d
    L.append(f"\n  事件：综合 ≥ {hi} 后首次回落到 {lo} 以下（恐慌高峰后回落），共 {len(ev)} 次")
    for name, a, b in (("发现期", None, SPLIT), ("验证期", SPLIT, None)):
        e = [d for d in ev if (a is None or d >= a) and (b is None or d < b)]
        if not e:
            continue
        f60, f120 = fwd(spy, 60).reindex(e).dropna(), fwd(spy, 120).reindex(e).dropna()
        L.append(f"  {name}：{len(e)} 次；60 天均值 {f60.mean():+.2%}（胜率 {(f60 > 0).mean():.0%}）；"
                 f"120 天均值 {f120.mean():+.2%}（胜率 {(f120 > 0).mean():.0%}）")
    L.append("  最近 8 次：" + "、".join(f"{d:%Y-%m-%d}" for d in ev[-8:]))
    return ev


def main():
    spy, parts, comp = build()
    L = ["===== 恐慌综合指数（大盘择时，1993 年起）=====",
         f"最新 {comp.dropna().index[-1]:%Y-%m-%d}：综合 {comp.dropna().iloc[-1]:.0f}"
         + "（" + "，".join(f"{k} {v:.0f}" for k, v in parts.iloc[-1].dropna().items()) + "）"]
    L.append("\n一、分档检验（越恐慌之后越涨才说明有用）")
    table_quintiles(spy, comp, L)
    L.append("\n二、事件检验")
    events(spy, comp, L)
    L.append("\n三、单个成分 vs 综合（验证期，最恐慌 20% 的 120 天均值减全部均值）")
    for k in list(parts.columns) + ["综合"]:
        s = comp if k == "综合" else parts[k]
        idx = s.loc[SPLIT:].dropna().index[::20]
        f = fwd(spy, 120).loc[idx]
        top = f[s.loc[idx] >= 80]
        if len(top) >= 5:
            L.append(f"  {k:<10} 样本 {len(top):3d}  超额 {top.mean() - f.mean():+.2%}  胜率 {(top > 0).mean():.0%}")
    L += ["", "怎么读：最恐慌档之后 60/120 天收益明显高于基准，并且发现期和验证期方向一致，才算有效。",
          "样本按 20 天间隔抽取以减少重叠；事件数少时结论要打折。不构成投资建议。"]
    out = ROOT / "backtests" / "results"
    pd.DataFrame({"综合": comp, **parts}).dropna(how="all").tail(600).round(1).to_csv(out / "fear_composite.csv")
    print("\n".join(L))


if __name__ == "__main__":
    main()
