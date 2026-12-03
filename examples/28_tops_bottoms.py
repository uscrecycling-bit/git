"""见底与逃顶信号检验（SPY，2000 年起）。

见底信号（之后应当涨得比平时多、再跌的空间小）：
  B1 恐慌退潮：VIX/VIX3M 近 10 天最高 > 1.05、今天 < 0.95（2007 起有 VIX3M）
  B2 投降式抛售后反转：SPY 离 52 周高点跌 ≥ 10% 且 VIX ≥ 30，之后 VIX 回落到 10 天最高的 80% 以下
  B3 广度极度超卖：S&P 500 成分股站上 50 日线的比例 < 15%，之后回升到 > 25%
  B4 欧奈尔"追盘日"：从近期低点反弹的第 4–10 天，SPY 涨 ≥ 1.2% 且成交量高于前一天，前提是之前跌了 ≥ 8%
逃顶信号（之后应当涨得比平时少、60 天内大跌的概率高）：
  T1 派发日堆积：25 天内 ≥ 5 个派发日（SPY 跌 ≥ 0.2% 且放量）
  T2 广度背离：SPY 离 52 周高点 < 3%，但站上 200 日线的成分股比例比 3 个月前低 15 个百分点以上
  T3 极度自满：VIX < 13 且 VIX 1 年分位 < 10%
  T4 信用恶化：高收益债利差 20 天扩大 ≥ 0.5 个百分点
  T5 跌破 200 日线（收盘连续 3 天在下方）
每个信号之后 60 天内只算一次（去掉连发）。统计之后 20/60/120 天收益、胜率，以及 60 天内最大跌幅 ≥ 10% 的概率，
和任意一天的基准对比。发现期 2000–2012，验证期 2013 起。不构成投资建议。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab.data import load_fred  # noqa: E402

SPLIT = pd.Timestamp("2013-01-01")


def dedupe(sig: pd.Series, gap: int = 60) -> list:
    out, last = [], None
    idx = sig.index
    for i in np.flatnonzero(sig.fillna(False).values):
        if last is None or i - last >= gap:
            out.append(idx[i])
            last = i
    return out


def evaluate(name, days, spy, L):
    f = {n: spy.shift(-n) / spy - 1 for n in (20, 60, 120)}
    low60 = spy[::-1].rolling(60, min_periods=1).min()[::-1].shift(-1) / spy - 1   # 之后 60 天最低点
    base = {n: f[n].dropna() for n in f}
    base_dd = (low60 <= -0.10).mean()
    L.append(f"【{name}】共 {len(days)} 次")
    for lab, a, b in (("发现期", None, SPLIT), ("验证期", SPLIT, None)):
        d = [x for x in days if (a is None or x >= a) and (b is None or x < b)]
        d = [x for x in d if x in f[120].dropna().index] or [x for x in d if x in f[20].dropna().index]
        if not d:
            L.append(f"  {lab}：0 次")
            continue
        parts = []
        for n in (20, 60, 120):
            v = f[n].reindex(d).dropna()
            if len(v):
                parts.append(f"{n}天 {v.mean():+.1%}（胜率 {(v > 0).mean():.0%}）")
        dd = (low60.reindex(d) <= -0.10).mean()
        L.append(f"  {lab} {len(d):2d} 次：" + "  ".join(parts) + f"  60天内跌≥10% 概率 {dd:.0%}")
    L.append(f"  基准（任意一天）：60天 {base[60].mean():+.1%}（胜率 {(base[60] > 0).mean():.0%}），120天 {base[120].mean():+.1%}；"
             f"60天内跌≥10% 概率 {base_dd:.0%}")
    if days:
        L.append("  最近几次：" + "、".join(f"{x:%Y-%m-%d}" for x in days[-6:]))
    L.append("")


def main():
    spec = importlib.util.spec_from_file_location("he", ROOT / "examples" / "18_honest_eval.py")
    he = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(he)
    members = he.load_members()
    uni = sorted(set().union(*members["set"])) if members is not None else pm.load_universe()["yf"].tolist()
    px = pm.download_prices(uni + ["SPY"], "1999-01-01")
    spy = px["Close"]["SPY"].dropna()
    vol = px["Volume"]["SPY"].reindex(spy.index)
    c = px["Close"].drop(columns=["SPY"], errors="ignore").reindex(spy.index)
    if members is not None:
        mem = pd.DataFrame(False, index=c.index, columns=c.columns)
        pos = members.index.searchsorted(c.index, side="right") - 1
        sets = members["set"].tolist()
        cache = {}
        for i, p in enumerate(pos):
            if p not in cache:
                cache[p] = np.array([x in sets[p] for x in c.columns]) if p >= 0 else np.zeros(len(c.columns), bool)
            mem.iloc[i] = cache[p]
        c = c.where(mem)
    above50 = (c > c.rolling(50, min_periods=40).mean()).where(c.notna()).mean(axis=1) * 100
    above200 = (c > c.rolling(200, min_periods=150).mean()).where(c.notna()).mean(axis=1) * 100
    vix = load_fred("VIXCLS", "1998-01-01").reindex(spy.index).ffill()
    try:
        v3 = load_fred("VXVCLS", "2007-01-01").reindex(spy.index).ffill()
    except Exception:  # noqa: BLE001
        v3 = pd.Series(np.nan, index=spy.index)
    try:
        hy = load_fred("BAMLH0A0HYM2", "1998-01-01").reindex(spy.index).ffill()
    except Exception:  # noqa: BLE001
        hy = pd.Series(np.nan, index=spy.index)
    hi252 = spy.rolling(252, min_periods=200).max()
    dd = spy / hi252 - 1
    ret = spy.pct_change()
    ma200 = spy.rolling(200, min_periods=150).mean()

    # ---- 见底 ----
    r = vix / v3
    b1 = (r.rolling(10).max() > 1.05) & (r < 0.95)
    stress = ((dd <= -0.10) & (vix >= 30)).rolling(20).max().astype(bool)
    b2 = stress & (vix < 0.8 * vix.rolling(10).max())
    washed = (above50 < 15).rolling(20).max().astype(bool)
    b3 = washed & (above50 > 25)
    low = spy.rolling(10).min()
    days_from_low = spy.index.to_series().groupby((spy == low).cumsum()).cumcount()
    b4 = (dd.rolling(30).min() <= -0.08) & days_from_low.between(4, 10) & (ret >= 0.012) & (vol > vol.shift(1))
    # ---- 逃顶 ----
    dist = ((ret <= -0.002) & (vol > vol.shift(1))).astype(int).rolling(25).sum()
    t1 = (dist >= 5) & (dd > -0.05)
    t2 = (dd > -0.03) & (above200 < above200.shift(63) - 15)
    vpct = vix.rolling(252, min_periods=200).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
    t3 = (vix < 13) & (vpct < 0.10)
    t4 = (hy - hy.shift(20)) >= 0.5
    t5 = (spy < ma200).rolling(3).sum() == 3
    t5 = t5 & ~t5.shift(1, fill_value=False)

    L = ["===== 见底与逃顶信号检验（SPY，2000 年起；每个信号 60 天内只算一次）=====",
         f"最新 {spy.index[-1]:%Y-%m-%d}：SPY 离 52 周高点 {dd.iloc[-1]:+.1%}；站上 50 日线比例 {above50.iloc[-1]:.0f}%，站上 200 日线 {above200.iloc[-1]:.0f}%；"
         f"25 天派发日 {int(dist.iloc[-1])} 个；VIX {vix.iloc[-1]:.1f}", "",
         "━━ 见底信号（好的信号：之后收益高于基准、60 天内再跌 10% 的概率低）━━", ""]
    for name, s in (("B1 恐慌退潮（VIX 倒挂结束）", b1), ("B2 投降式抛售后反转", b2), ("B3 广度极度超卖后回升", b3), ("B4 欧奈尔追盘日", b4)):
        evaluate(name, dedupe(s.loc["2000-01-01":]), spy, L)
    L += ["━━ 逃顶信号（好的信号：之后收益低于基准、60 天内大跌概率高）━━", ""]
    for name, s in (("T1 派发日堆积（25 天 ≥ 5 个）", t1), ("T2 广度背离（指数近高点、广度变差）", t2),
                    ("T3 极度自满（VIX<13 且 1 年最低 10%）", t3), ("T4 信用恶化（利差 20 天扩大 ≥0.5）", t4), ("T5 连续 3 天收在 200 日线下方", t5)):
        evaluate(name, dedupe(s.loc["2000-01-01":]), spy, L)
    L.append("今天各信号状态：" + "，".join(f"{n} {'⚠️触发' if bool(s.iloc[-1]) else '—'}" for n, s in
                                     (("B1", b1), ("B2", b2), ("B3", b3), ("B4", b4), ("T1", t1), ("T2", t2), ("T3", t3), ("T4", t4), ("T5", t5))))
    L += ["", "怎么读：见底信号要在两个时期都明显好于基准；逃顶信号要在两个时期都让之后收益变差或大跌概率变高。",
          "次数少的信号（< 10 次）只能当参考。不构成投资建议。"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
