"""#63 市场广度用来判断大盘阶段（用户：“广度是检测大盘”）。

上一轮只测了“广度能否改善 SPY 5 日方向”，没有增量；但广度在实务上是用来判断**阶段底部和顶部**的。
这里事先登记三个经典用法（阈值固定，不调参），只用当时的标普成分股（含后来退市的），
2016 年前价格用雅虎衔接（退市股缺数据会让广度略偏乐观，结果注明）：
  1 广度推力（Zweig Breadth Thrust）：上涨家数占比的 10 日均线，10 个交易日内从 ≤0.40 升到 ≥0.615 → 底部确认
  2 广度冲洗：站上 200 日线的成分股占比 ≤20% → 恐慌底部区
  3 窄幅新高（顶部背离）：SPY 在 52 周高点 2% 以内，但站上 200 日线的成分股 ≤55% → 上涨不健康
结果：SPY 之后 20 / 60 / 120 个交易日收益（次日开盘入场，双边各 0.10%）、60 日内回撤 ≥10% 的概率，
对比同期全部交易日；发现期 2008–2017（按退出日），验证期 2018 起（按入场日）；事件间隔 ≥20 日去重。不构成投资建议。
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
from quant_lab import pro_model as pm  # noqa: E402

SPLIT = pd.Timestamp("2018-01-01")
FEE = 0.001


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def member_mask(members: pd.DataFrame, idx, cols) -> pd.DataFrame:
    """每个交易日的当时成分（用前一个已知成分表，不看未来）。"""
    pos = members.index.searchsorted(idx, side="right") - 1
    m = np.zeros((len(idx), len(cols)), dtype=bool)
    col_i = {c: i for i, c in enumerate(cols)}
    last, row = None, None
    for r, p in enumerate(pos):
        if p < 0:
            continue
        if p != last:
            row = np.zeros(len(cols), dtype=bool)
            for t in members["set"].iloc[p]:
                if t in col_i:
                    row[col_i[t]] = True
            last = p
        m[r] = row
    return pd.DataFrame(m, index=idx, columns=cols)


def breadth_series(c: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    chg = c.diff()
    valid = mask & chg.notna()
    adv = ((chg > 0) & valid).sum(axis=1)
    dec = ((chg < 0) & valid).sum(axis=1)
    ratio = adv / (adv + dec).replace(0, np.nan)
    sma = c.rolling(200, min_periods=150).mean()
    has = mask & sma.notna() & c.notna()
    above = ((c > sma) & has).sum(axis=1) / has.sum(axis=1).replace(0, np.nan)
    out = pd.DataFrame({"上涨占比": ratio, "EMA10": ratio.ewm(span=10, adjust=False).mean(),
                        "站上200日占比": above, "覆盖": valid.sum(axis=1) / mask.sum(axis=1).replace(0, np.nan),
                        "200日覆盖": has.sum(axis=1) / mask.sum(axis=1).replace(0, np.nan)})
    return out


def thrust(ema10: pd.Series, lo=0.40, hi=0.615, win=10) -> pd.Series:
    """今天 ≥hi，且过去 win 个交易日内（含今天）出现过 ≤lo。"""
    was_low = (ema10 <= lo).rolling(win, min_periods=1).max().astype(bool)
    return (ema10 >= hi) & was_low


def dedupe(sig: pd.Series, gap=20) -> pd.Series:
    out = pd.Series(False, index=sig.index)
    last = -10**9
    for i, v in enumerate(sig.values):
        if v and i - last >= gap:
            out.iloc[i] = True
            last = i
    return out


def evaluate(name, sig, o, lo, L):
    days = o.index
    ent = days.to_series().shift(-1)
    ev = dedupe(sig.reindex(days).fillna(False).astype(bool))
    L.append(f"【{name}】事件 {int(ev.sum())} 次（间隔 ≥20 日）")
    for H in (20, 60, 120):
        ret = o.shift(-(H + 1)) / o.shift(-1) * (1 - FEE) / (1 + FEE) - 1
        ex = days.to_series().shift(-(H + 1))
        parts = []
        for lab, per in (("发现", ex < SPLIT), ("验证", ent >= SPLIT)):
            base = ret[per & ret.notna()]
            hit = ret[per & ev & ret.notna()]
            if len(hit) < 3:
                parts.append(f"{lab} {len(hit)} 次（太少）")
                continue
            se = base.std() / np.sqrt(len(hit))
            parts.append(f"{lab} {len(hit)} 次 均值 {hit.mean():+.1%} vs 全部 {base.mean():+.1%}，胜率 {(hit > 0).mean():.0%} vs {(base > 0).mean():.0%}，"
                         f"粗略 z={(hit.mean() - base.mean()) / se:+.1f}")
        L.append(f"  {H} 日：" + "；".join(parts))
    fut_low = lo[::-1].rolling(60, min_periods=60).min()[::-1].shift(-1)
    dd = (fut_low / o.shift(-1) - 1 <= -0.10)
    parts = []
    for lab, per in (("发现", ent < SPLIT), ("验证", ent >= SPLIT)):
        base = dd[per & fut_low.notna()]
        hit = dd[per & ev & fut_low.notna()]
        if len(hit):
            parts.append(f"{lab} {int(hit.sum())}/{len(hit)} = {hit.mean():.0%} vs 全部 {base.mean():.0%}")
    L.append("  60 日内回撤 ≥10%：" + "；".join(parts))
    L.append("  事件日期：" + "、".join(f"{d:%Y-%m-%d}" for d in ev[ev].index[-12:]))
    L.append("")


def main():
    os.environ.setdefault("PRICE_SOURCE", "alpaca_spliced")
    he = load("he", "18_honest_eval.py")
    members = he.load_members()
    members = members.loc["2006-01-01":]
    uni = sorted(set().union(*members["set"]))
    px = pm.download_prices(uni + ["SPY"], "2006-06-01")
    c = px["Close"]
    spy_o, spy_c = px["Open"]["SPY"].dropna(), c["SPY"].dropna()
    spy_lo = px["Low"]["SPY"].reindex(spy_o.index) if "Low" in px else spy_c
    cols = [t for t in uni if t in c.columns]
    cc = c[cols].reindex(spy_o.index)
    mask = member_mask(members, cc.index, cols)
    b = breadth_series(cc, mask)
    b = b[b["覆盖"] >= 0.7]
    L = ["# #63 广度判断大盘阶段（当时标普成分，2016 年前雅虎衔接）", "",
         f"广度覆盖：{b.index.min():%Y-%m-%d} 起，成分覆盖中位数 {b['覆盖'].median():.0%}；最新 {b.index[-1]:%Y-%m-%d}："
         f"上涨占比 10 日均线 {b['EMA10'].iloc[-1]:.2f}，站上 200 日线占比 {b['站上200日占比'].iloc[-1]:.0%}", ""]
    o = spy_o.reindex(b.index)
    lo = spy_lo.reindex(b.index)
    hi52 = spy_c.rolling(252, min_periods=200).max().reindex(b.index)
    evaluate("广度推力（底部确认）", thrust(b["EMA10"]), o, lo, L)
    evaluate("广度冲洗：站上 200 日线 ≤20%", b["站上200日占比"] <= 0.20, o, lo, L)
    evaluate("窄幅新高：SPY 离 52 周高 2% 内且站上 200 日线 ≤55%（顶部背离）",
             (spy_c.reindex(b.index) >= 0.98 * hi52) & (b["站上200日占比"] <= 0.55), o, lo, L)
    evaluate("对照：健康新高（SPY 离高 2% 内且站上 200 日线 ≥70%）",
             (spy_c.reindex(b.index) >= 0.98 * hi52) & (b["站上200日占比"] >= 0.70), o, lo, L)
    out = ROOT / "data" / "breadth"
    out.mkdir(parents=True, exist_ok=True)
    b.round(4).to_csv(out / "sp500_breadth.csv", encoding="utf-8")
    L += ["判定：两期同向、事件数足够（≥8 次）且验证期粗略 z ≥ 2 才算有效；广度推力历史上本来就少，结论偏保守。",
          "这是“广度判断大盘阶段”的正确用法检验；上一轮“5 日方向增量”为负不影响本项。不构成投资建议。"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
