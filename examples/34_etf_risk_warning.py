"""学习 W3Data/Megapro 公开说明里的一条规则（我们自己的实现，不是对方代码）：
"热门 ETF 按价格表现和资金流向排名；市场上涨或接近高点时，反向 ETF / VIX 类 ETF 进入榜单 = 风险警示。"

我们的实现：
  ETF 池：大盘、行业、主题、债券、黄金，以及反向 ETF（SH、PSQ、DOG、SDS、QID、SQQQ、SPXU）和 VIX 类（VXX、VIXY、UVXY）
  每天排名分 = 0.5×20 日涨幅分位 + 0.5×20 日资金流（Chaikin Money Flow）分位，取前 10 名
  警示：前 10 名里有反向或 VIX 类 ETF，且 SPY 离 52 周高点 3% 以内（或在 50 日线上方 = 上涨中）
检验：警示之后 SPY 20/60 天收益、20 天内跌 ≥5%、60 天内跌 ≥10% 的概率，和任意一天对比（20 天内只算一次）。
发现期到 2017 年，验证期 2018 起。不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import pro_model as pm  # noqa: E402

SPLIT = pd.Timestamp("2018-01-01")
RISK = ["SH", "PSQ", "DOG", "SDS", "QID", "SQQQ", "SPXU", "VXX", "VIXY", "UVXY"]
OTHER = ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLV", "XLY", "XLP", "XLE", "XLI", "XLB", "XLU", "XLRE", "XLC",
         "SMH", "IGV", "XBI", "ITA", "GDX", "KRE", "XHB", "TAN", "ARKK", "TLT", "IEF", "GLD", "SLV", "USO", "EEM", "EFA"]


def main():
    px = pm.download_prices(RISK + OTHER, "2009-06-01")
    h, l, c, v = (px[k] for k in ("High", "Low", "Close", "Volume"))
    r20 = c / c.shift(20) - 1
    mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    cmf = (mfm * v).rolling(20).sum() / v.rolling(20).sum()
    valid = c.notna() & c.shift(60).notna()
    score = 0.5 * r20.where(valid).rank(axis=1, pct=True) + 0.5 * cmf.where(valid).rank(axis=1, pct=True)
    top = score.rank(axis=1, ascending=False) <= 10
    risk_cols = [x for x in RISK if x in top.columns]
    n_risk = top[risk_cols].sum(axis=1)
    spy = c["SPY"].dropna()
    hi = spy.rolling(252, min_periods=200).max()
    near_high = spy >= 0.97 * hi
    rising = spy > spy.rolling(50).mean()
    f = {n: spy.shift(-n) / spy - 1 for n in (20, 60)}
    fut_min = lambda n: spy[::-1].rolling(n, min_periods=1).min()[::-1].shift(-1) / spy - 1  # noqa: E731
    dd20, dd60 = fut_min(20) <= -0.05, fut_min(60) <= -0.10

    def dedupe(sig):
        out, last = [], None
        for i in np.flatnonzero(sig.reindex(spy.index).fillna(False).values):
            if last is None or i - last >= 20:
                out.append(spy.index[i])
                last = i
        return out

    L = ["===== 学习 W3Data：反向 / VIX 类 ETF 进入热门榜 = 风险警示？（SPY，2010 起）=====", "",
         f"最新 {spy.index[-1]:%Y-%m-%d}：热门前 10 里反向/VIX 类 {int(n_risk.iloc[-1])} 只"
         f"（{'、'.join(t for t in risk_cols if top[t].iloc[-1]) or '无'}）；SPY 离 52 周高点 {spy.iloc[-1] / hi.iloc[-1] - 1:+.1%}", ""]
    rules = {"反向/VIX 进前 10（不论大盘）": n_risk >= 1,
             "反向/VIX 进前 10 且 SPY 离高点 3% 内": (n_risk >= 1) & near_high,
             "反向/VIX 进前 10 且 SPY 在 50 日线上方": (n_risk >= 1) & rising,
             "反向/VIX ≥2 只进前 10 且 SPY 离高点 3% 内": (n_risk >= 2) & near_high}
    base = spy.index[spy.index >= pd.Timestamp("2010-06-01")]
    for name, sig in rules.items():
        days = [d for d in dedupe(sig) if d >= pd.Timestamp("2010-06-01")]
        L.append(f"【{name}】共 {len(days)} 次")
        for lab, a, b in (("发现期", None, SPLIT), ("验证期", SPLIT, None)):
            dd = [d for d in days if (a is None or d >= a) and (b is None or d < b)]
            bb = [d for d in base if (a is None or d >= a) and (b is None or d < b)]
            if len(dd) < 3:
                L.append(f"  {lab}：{len(dd)} 次（太少）")
                continue
            L.append(f"  {lab} {len(dd):3d} 次：20天 {f[20].reindex(dd).mean():+.2%}（基准 {f[20].reindex(bb).mean():+.2%}）；"
                     f"60天 {f[60].reindex(dd).mean():+.2%}（基准 {f[60].reindex(bb).mean():+.2%}）；"
                     f"20天内跌≥5% {dd20.reindex(dd).mean():.0%}（基准 {dd20.reindex(bb).mean():.0%}）；"
                     f"60天内跌≥10% {dd60.reindex(dd).mean():.0%}（基准 {dd60.reindex(bb).mean():.0%}）")
        L.append("  最近几次：" + "、".join(f"{d:%Y-%m-%d}" for d in days[-6:]))
        L.append("")
    L += ["怎么读：好的风险警示 = 之后收益低于基准、或大跌概率明显高于基准，并且发现期和验证期都成立。不构成投资建议。"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
