"""仓位规则的公平复测：收盘出信号、次日开盘执行，按成交额扣单边 0.10%，空仓拿国债；
和"平均仓位相同的固定仓位 SPY"比（同等风险基准），也和固定 75% 比。2015 年起为验证期。不构成投资建议。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab.data import load_fred  # noqa: E402

COST = 0.001


def run(w: pd.Series, o: pd.Series, c: pd.Series, bill_d: pd.Series) -> pd.Series:
    """w = 收盘时决定的目标仓位；次日开盘调到 w。当天收益 = 开盘前用旧仓位（昨收→今开）+ 开盘后用新仓位（今开→今收）。"""
    w = w.reindex(c.index).ffill().fillna(0)
    prev = w.shift(1).fillna(0)          # 今天开盘执行的是昨天收盘的信号
    prev2 = w.shift(2).fillna(0)         # 今天开盘前持有的仓位
    on = o / c.shift(1) - 1
    day = c / o - 1
    r = prev2 * on + prev * day + (1 - prev) * bill_d - (prev - prev2).abs() * COST
    return r.fillna(0)


def stats(r):
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    return f"年化 {eq.iloc[-1] ** (1 / yrs) - 1:+6.1%}  夏普 {r.mean() / r.std() * np.sqrt(252):4.2f}  最大回撤 {(eq / eq.cummax() - 1).min():+6.1%}"


def main():
    px = pm.download_prices(["SPY"], "2002-01-01")
    o, c = px["Open"]["SPY"].dropna(), px["Close"]["SPY"].dropna()
    ma = c.rolling(200, min_periods=150).mean()
    trend = (c > ma).astype(float)

    def b(s):
        s = s.dropna()
        return s / 1000 if s.median() > 1e5 else s
    walcl, tga = b(load_fred("WALCL", "2002-01-01")), b(load_fred("WTREGEN", "2002-01-01"))
    rrp = b(load_fred("RRPONTSYD", "2002-01-01")).resample("W-WED").mean().reindex(walcl.index).fillna(0)
    nl = (walcl - tga.reindex(walcl.index).ffill() - rrp).dropna()
    liq = (nl.diff(13) > 0).astype(float).shift(1)  # 晚一周用
    liq = liq.reindex(c.index, method="ffill")
    vix, v3 = load_fred("VIXCLS", "2002-01-01").reindex(c.index).ffill(), load_fred("VXVCLS", "2002-01-01").reindex(c.index).ffill()
    inv = (vix / v3 > 1).astype(float)
    bill_d = (load_fred("DTB3", "2002-01-01") / 100 / 252).reindex(c.index).ffill().fillna(0)
    n = trend + liq
    rules = {
        "200 日线（0/100）": trend,
        "流动性＋趋势 都满足（0/100）": (n == 2).astype(float),
        "三档 100/60/20": n.map({2: 1.0, 1: 0.6, 0: 0.2}),
        "三档 + VIX 倒挂 −20%": (n.map({2: 1.0, 1: 0.6, 0: 0.2}) - 0.2 * inv).clip(0, 1),
    }
    L = ["===== 仓位规则公平复测（次日开盘执行，单边 0.10% 成本，空仓拿国债）=====", ""]
    for lab, a in (("全期 2003 起", "2003-06-01"), ("验证期 2015 起", "2015-01-01")):
        L.append(f"【{lab}】")
        for name, w in rules.items():
            r = run(w, o, c, bill_d).loc[a:]
            avg = w.reindex(c.index).ffill().loc[a:].mean()
            same = run(pd.Series(avg, index=c.index), o, c, bill_d).loc[a:]
            L.append(f"  {name:<22} {stats(r)}  平均仓位 {avg:.0%}")
            L.append(f"  {'  ↳ 同等平均仓位的固定 SPY':<22} {stats(same)}")
        L.append(f"  {'固定 75% SPY':<22} {stats(run(pd.Series(0.75, index=c.index), o, c, bill_d).loc[a:])}")
        L.append(f"  {'100% SPY':<22} {stats(run(pd.Series(1.0, index=c.index), o, c, bill_d).loc[a:])}")
        L.append("")
    L += ["怎么读：规则要比「同等平均仓位的固定 SPY」夏普更高、回撤更小，才说明择时本身有价值，而不只是仓位低。不构成投资建议。"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
