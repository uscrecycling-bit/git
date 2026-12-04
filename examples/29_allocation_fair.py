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


def run(w: pd.Series, o: pd.Series, c: pd.Series, bill_d: pd.Series, rebalance: str = "signal") -> pd.Series:
    """按真实持仓模拟（ChatGPT 审查后改）：股票部分随价格漂移，不再假设每天免费调回目标仓位。
    rebalance="signal"：只有目标仓位变了，才在次日开盘调到新目标；"monthly"：每月第一个交易日开盘调回目标（固定仓位基准用）。
    成本 = 实际买卖金额 × 0.10%。现金按当天国债利率计息。收益口径：昨收 → 今收。"""
    w = w.reindex(c.index).ffill().fillna(0)
    tgt = w.shift(1).fillna(0)            # 昨天收盘的决定，今天开盘执行
    month_start = pd.Series(c.index.to_period("M"), index=c.index)
    month_start = month_start != month_start.shift(1)
    eq, stock = 1.0, 0.0                  # 总资产、股票市值（以昨收计）
    out = np.empty(len(c))
    C, O, B, T = c.values, o.values, bill_d.reindex(c.index).fillna(0).values, tgt.values
    prev_t = np.nan
    for i in range(len(c)):
        if i == 0 or not np.isfinite(C[i - 1]):
            out[i] = 0.0
            prev_t = T[i]
            continue
        # 1) 昨收 → 今开：股票随隔夜涨跌漂移
        s_open = stock * (O[i] / C[i - 1])
        cash = eq - stock
        eq_open = s_open + cash
        # 2) 开盘按规则调仓
        need = (rebalance == "signal" and T[i] != prev_t) or (rebalance == "monthly" and month_start.iloc[i]) or i == 1
        cost = 0.0
        if need:
            target_val = T[i] * eq_open
            cost = abs(target_val - s_open) * COST
            s_open = target_val
            cash = eq_open - s_open - cost
        prev_t = T[i]
        # 3) 今开 → 今收：股票涨跌、现金计息
        s_close = s_open * (C[i] / O[i])
        cash = cash * (1 + B[i])
        new_eq = s_close + cash
        out[i] = new_eq / eq - 1
        eq, stock = new_eq, s_close
    return pd.Series(out, index=c.index)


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
        return s / 1000 if len(s) and s.iloc[0] > 1e5 else s  # 单位只看第一条，不用全样本统计量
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
    L = ["===== 仓位规则公平复测 v2（持仓漂移、按实际调仓扣 0.10%、空仓拿国债；ChatGPT 审查后修订）=====",
         "基准事先确定：①固定 50% / 75% / 100% SPY（每月调回）；②「发现期平均仓位」的固定 SPY 用于验证期（不再用验证期自己的平均仓位，避免后视）。", ""]
    disc_avg = {name: w.reindex(c.index).ffill().loc["2003-06-01":"2014-12-31"].mean() for name, w in rules.items()}
    for lab, a, b in (("发现期 2003–2014", "2003-06-01", "2014-12-31"), ("验证期 2015 起", "2015-01-01", None)):
        L.append(f"【{lab}】")
        for name, w in rules.items():
            r = run(w, o, c, bill_d).loc[a:b]
            avg = w.reindex(c.index).ffill().loc[a:b].mean()
            L.append(f"  {name:<22} {stats(r)}  平均仓位 {avg:.0%}")
            if b is None:
                same = run(pd.Series(disc_avg[name], index=c.index), o, c, bill_d, "monthly").loc[a:b]
                L.append(f"  {'  ↳ 固定 SPY（发现期平均仓位 ' + format(disc_avg[name], '.0%') + '）':<22} {stats(same)}")
        for fx in (0.5, 0.75, 1.0):
            L.append(f"  {'固定 ' + format(fx, '.0%') + ' SPY（月调）':<22} {stats(run(pd.Series(fx, index=c.index), o, c, bill_d, 'monthly').loc[a:b])}")
        L.append("")
    L += ["已知限制：FRED 用的是现在的数据版本（未用 ALFRED 历史版本），美联储资产负债表很少修订，影响预计很小；",
          "流动性信号晚一周使用（周三数据周四公布），VIX 用当天收盘、次日开盘才执行。"]
    L += ["怎么读：规则要比「同等平均仓位的固定 SPY」夏普更高、回撤更小，才说明择时本身有价值，而不只是仓位低。不构成投资建议。"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
