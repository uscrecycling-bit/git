"""传奇投资人方法检验（用我们自己的数据和严格口径）：
A 海龟交易（Dennis / Eckhardt）：55 日突破进场、20 日低点或 2N 止损出场、每笔风险 1% 按 N 定仓位，只做多
B 趋势过滤（Faber 10 个月线 / 200 日线）：价格在长期均线上方才持有，否则空仓
C 神奇公式（Greenblatt）：盈利收益率 + 资本回报（毛利/资产代理）排名，历史成分股，月度调仓
D CAN SLIM 代理（O'Neil）：最近财报超预期（SUE 高）+ 接近 52 周新高 + 大盘在 200 日线上方
只有 2021 起的验证期（C、D）或全期样本外（A、B 无参数优化）才算数。不构成投资建议。
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from quant_lab import pro_model as pm  # noqa: E402

TICKERS = ["SPY", "QQQ", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]


def stats(eq: pd.Series, freq=252):
    r = eq.pct_change().dropna()
    yrs = len(r) / freq
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1 if yrs > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    sh = r.mean() / r.std() * np.sqrt(freq) if r.std() > 0 else np.nan
    return cagr, dd, sh


def turtle(df: pd.DataFrame, entry=55, exit_=20, risk=0.01, stop_n=2.0):
    h, l_, c, o = df["High"], df["Low"], df["Close"], df["Open"]
    tr = pd.concat([h - l_, (h - c.shift()).abs(), (l_ - c.shift()).abs()], axis=1).max(axis=1)
    N = tr.ewm(alpha=1 / 20, adjust=False).mean()
    hi, lo = h.shift(1).rolling(entry).max(), l_.shift(1).rolling(exit_).min()
    cash, sh, stop, entry_px = 1.0, 0.0, np.nan, np.nan
    eq, trades = [], []
    for i in range(len(df)):
        px = c.iloc[i]
        if sh > 0:
            ex = None
            if l_.iloc[i] <= stop:
                ex = min(o.iloc[i], stop)
            elif l_.iloc[i] <= lo.iloc[i]:
                ex = min(o.iloc[i], lo.iloc[i])
            if ex is not None:
                cash += sh * ex
                trades.append(ex / entry_px - 1)
                sh = 0.0
        elif i > entry and h.iloc[i] > hi.iloc[i] and np.isfinite(N.iloc[i - 1]) and N.iloc[i - 1] > 0:
            ep = max(o.iloc[i], hi.iloc[i])
            equity = cash
            n_sh = min(risk * equity / (stop_n * N.iloc[i - 1]), equity / ep)
            sh, cash, entry_px, stop = n_sh, cash - n_sh * ep, ep, ep - stop_n * N.iloc[i - 1]
        eq.append(cash + sh * px)
    eq = pd.Series(eq, index=df.index)
    t = pd.Series(trades)
    return eq, t


def part_ab(L):
    px = pm.download_prices(TICKERS, "2005-01-01")
    L += ["A. 海龟交易（55 日突破、20 日低点或 2N 止损、每笔风险 1%、只做多）对比买入持有",
          "  代码    期间          海龟年化  海龟回撤  海龟夏普  交易数  胜率   平均赚/平均亏   |  持有年化  持有回撤  持有夏普"]
    for t in TICKERS:
        if t not in px["Close"]:
            continue
        df = pd.DataFrame({k: px[k][t] for k in ("Open", "High", "Low", "Close")}).dropna()
        if len(df) < 300:
            continue
        eq, tr = turtle(df)
        a, b = stats(eq), stats(df["Close"])
        win = (tr > 0).mean() if len(tr) else np.nan
        pf = tr[tr > 0].mean() / -tr[tr < 0].mean() if (tr < 0).any() and (tr > 0).any() else np.nan
        L.append(f"  {t:<6} {df.index[0]:%Y}–{df.index[-1]:%Y}    {a[0]:+7.1%}   {a[1]:7.1%}   {a[2]:5.2f}   {len(tr):4d}  {win:5.0%}   {pf:5.2f}          |  {b[0]:+7.1%}   {b[1]:7.1%}   {b[2]:5.2f}")
    L += ["  说明：每笔只拿 1% 风险，仓位常常很小，所以年化低于满仓持有是正常的；关键看回撤和夏普。", ""]

    L += ["B. 趋势过滤：价格在长期均线上方才持有，否则空仓（现金按 0 收益，偏保守）",
          "  代码  规则           年化     回撤     夏普   持仓时间  |  持有年化  持有回撤  持有夏普"]
    for t in ("SPY", "QQQ"):
        c = px["Close"][t].dropna()
        for name, sig in (("200 日线", c > c.rolling(200).mean()),
                          ("10 个月线", (c.resample("ME").last() > c.resample("ME").last().rolling(10).mean()).reindex(c.index, method="ffill"))):
            pos = sig.shift(1).fillna(False).astype(float)
            eq = (1 + c.pct_change().fillna(0) * pos).cumprod()
            a, b = stats(eq), stats(c)
            L.append(f"  {t:<5} {name:<10}  {a[0]:+7.1%}  {a[1]:7.1%}  {a[2]:5.2f}   {pos.mean():6.0%}   |  {b[0]:+7.1%}   {b[1]:7.1%}   {b[2]:5.2f}")
    L += [""]


def part_cd(L):
    he = importlib.import_module("18_honest_eval")
    v2 = importlib.import_module("15_ml_v2")
    ff = importlib.import_module("19_fundamental_factors")
    members = he.load_members()
    extra, mask = (), None
    if members is not None:
        since = members[members.index >= v2.START]
        extra = sorted(set().union(*since["set"]))
        mask = he.make_mask(members)
    B = v2.build(extra_tickers=extra, member_mask=mask)
    rebal, fwd, elig, cols, sec, close = (B[k] for k in ("rebal", "fwd", "elig", "cols", "sec", "close"))
    el = elig.reindex(rebal).fillna(False)
    res, spy_fwd = he.residual_fwd(B)
    _, P = ff.fundamental_panels(B)

    def evalscore(name, score):
        ic = pm.monthly_ic(score, fwd.where(el.reindex(fwd.index)))
        ls, hedged, b, lb = he.long_short(score, fwd, el, spy_fwd)
        lines = []
        he.summarize(name, ls, hedged, ic, pm.monthly_ic(score, res), b, lb, lines)
        L.extend(lines)

    L.append("C. 神奇公式（Greenblatt）：盈利收益率 + 资本回报（毛利/资产）行业内排名之和")
    ey = pm.sector_neutral_z(pm.winsorize(P["盈利收益率"].where(el)), sec)
    roc = pm.sector_neutral_z(pm.winsorize(P["盈利能力"].where(el)), sec)
    mf = (ey.rank(axis=1, pct=True) + roc.rank(axis=1, pct=True)).where(ey.notna() & roc.notna())
    evalscore("神奇公式", mf)
    L.append("")

    L.append("D. CAN SLIM 代理（O'Neil）：SUE 前 30% + 距 52 周高点 10% 以内 + SPY 在 200 日线上方 → 买入等权，下月对比全体")
    sue = P["SUE"].where(el)
    hi52 = (close / close.rolling(252, min_periods=200).max()).reindex(rebal)
    spy = B["spy"]
    mkt = (spy > spy.rolling(200).mean()).reindex(rebal, method="ffill")
    rows = []
    for d in rebal:
        if d not in fwd.index:
            continue
        s, h = sue.loc[d], hi52.loc[d]
        ok = s.notna() & h.notna() & el.loc[d]
        if ok.sum() < 50:
            continue
        pick = ok & (s >= s[ok].quantile(0.7)) & (h >= 0.9)
        r = fwd.loc[d]
        if pick.sum() >= 3:
            rows.append({"date": d, "n": int(pick.sum()), "组合": r[pick].mean(), "全体": r[ok].mean(), "大盘向上": bool(mkt.loc[d])})
    R = pd.DataFrame(rows).set_index("date")
    for label, sl in (("2013–2020（发现期）", R.index < "2021-01-01"), ("2021 起（验证期）", R.index >= "2021-01-01")):
        base = R[sl]
        for cond, x in (("不看大盘", base), ("只在大盘向上时", base[base["大盘向上"]])):
            if len(x) < 6:
                continue
            ex = x["组合"] - x["全体"]
            L.append(f"  {label} {cond:<10} 月数 {len(x):3d}  平均持股 {x['n'].mean():4.0f}  月均超额 {ex.mean():+.2%}  t {he.tt(ex):5.2f}  跑赢月份 {(ex > 0).mean():.0%}  {'✅ 过 t≥3' if he.tt(ex) >= 3 else '✗'}")
    L.append("")


def main():
    L = ["===== 传奇投资人方法检验 =====", ""]
    part_ab(L)
    if os.getenv("SEC_USER_AGENT"):
        try:
            part_cd(L)
        except Exception as e:  # noqa: BLE001
            L.append(f"C/D 失败：{e}")
    else:
        L.append("C/D 需要 SEC_USER_AGENT，跳过")
    L += ["怎么读：A、B 没有调参数，全期都可看作样本外；C、D 只看 2021 起验证期。不构成投资建议。"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
