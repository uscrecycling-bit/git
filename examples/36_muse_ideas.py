"""Muse 登记的想法（按 shared/待检验.md 文末专节的精确规则）：
  #2  MartinLuk A（回调）/ B（紧凑突破）：事件研究，之后 5/21/63 日相对同池等权超额（次日收盘起算，扣 0.2% 往返）
  #53 同上＋SPY>200 日线过滤：交易模拟（次日开盘买、止损信号日低、跌破 21EMA 次日开盘卖或满 60 天）
  #54 杠铃法：90% 现金（国债利率，代替 SGOV）＋10% 等权 60 日动量前 5，月度再平衡，月内跌超 20% 剔除
  #55 金字塔买入：60 日新高突破，1/3 建仓，每再涨 5% 加 1/3（共 3 笔），跌破 21EMA 全卖；止损 = 最后一笔 −8% 与突破位取高
  #56 懒人波段：SPY 周线站上 10 周线且周 RSI>50 持有，跌破离场转现金，止损 −7%
统一口径：S&P 500 当时成分股、收盘出信号、次日开盘成交、单边 0.10%；发现期 / 验证期分开。不构成投资建议。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab import scanners as sc  # noqa: E402
from quant_lab.data import load_fred  # noqa: E402

COST = 0.001
SPLIT = pd.Timestamp("2021-01-01")


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def tstat(x):
    x = pd.Series(x).dropna()
    return x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 and x.std() > 0 else np.nan


def avwap_from_60d_low(h, l, c, v):
    tp = ((h + l + c) / 3).values
    vv = v.fillna(0).values
    L_ = l.values
    T, N = tp.shape
    out = np.full((T, N), np.nan)
    pv = np.nancumsum(np.nan_to_num(tp) * vv, axis=0)
    cv = np.nancumsum(vv, axis=0)
    for j in range(N):
        col = L_[:, j]
        if np.isnan(col).all() or T < 60:
            continue
        w = sliding_window_view(np.where(np.isnan(col), np.inf, col), 60)  # (T-59, 60)
        arg = w.argmin(axis=1)
        t_idx = np.arange(59, T)
        a = t_idx - 59 + arg
        num = pv[t_idx, j] - np.where(a > 0, pv[a - 1, j], 0)
        den = cv[t_idx, j] - np.where(a > 0, cv[a - 1, j], 0)
        out[t_idx, j] = np.where(den > 0, num / den, np.nan)
    return pd.DataFrame(out, index=c.index, columns=c.columns)


def perf(r, freq=252):
    r = r.dropna()
    if len(r) < 20:
        return "样本不足"
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (freq / len(r)) - 1
    sh = r.mean() / r.std() * np.sqrt(freq) if r.std() > 0 else np.nan
    return f"年化 {cagr:+6.1%}  夏普 {sh:4.2f}  最大回撤 {(eq / eq.cummax() - 1).min():+6.1%}"


def main():
    he = load("he", "18_honest_eval.py")
    e30 = load("e30", "30_fair_stock_and_exits.py")
    members = he.load_members()
    uni = sorted(set().union(*members["set"]))
    px = pm.download_prices(uni + ["SPY"], "2012-01-01")
    o, h, l, c, v = (px[k].drop(columns=["SPY"], errors="ignore") for k in ("Open", "High", "Low", "Close", "Volume"))
    spy_o, spy_c = px["Open"]["SPY"], px["Close"]["SPY"]
    idx = c.index
    pos = members.index.searchsorted(idx, side="right") - 1
    sets, cache, rows = members["set"].tolist(), {}, []
    for p_ in pos:
        if p_ not in cache:
            cache[p_] = np.array([x in sets[p_] for x in c.columns]) if p_ >= 0 else np.zeros(len(c.columns), bool)
        rows.append(cache[p_])
    mem = pd.DataFrame(np.vstack(rows), index=idx, columns=c.columns)
    bill = (load_fred("DTB3", "2011-01-01") / 100).reindex(idx).ffill().fillna(0)
    L = ["===== Muse 登记的想法 #2 / #53–#56 =====", ""]

    # ---------------- #2 / #53 MartinLuk A/B ----------------
    e9, e21, e50 = sc.ema(c, 9), sc.ema(c, 21), sc.ema(c, 50)
    rs60 = (c / c.shift(60) - 1).sub(spy_c / spy_c.shift(60) - 1, axis=0)
    adr = (h / l - 1).rolling(20, min_periods=15).mean()
    dvol = (c * v).rolling(20, min_periods=15).mean()
    filt = (e9 > e21) & (e21 > e50) & (c > e50) & (rs60 > 0) & (adr > 0.03) & (dvol > 1e7) & mem
    av = avwap_from_60d_low(h, l, c, v)
    touch = pd.DataFrame(False, index=idx, columns=c.columns)
    for lvl in (e9, e21, av):
        touch |= (l <= lvl * 1.015) & (l >= lvl * 0.985)
    a_sig = touch.rolling(3, min_periods=1).max().astype(bool) & (c > e9)
    rng = h - l
    inside = (h.shift(1) <= h.shift(2)) & (l.shift(1) >= l.shift(2))
    nr7 = rng.shift(1) <= rng.shift(1).rolling(7).min()
    b_sig = (inside | nr7) & (c > h.shift(1))
    variants = {"A 回调": a_sig & filt, "B 紧凑突破": b_sig & filt, "A+B 合并": (a_sig | b_sig) & filt,
                "A+B 裸信号（去掉共同过滤）": (a_sig | b_sig) & mem}
    ew = c.where(mem).pct_change().mean(axis=1)
    L.append("#2 MartinLuk A/B：事件研究（相对同池等权超额，次日收盘起算，扣 0.2% 往返；按月聚类算 t）")
    for name, sig in variants.items():
        sig = sig.loc["2016-03-01":].reindex(idx).fillna(False)
        parts = []
        for hzn in (5, 21, 63):
            fwd = c.shift(-(1 + hzn)) / c.shift(-1) - 1
            mkt = (1 + ew).rolling(hzn).apply(np.prod, raw=True).shift(-(1 + hzn)) - 1
            ex = fwd.sub(mkt, axis=0).where(sig) - 0.002
            s = ex.stack()
            if s.empty:
                continue
            d_ = s.index.get_level_values(0)
            m = s.groupby(d_.to_period("M")).mean()
            m1, m2 = m[m.index < SPLIT.to_period("M")], m[m.index >= SPLIT.to_period("M")]
            parts.append(f"{hzn}日 发现 {s[d_ < SPLIT].mean():+.2%}（t {tstat(m1):+.1f}）/ 验证 {s[d_ >= SPLIT].mean():+.2%}（t {tstat(m2):+.1f}）")
        L.append(f"  {name:<18} 信号 {int(sig.values.sum())} 个：" + "；".join(parts))
    L.append("")
    spy_up = (spy_c > spy_c.rolling(200, min_periods=150).mean()).reindex(idx).fillna(False)
    arrays = (o.values, h.values, l.values, c.values, e9.values, e21.values, c.rolling(50).mean().values, np.zeros_like(c.values))
    L.append("#53 环境过滤版：交易模拟（次日开盘买、止损信号日低、跌破 21EMA 次日开盘卖或满 60 天；R = 止损距离）")
    for name in ("A 回调", "B 紧凑突破", "A+B 合并"):
        for flt, lab in ((True, "＋SPY>200 日线"), (False, "无过滤")):
            sig = variants[name].loc["2016-03-01":].reindex(idx).fillna(False)
            if flt:
                sig = sig & spy_up.values[:, None]
            ti, ji = np.nonzero(sig.values)
            res = []
            for t, j in zip(ti, ji):
                r = e30.sim_exit(*arrays[:4], arrays[4], arrays[5], arrays[6], arrays[7], t, j, l.values[t, j], "ema21", max_hold=60)
                if r is not None:
                    res.append((idx[t], r))
            d = pd.DataFrame(res, columns=["日期", "R"])
            if d.empty:
                continue
            out = []
            for plab, msk in (("发现", d["日期"] < SPLIT), ("验证", d["日期"] >= SPLIT)):
                x = d[msk]
                mm = x.groupby(x["日期"].dt.to_period("M"))["R"].mean()
                out.append(f"{plab} {len(x)} 笔 胜率 {(x['R'] > 0).mean():.0%} 期望 {x['R'].mean():+.2f}R（t {tstat(mm):+.1f}）")
            L.append(f"  {name:<8}{lab:<12} " + "；".join(out))
    L.append("")

    # ---------------- #54 杠铃 ----------------
    ret = o.pct_change()  # 开盘到开盘：信号次日开盘执行
    me = pd.DatetimeIndex(pd.Series(idx, index=idx).groupby(idx.to_period("M")).last().values)
    w = pd.DataFrame(0.0, index=idx, columns=c.columns)
    entry_px = {}
    r60 = c / c.shift(60) - 1
    cur = []
    for i, d in enumerate(idx[:-1]):
        nd = idx[i + 1]
        if d in me and d >= pd.Timestamp("2013-01-01"):
            cand = r60.loc[d].where(mem.loc[d]).dropna()
            cur = list(cand.nlargest(5).index)
            entry_px = {t: o.at[nd, t] for t in cur}
        cur = [t for t in cur if not (np.isfinite(c.at[d, t]) and c.at[d, t] < 0.8 * entry_px.get(t, np.inf))]
        for t in cur:
            w.at[nd, t] = 0.10 / 5
    w = w.loc["2013-01-02":]
    stock_r = (w * ret.loc[w.index]).sum(axis=1)
    cash = 1 - w.sum(axis=1)
    bar = stock_r + cash * bill.reindex(w.index).fillna(0) / 252 - w.diff().abs().sum(axis=1) * COST
    spy_r = spy_o.pct_change().reindex(w.index)
    static = 0.10 * spy_r + 0.90 * bill.reindex(w.index) / 252
    L.append("#54 杠铃法（90% 国债利率现金 ＋ 10% 60 日动量前 5，月度再平衡，开盘到开盘、扣成本）")
    for lab, a, b in (("发现期 2013–2020", None, SPLIT), ("验证期 2021 起", SPLIT, None)):
        L.append(f"  【{lab}】杠铃 {perf(bar.loc[a:b])}")
        L.append(f"  {'':<14}同等仓位基准（10% SPY＋90% 现金）{perf(static.loc[a:b])}")
        L.append(f"  {'':<14}SPY 买入持有 {perf(spy_r.loc[a:b])}")
    L.append("")

    # ---------------- #55 金字塔 ----------------
    hi60 = h.rolling(60).max().shift(1)
    brk = ((c > hi60) & mem).loc["2016-03-01":].reindex(idx).fillna(False).values
    O, H, Lw, C, E21 = o.values, h.values, l.values, c.values, e21.values
    HI = hi60.values
    pyr, one = [], []
    ti, ji = np.nonzero(brk)
    last_exit = {}
    for t, j in zip(ti, ji):
        if t + 1 >= len(idx) or last_exit.get(j, -1) >= t:
            continue
        p1 = O[t + 1, j]
        if not np.isfinite(p1):
            continue
        for mode in ("pyr", "one"):
            lots = [(p1, 1 / 3)] if mode == "pyr" else [(p1, 1.0)]
            stop = max(HI[t, j], p1 * 0.92)
            exit_px, k = None, t + 1
            while k < len(idx) and k < t + 250:
                if Lw[k, j] <= stop:
                    exit_px = min(O[k, j], stop) if k > t + 1 else stop
                    break
                if mode == "pyr" and len(lots) < 3 and H[k, j] >= lots[-1][0] * 1.05:
                    add = lots[-1][0] * 1.05
                    lots.append((add, 1 / 3))
                    stop = max(HI[t, j], add * 0.92)
                if C[k, j] < E21[k, j] and k + 1 < len(idx):
                    exit_px = O[k + 1, j]
                    k += 1
                    break
                k += 1
            if exit_px is None or not np.isfinite(exit_px):
                continue
            pnl = sum(sz * (exit_px - p - COST * (p + exit_px)) / p for p, sz in lots)
            invested = sum(sz for _, sz in lots)
            (pyr if mode == "pyr" else one).append((idx[t], pnl, invested))
            if mode == "one":
                last_exit[j] = k
    L.append("#55 金字塔买入 vs 同信号一次性全仓（60 日新高突破，S&P 当时成分；收益按计划满仓的比例计）")
    for lab, data in (("金字塔（1/3×3）", pyr), ("一次性全仓", one)):
        d = pd.DataFrame(data, columns=["日期", "收益", "投入"])
        out = []
        for plab, msk in (("发现", d["日期"] < SPLIT), ("验证", d["日期"] >= SPLIT)):
            x = d[msk]
            out.append(f"{plab} {len(x)} 笔 每笔 {x['收益'].mean():+.2%}（胜率 {(x['收益'] > 0).mean():.0%}，平均投入 {x['投入'].mean():.0%}，"
                       f"每 1 元投入 {x['收益'].sum() / x['投入'].sum():+.2%}）")
        L.append(f"  {lab:<12} " + "；".join(out))
    L.append("")

    # ---------------- #56 懒人波段 ----------------
    sp = pm.download_prices(["SPY"], "2002-01-01")
    so, sh_, slo, scl = (sp[k]["SPY"].dropna() for k in ("Open", "High", "Low", "Close"))
    wk_c = scl.resample("W-FRI").last()
    wk_o = so.resample("W-FRI").first()
    wk_l = slo.resample("W-FRI").min()
    ma10 = wk_c.rolling(10).mean()
    d_ = wk_c.diff()
    up, dn = d_.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-d_.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    wrsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    bw = (load_fred("DTB3", "2002-01-01") / 100).resample("W-FRI").last().ffill().reindex(wk_c.index).ffill().fillna(0) / 52
    pos_, entry, rets, expo = 0, np.nan, [], []
    wk = wk_c.index
    for i in range(1, len(wk)):
        prev = wk[i - 1]
        r = 0.0
        if pos_ == 1:
            stop = entry * 0.93
            if wk_l.iloc[i] <= stop:
                r = min(wk_o.iloc[i], stop) / wk_c.iloc[i - 1] - 1 - COST
                pos_ = 0
            elif wk_c.iloc[i - 1] < ma10.iloc[i - 1]:
                r = wk_o.iloc[i] / wk_c.iloc[i - 1] - 1 - COST
                pos_ = 0
            else:
                r = wk_c.iloc[i] / wk_c.iloc[i - 1] - 1
        else:
            r = bw.iloc[i]
            if wk_c.iloc[i - 1] > ma10.iloc[i - 1] and wrsi.iloc[i - 1] > 50:
                entry = wk_o.iloc[i]
                r = wk_c.iloc[i] / entry - 1 - COST
                pos_ = 1
        rets.append((wk[i], r, pos_))
    lz = pd.DataFrame(rets, columns=["d", "r", "pos"]).set_index("d").loc["2003-06-01":]
    bh = wk_c.pct_change().reindex(lz.index)
    L.append("#56 懒人波段（SPY 周线 10 周线＋RSI>50，止损 −7%，空仓拿国债）")
    for lab, a, b in (("发现期 2003–2014", None, pd.Timestamp("2015-01-01")), ("验证期 2015 起", pd.Timestamp("2015-01-01"), None)):
        x = lz.loc[a:b]
        avg = x["pos"].mean()
        same = avg * bh.loc[a:b] + (1 - avg) * bw.reindex(x.index)
        L.append(f"  【{lab}】懒人波段 {perf(x['r'], 52)}  持仓时间 {avg:.0%}  换仓 {int((x['pos'].diff().abs() > 0).sum())} 次")
        L.append(f"  {'':<14}同等平均仓位固定 SPY {perf(same, 52)}")
        L.append(f"  {'':<14}SPY 买入持有 {perf(bh.loc[a:b], 52)}")
    L += ["", "怎么读：按统一训练方案第四节——两段同向、和公平基准比、验证期显著才算有效。不构成投资建议。"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
