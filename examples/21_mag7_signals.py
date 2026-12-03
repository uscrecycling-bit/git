"""七大科技股专项信号检验：逐笔主力资金（data/flow）+ 期权特征（data/options_feat）+ 新闻情绪。

股票太少，做不了横截面模型，所以按"股票 × 周"合并成面板，检验每个信号对之后 1 周、4 周收益的预测力：
  - 合并 IC（每周横截面 7 只的秩相关，取时间平均和 t 值）
  - 时间序列：信号前 30% vs 后 30% 时，之后平均收益之差（自助法 p 值）
收益用"超额收益"（个股 − QQQ），避免把大盘涨跌当成信号能力。不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MAG7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]


def weekly_close():
    from quant_lab import alpaca_data as ad

    px = {t: ad.daily(t, "2022-01-01")["Close"] for t in MAG7 + ["QQQ"]}
    c = pd.DataFrame(px)
    return c.groupby(c.index.to_period("W")).last()


def flow_feats():
    out = {}
    for t in MAG7:
        p = ROOT / "data" / "flow" / f"{t}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
        w = d.groupby(d.index.to_period("W")).sum(numeric_only=True)
        last = d.groupby(d.index.to_period("W")).last()
        f = pd.DataFrame(index=w.index)
        f["大单净买占比"] = w["大单净买"] / w["成交额"]
        f["特大单净买占比"] = w["特大单净买"] / w["成交额"]
        f["主动净流入占比"] = w["主动净流入"] / w["成交额"]
        f["场外大宗占比"] = w["场外大宗"] / w["成交额"]
        f["大宗价偏离VWAP"] = last["大宗均价"] / last["VWAP"] - 1
        ret = last["收盘"].pct_change()
        f["价涨大单卖"] = ((ret > 0) & (f["大单净买占比"] < 0)).astype(float) - ((ret < 0) & (f["大单净买占比"] > 0)).astype(float)
        out[t] = f
    return out


def opt_feats():
    out = {}
    for t in MAG7:
        p = ROOT / "data" / "options_feat" / f"{t}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()
        d.index = d.index.to_period("W")
        cols = [c for c in ("IV价差", "偏斜", "ATM_IV", "PC_OI", "PC_量", "GEX") if c in d]
        f = d[cols].copy()
        if "ATM_IV" in f:
            f["ATM_IV变化"] = f["ATM_IV"].diff()
        out[t] = f.drop(columns=["ATM_IV"], errors="ignore")
    return out


def news_feats(weeks):
    from quant_lab import news_features as nf

    dates = weeks.to_timestamp(how="end").normalize()
    P = nf.panels(nf.load(), pd.DatetimeIndex(dates), MAG7)
    out = {}
    for t in MAG7:
        f = pd.DataFrame({k: v[t].to_numpy() for k, v in P.items() if t in v}, index=weeks)
        if len(f.columns):
            out[t] = f
    return out


def tt(s):
    s = pd.Series(s).dropna()
    return s.mean() / s.std(ddof=1) * np.sqrt(len(s)) if len(s) > 5 else np.nan


def main():
    wc = weekly_close()
    ex = wc[MAG7].pct_change().sub(wc["QQQ"].pct_change(), axis=0)
    fwd1 = ex.shift(-1)
    fwd4 = sum(ex.shift(-k) for k in range(1, 5))
    groups = {"主力资金（逐笔）": flow_feats(), "期权（ThetaData）": opt_feats(), "新闻情绪": news_feats(wc.index)}
    L = ["===== 七大科技股专项信号检验（超额收益 = 个股 − QQQ） =====", "",
         "  类别          信号            周数   合并IC(1周)   t     合并IC(4周)   t     高30%−低30%(4周)  p值"]
    rng = np.random.default_rng(0)
    for g, fe in groups.items():
        if not fe:
            L.append(f"  {g}：还没有数据")
            continue
        names = sorted(set().union(*[set(f.columns) for f in fe.values()]))
        for n in names:
            P = pd.DataFrame({t: f[n] for t, f in fe.items() if n in f}).reindex(wc.index)
            ok = P.notna().sum(axis=1) >= 4
            ic1 = P[ok].T.corrwith(fwd1[P.columns][ok].T, method="spearman")
            ic4 = P[ok].T.corrwith(fwd4[P.columns][ok].T, method="spearman")
            x, y = P.stack(), fwd4[P.columns].stack()
            j = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
            if len(j) < 30:
                continue
            hi, lo = j["y"][j["x"] >= j["x"].quantile(0.7)], j["y"][j["x"] <= j["x"].quantile(0.3)]
            diff = hi.mean() - lo.mean()
            sims = [rng.choice(j["y"].values, len(hi)).mean() - rng.choice(j["y"].values, len(lo)).mean() for _ in range(2000)]
            p = (np.abs(sims) >= abs(diff)).mean()
            L.append(f"  {g:<12} {n:<14} {ok.sum():4d}   {ic1.mean():+.3f}  {tt(ic1):5.2f}   {ic4.mean():+.3f}  {tt(ic4):5.2f}     {diff:+.2%}        {p:.3f}")
    # ---- 大盘择时：SPY/QQQ 自己的期权情绪能不能预测自己之后 1 周 / 4 周收益 ----
    L += ["", "  ---- 大盘择时（SPY/QQQ 期权情绪 → 自身之后收益；时间序列相关） ----"]
    from quant_lab import alpaca_data as ad
    for t in ("SPY", "QQQ"):
        p = ROOT / "data" / "options_feat" / f"{t}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()
        d.index = d.index.to_period("W")
        c = ad.daily(t, "2022-01-01")["Close"]
        c = c.groupby(c.index.to_period("W")).last()
        r = c.pct_change()
        f1, f4 = r.shift(-1), sum(r.shift(-k) for k in range(1, 5))
        if "ATM_IV" in d:
            d["ATM_IV变化"] = d["ATM_IV"].diff()
        for n in [x for x in ("IV价差", "偏斜", "ATM_IV", "ATM_IV变化", "PC_量") if x in d]:
            j = pd.concat([d[n], f1, f4], axis=1, keys=["x", "f1", "f4"]).dropna()
            if len(j) < 30:
                continue
            c1, c4 = j["x"].corr(j["f1"], method="spearman"), j["x"].corr(j["f4"], method="spearman")
            hi, lo = j["f4"][j["x"] >= j["x"].quantile(0.8)], j["f4"][j["x"] <= j["x"].quantile(0.2)]
            sims = [rng.choice(j["f4"].values, len(hi)).mean() - rng.choice(j["f4"].values, len(lo)).mean() for _ in range(2000)]
            diff = hi.mean() - lo.mean()
            pv = (np.abs(sims) >= abs(diff)).mean()
            L.append(f"  {t} {n:<10} 周数 {len(j)}  相关(1周) {c1:+.3f}  相关(4周) {c4:+.3f}  最高20%−最低20%(4周) {diff:+.2%}  p {pv:.3f}")
    L += ["", "说明：样本只有 7 只股票、几十到一百多周，统计力弱；|t| ≥ 3 或 p < 0.01 才值得认真看。4 周收益有重叠，t 值偏高，需打折。",
          "这是七大科技股的专项检验，不能直接推广到全市场。不构成投资建议。"]
    print("\n".join(L))


if __name__ == "__main__":
    main()
