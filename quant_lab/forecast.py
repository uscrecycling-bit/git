"""大盘预测模型：给出“概率”而不是口头判断，并且公开它的历史成绩。

预测目标（信号日收盘后计算，从下一个开盘起算）
  上涨20   未来 20 个交易日 SPY 开盘到开盘收益 > 0 的概率
  大跌20   未来 20 个交易日内最低价比入场价低 5% 以上的概率
  波动20   未来 20 个交易日的实际年化波动率（用于定仓位、期权）
特征（全部只用当天收盘时已公开的数据；周频宏观按公布时间对齐）
  趋势：相对 50/200 日线、5/20/60 日收益、20 日实际波动
  恐慌：VIX 水平、一年分位、VIX/VIX3M 期限、VIX 5 日变化
  信用与利率：高收益债利差及 20 日变化、10 年−2 年
  流动性：净流动性 13 周变化（周四公布）
  仓位：CFTC 杠杆基金净占比 3 年分位（周五公布）
  共振：看多 / 风险信号个数（quant_lab/resonance）
模型：标准化逻辑回归（稳健、不易过拟合）；前推训练，训练标签必须在预测日之前已经到期（隔离 21 天）。
不构成投资建议。"""
from __future__ import annotations

import numpy as np
import pandas as pd

H = 20
DD = -0.05


def _pct(s: pd.Series, n=252, mp=200):
    return s.rolling(n, min_periods=mp).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)


def _avail(s: pd.Series, avail_index, idx):
    """可用日当天收盘后才知道 → 从下一个交易日生效。"""
    x = pd.Series(np.asarray(s), index=pd.DatetimeIndex(avail_index)).sort_index()
    x = x[~x.index.duplicated(keep="last")].dropna()
    pos = idx.searchsorted(x.index, side="right")
    out = pd.Series(np.nan, index=idx)
    for p, v in zip(pos, x.values):
        if p < len(idx):
            out.iloc[p] = v
    return out.ffill()


def features(spy: pd.DataFrame, vix: pd.Series, vix3m: pd.Series | None = None, hy: pd.Series | None = None,
             curve: pd.Series | None = None, net_liq: pd.Series | None = None, cot: pd.DataFrame | None = None,
             res: pd.DataFrame | None = None) -> pd.DataFrame:
    c = spy["Close"]
    idx = c.index
    r = np.log(c).diff()
    f = pd.DataFrame(index=idx)
    f["相对200日"] = c / c.rolling(200, min_periods=150).mean() - 1
    f["相对50日"] = c / c.rolling(50).mean() - 1
    for n in (5, 20, 60):
        f[f"过去收益{n}"] = c.pct_change(n)
    f["过去波动20"] = r.rolling(20).std() * np.sqrt(252)
    v = vix.reindex(idx).ffill()
    f["VIX"] = v
    f["VIX分位"] = _pct(v)
    f["VIX变化5"] = v / v.shift(5) - 1
    if vix3m is not None:
        f["期限比"] = v / vix3m.reindex(idx).ffill()
    if hy is not None:
        h = _avail(hy, hy.index, idx)  # FRED 次日公布
        f["信用利差"] = h
        f["利差变化20"] = h - h.shift(20)
    if curve is not None:
        f["10减2"] = _avail(curve, curve.index, idx)
    if net_liq is not None:
        ch = net_liq - net_liq.shift(13)
        f["流动性13周"] = _avail(ch / net_liq.shift(13), net_liq.index + pd.Timedelta(days=1), idx)
    if cot is not None and "杠杆基金净占比" in cot:
        pr = _pct(cot["杠杆基金净占比"], 156, 52)
        av = cot["可用日_推算"] if "可用日_推算" in cot else cot["可用日"]
        ok = av.notna() & pr.notna()
        f["期货分位"] = _avail(pr[ok], av[ok], idx)
    if res is not None:
        f["看多共振"] = res["看多共振"].reindex(idx)
        f["风险共振"] = res["风险共振"].reindex(idx)
    return f


def labels(spy: pd.DataFrame) -> pd.DataFrame:
    o, lo = spy["Open"], spy["Low"] if "Low" in spy else spy["Close"]
    entry = o.shift(-1)
    out = pd.DataFrame(index=spy.index)
    out["上涨20"] = (o.shift(-(H + 1)) / entry - 1 > 0).astype(float).where(o.shift(-(H + 1)).notna())
    fut_low = lo[::-1].rolling(H, min_periods=H).min()[::-1].shift(-1)  # t+1 … t+H 的最低价
    out["大跌20"] = (fut_low / entry - 1 <= DD).astype(float).where(fut_low.notna() & entry.notna())
    r = np.log(spy["Close"]).diff()
    out["波动20"] = r[::-1].rolling(H, min_periods=H).std()[::-1].shift(-1) * np.sqrt(252)
    out["收益20"] = o.shift(-(H + 1)) / entry - 1
    return out


def _fit_predict(Xtr, ytr, Xte, kind):
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "prob":
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1], m
    m = make_pipeline(StandardScaler(), LinearRegression())
    m.fit(Xtr, np.log(ytr))
    return np.exp(m.predict(Xte)), m


def walk_forward(f: pd.DataFrame, y: pd.DataFrame, start="2012-01-01", step="QS", min_train=750):
    """每季度重训一次；训练集只用标签结束日 < 重训日 的样本（标签跨 21 个交易日，额外留 21 天隔离）。"""
    cols = [c for c in f.columns if f[c].notna().mean() > 0.5]
    data = f[cols].join(y)
    preds = []
    dates = f.index
    for t0 in pd.date_range(start, dates[-1], freq=step):
        t1 = t0 + pd.tseries.frequencies.to_offset(step)
        te = data.loc[t0:t1 - pd.Timedelta(days=1)].dropna(subset=cols)
        if te.empty:
            continue
        i0 = dates.searchsorted(t0)
        cut = dates[max(0, i0 - (H + 1) - 21)]
        tr = data.loc[:cut].dropna()
        if len(tr) < min_train:
            continue
        row = pd.DataFrame(index=te.index)
        for tgt, kind in (("上涨20", "prob"), ("大跌20", "prob"), ("波动20", "reg")):
            p, _ = _fit_predict(tr[cols].values, tr[tgt].values, te[cols].values, kind)
            row[f"预测{tgt}"] = p
            row[f"基准{tgt}"] = tr[tgt].mean() if kind == "prob" else float(tr["波动20"].mean())
        preds.append(row)
    return pd.concat(preds).join(y), cols


def brier(p, y):
    """统一到 AQMRE（`quant_lab.mre.brier`，同样剔除 NaN）；保留旧接口和参数顺序。"""
    from quant_lab.mre.probability import brier as _brier
    return _brier(y, p)


def auc(p, y):
    p, y = np.asarray(p), np.asarray(y)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return np.nan
    ranks = pd.Series(np.r_[pos, neg]).rank().values
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
