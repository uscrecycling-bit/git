"""简单基准模型（AQMRE 门 1，2026-12-07）。复杂模型（HMM、LightGBM…）在验证期必须同时胜过这里的
等权合成与 Ridge 基准才收。全部只用当时已经“成熟”的标签——没有未来信息。

记号：信号在 t 日收盘算出；标签 y_s 描述 s 之后 h 个交易日（t+1 开盘起算）的结果，到 s+h 日收盘才知道。
所以在 t 日能用来训练 / 统计的标签只有 s ≤ t − h 的那些。

1. 等权合成：每个因子每日横截面百分位秩 R_{k,t,i} ∈ (0,1]（方向 sign_k = −1 时用 −x 排序），
   合成分 = (1/K_{t,i}) Σ_k R_{k,t,i}，K_{t,i} 为该股票当天有值的因子数。
2. 历史概率：p_t = 平均{ y_s : s ≤ t − h }（扩张窗口；给 window 时只取最近 window 个已成熟标签）。
3. 滚动 Logistic / Ridge（前推）：在每个重估日 t，用 { (x_s, y_s) : s ≤ t − h } 训练
   （特征先按训练样本标准化：z = (x − μ_train)/σ_train），之后到下一个重估日之前都用这个模型预测。
   Logistic：min_w  Σ log(1+e^{−ỹ wᵀz}) + ‖w‖²/(2C)（sklearn LogisticRegression，L2）；
   Ridge：min_w  ‖y − Zw − b‖² + α‖w‖²。
   输入可以是单一时间序列（索引 = 日期），也可以是面板（MultiIndex 第 0 层 = 日期）。
4. compare：概率预测给 Brier、对数损失、Brier 技能分（相对于样本内常数基准率）；收益预测给每日 Spearman IC
   的均值、ICIR、NW-t（单序列时为整体 Spearman 与方向命中率）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from quant_lab.mre.probability import brier, brier_skill, log_loss
from quant_lab.mre.timeseries import newey_west


def equal_weight_composite(factors: dict, signs: dict | None = None) -> pd.DataFrame:
    """factors = {名称: 宽表(日期×股票)}；signs = {名称: +1/−1}，默认 +1。"""
    if not factors:
        raise ValueError("need at least one factor")
    signs = signs or {}
    ranks = [(f * signs.get(k, 1)).rank(axis=1, pct=True) for k, f in factors.items()]
    idx = ranks[0].index
    cols = ranks[0].columns
    for r in ranks[1:]:
        idx, cols = idx.union(r.index), cols.union(r.columns)
    ranks = [r.reindex(index=idx, columns=cols) for r in ranks]
    total = sum(r.fillna(0) for r in ranks)
    count = sum(r.notna().astype(int) for r in ranks)
    return total / count.replace(0, np.nan)


def historical_probability(y: pd.Series, horizon: int, window: int | None = None, min_periods: int = 20) -> pd.Series:
    """只用已成熟标签的基准率。y 为 0/1（NaN 不计）。"""
    if horizon < 1:
        raise ValueError("horizon must be ≥ 1")
    known = pd.Series(y, dtype=float).shift(horizon)
    roll = known.expanding(min_periods=min_periods) if window is None else known.rolling(window, min_periods=min_periods)
    return roll.mean().rename("历史概率")


def _dates(index: pd.Index) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(index.get_level_values(0) if isinstance(index, pd.MultiIndex) else index)


def walk_forward(X: pd.DataFrame, y: pd.Series, model: str = "ridge", *, horizon: int, min_train: int = 252,
                 refit_every: int = 21, alpha: float = 1.0, C: float = 1.0) -> pd.Series:
    """前推预测。min_train / refit_every 按“日期个数”计。logistic 返回上涨概率，ridge 返回预测值。"""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if model not in ("ridge", "logistic"):
        raise ValueError("model must be ridge or logistic")
    if horizon < 1:
        raise ValueError("horizon must be ≥ 1")
    X = X.astype(float)
    y = pd.Series(y, dtype=float).reindex(X.index)
    d = _dates(X.index)
    days = pd.DatetimeIndex(np.unique(d))
    pos = days.searchsorted(d)                       # 每行所在日期的序号
    ok_x = np.isfinite(X.to_numpy()).all(axis=1)
    ok = ok_x & np.isfinite(y.to_numpy())
    out = np.full(len(X), np.nan)
    fitted, start = None, None
    for k in range(len(days)):
        cut = k - horizon                            # 可用标签：日期序号 ≤ k − h
        if cut + 1 < min_train:
            continue
        if start is None or (k - start) % refit_every == 0:
            train = ok & (pos <= cut)
            yt = y.to_numpy()[train]
            if train.sum() < 2 or (model == "logistic" and len(np.unique(yt)) < 2):
                continue
            est = Ridge(alpha=alpha) if model == "ridge" else LogisticRegression(C=C, max_iter=1000)
            fitted = make_pipeline(StandardScaler(), est).fit(X.to_numpy()[train], yt)
            start = k if start is None else start
        if fitted is None:
            continue
        rows = (pos == k) & ok_x
        if rows.any():
            xs = X.to_numpy()[rows]
            out[rows] = fitted.predict_proba(xs)[:, 1] if model == "logistic" else fitted.predict(xs)
    return pd.Series(out, index=X.index, name=model)


def compare(preds: dict, y: pd.Series, kind: str = "prob") -> pd.DataFrame:
    """把候选和基准放在同一批样本（全部有值的行）上比较。kind = "prob" 或 "return"。"""
    frame = pd.DataFrame(preds)
    frame["_y"] = pd.Series(y, dtype=float).reindex(frame.index)
    frame = frame.dropna()
    rows = {}
    for name in preds:
        p, yy = frame[name], frame["_y"]
        if kind == "prob":
            rows[name] = {"n": len(frame), "Brier": brier(yy, p), "对数损失": log_loss(yy, p),
                          "Brier技能分": brier_skill(yy, p)}
        elif kind == "return":
            if isinstance(frame.index, pd.MultiIndex):
                ic = frame.groupby(level=0).apply(
                    lambda g: spearmanr(g[name], g["_y"]).statistic if len(g) >= 5 and g[name].nunique() > 1 else np.nan)
                ic = ic.dropna()
                nw = newey_west(ic)
                rows[name] = {"n": len(frame), "日数": len(ic), "IC均值": nw["mean"],
                              "ICIR": nw["mean"] / ic.std(ddof=1) if len(ic) > 1 else np.nan, "NW_t": nw["t"]}
            else:
                rows[name] = {"n": len(frame), "Spearman": spearmanr(p, yy).statistic,
                              "方向命中率": float((np.sign(p) == np.sign(yy)).mean())}
        else:
            raise ValueError("kind must be prob or return")
    return pd.DataFrame(rows).T


def beats_baselines(table: pd.DataFrame, candidate: str, baselines, metric: str, higher_is_better: bool) -> bool:
    """候选在 metric 上是否严格优于每一个基准（同一批样本，由 compare 保证）。"""
    c = table.loc[candidate, metric]
    others = table.loc[list(baselines), metric]
    return bool((c > others).all() if higher_is_better else (c < others).all())
