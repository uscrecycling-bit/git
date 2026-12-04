"""完整 6A 模型。

六个 A 分成两类：

选股（横截面，给每只股票打分，决定买哪些）：
- FA 基本面：盈利收益率（市盈率的倒数，越便宜越好）+ 护城河 + 成长（来自 tmg.py）
- TA 技术面：12 个月动量（跳过最近 1 个月）
- MA 资金流：量比（近 5 日均量 / 近 60 日均量）
- EA 事件：季节性（这只股票过去几年在"下个月"的平均收益）

择时（整个市场一个数，决定总仓位开多少）：
- SA 情绪：VIX 恐慌指数在过去一年里的分位
- PA 政策：10 年期国债收益率的 3 个月变化、10 年减 2 年期限利差

权重：每个选股因子的权重 = 它过去一段时间的平均 IC（负的记为 0）。
计算时只用"当时已经实现"的 IC：第 d 天的 IC 要等 d + horizon 天才知道，所以有延迟。

所有数值都只用当天及以前的数据，不偷看未来。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import factors, indicators as ind
from .factors import zscore


# ---------------- 选股因子 ----------------

def ta_momentum(prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame({tk: ind.momentum(p["Close"]) for tk, p in prices.items()})


def ma_volume(prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame({tk: ind.volume_ratio(p["Volume"], 5, 60) for tk, p in prices.items()})


def ea_seasonality(prices: dict[str, pd.DataFrame], years: int = 5) -> pd.DataFrame:
    """季节性：过去 years 年里，这只股票在"下一个日历月"的平均收益。

    比如 6 月底时，看它过去 5 年每年 7 月的平均涨幅。只用已经结束的月份。
    """
    out = {}
    for tk, p in prices.items():
        close = p["Close"].dropna()
        monthly = close.resample("ME").last().pct_change()
        # 用每月"最后一个交易日"作为日期，而不是日历月末（月末可能是周末）
        last_day = close.index.to_series().resample("ME").last()
        monthly.index = pd.DatetimeIndex(last_day.values)
        monthly = monthly[monthly.index.notna()]
        by_month = monthly.groupby(monthly.index.month)
        # 对每个月末，取"下个月"过去 years 次的平均（不含今年还没发生的那次）
        # hist[m] 在第 y 年 m 月末的值 = 截至那时最近 years 次 m 月收益的平均（都已经发生）
        hist = {m: s.rolling(years, min_periods=3).mean() for m, s in by_month}
        vals = pd.Series(np.nan, index=monthly.index)
        for d in monthly.index:
            nxt = d.month % 12 + 1
            h = hist[nxt]
            known = h[h.index < d]  # 只用已经结束的那些年
            if len(known):
                vals[d] = known.iloc[-1]
        out[tk] = vals.reindex(p.index, method="ffill")
    return pd.DataFrame(out)


def fa_value(prices: dict[str, pd.DataFrame], annual_by_ticker: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """盈利收益率 = 最近一期已公布年报的净利润 / 当天市值。越高越便宜。"""
    out = {}
    for tk, p in prices.items():
        a = annual_by_ticker.get(tk)
        if a is None or a.empty or "shares" not in a or "net_income" not in a:
            continue
        a = a.dropna(subset=["filed"]).sort_values("filed")
        pit = a.set_index(a["filed"] + pd.Timedelta(days=1))[["net_income", "shares"]]
        pit = pit.groupby(level=0).last()
        pit = pit.reindex(pit.index.union(p.index)).ffill().reindex(p.index)
        mcap = p["Close"] * pit["shares"]
        out[tk] = pit["net_income"] / mcap.where(mcap > 0)
    return pd.DataFrame(out)


# ---------------- 择时因子 ----------------

def sa_sentiment(vix: pd.Series, window: int = 252) -> pd.Series:
    """VIX 在过去一年的分位（0~1）。越高越恐慌。"""
    return vix.rolling(window, min_periods=60).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)


def pa_policy(dgs10: pd.Series, dgs2: pd.Series) -> pd.DataFrame:
    """利率环境：10 年期收益率 3 个月变化（百分点），以及 10 年 − 2 年利差。"""
    y10, y2 = dgs10.ffill(), dgs2.ffill()
    return pd.DataFrame({"利率3月变化": y10 - y10.shift(63), "期限利差": y10 - y2})


def exposure(
    index_close: pd.Series,
    sentiment: pd.Series | None = None,
    policy: pd.DataFrame | None = None,
    floor: float = 0.3,
) -> pd.Series:
    """总仓位（0~1）。从满仓开始，遇到风险信号就扣：

    - 指数跌破 200 日均线：−0.3（趋势转弱）
    - VIX 分位 > 0.9（极度恐慌）且指数在均线下：再 −0.2
    - 10 年期收益率 3 个月内上升超过 0.75 个百分点（利率快速上行）：−0.1
    - 期限利差为负（收益率曲线倒挂）：−0.1
    最低保留 floor 的仓位，避免完全踏空。
    """
    ma = index_close.rolling(200).mean()
    below = (index_close < ma) & ma.notna()
    e = pd.Series(1.0, index=index_close.index) - 0.3 * below
    if sentiment is not None:
        s = sentiment.reindex(index_close.index).ffill()
        e -= 0.2 * ((s > 0.9) & below)
    if policy is not None:
        p = policy.reindex(index_close.index).ffill()
        e -= 0.1 * (p["利率3月变化"] > 0.75)
        e -= 0.1 * (p["期限利差"] < 0)
    return e.clip(lower=floor, upper=1.0)


# ---------------- 权重：滚动 IC ----------------

def rolling_ic_weights(
    factor_tables: dict[str, pd.DataFrame],
    fwd: pd.DataFrame,
    horizon: int,
    window: int = 252,
    min_obs: int = 60,
) -> pd.DataFrame:
    """每天每个因子的权重 = 过去 window 天里"已经实现"的 IC 均值，负数记 0，再归一化。

    第 d 天的 IC 要到 d + horizon 才知道，所以在第 t 天只能用 d ≤ t − horizon − 1 的 IC。
    还没有足够历史时，所有因子等权。
    """
    ics = pd.DataFrame({k: factors.information_coefficient(f, fwd) for k, f in factor_tables.items()})
    dates = next(iter(factor_tables.values())).index
    # 先放到完整交易日历上再按天延迟；不能按 IC 表的行数延迟（缺 IC 的日子会让延迟变短，Codex 审查 P0）
    cal = dates.union(fwd.index).union(ics.index)
    known = ics.reindex(cal).shift(horizon + 1).reindex(dates)
    mean_ic = known.rolling(window, min_periods=min_obs).mean()
    w = mean_ic.clip(lower=0).fillna(0.0)  # 还没有 IC 历史的因子，权重记 0
    total = w.sum(axis=1)
    equal = pd.DataFrame(1.0 / len(factor_tables), index=dates, columns=list(factor_tables))
    w = w.div(total.replace(0, np.nan), axis=0)
    return w.where(total > 0, equal)


# ---------------- 组装 ----------------

@dataclass
class SixAConfig:
    top_n: int = 5
    horizon: int = 21               # 预测未来多少个交易日的收益
    ic_window: int = 252
    adaptive_weights: bool = True   # False 时所有选股因子等权
    fixed_weights: dict = field(default_factory=dict)  # 手动指定权重，如 {"TA": 2, "FA": 1}
    use_timing: bool = True         # 是否用 SA/PA/趋势控制总仓位


@dataclass
class SixAResult:
    factors: dict                   # 每个选股因子的宽表
    weights: pd.DataFrame           # 每天每个因子的权重
    score: pd.DataFrame             # 每天每只股票的总分
    exposure: pd.Series             # 每天总仓位
    holdings: pd.DataFrame          # 每天每只股票的目标仓位（已乘总仓位）
    returns: pd.Series              # 组合日收益


def build(
    prices: dict[str, pd.DataFrame],
    config: SixAConfig | None = None,
    annual_by_ticker: dict[str, pd.DataFrame] | None = None,
    tmg_score: pd.DataFrame | None = None,
    index_close: pd.Series | None = None,
    vix: pd.Series | None = None,
    dgs10: pd.Series | None = None,
    dgs2: pd.Series | None = None,
    cost_bps: float = 5.0,
) -> SixAResult:
    cfg = config or SixAConfig()
    dates = pd.DatetimeIndex(sorted(set().union(*[p.index for p in prices.values()])))

    tables = {
        "TA": ta_momentum(prices),
        "MA": ma_volume(prices),
        "EA": ea_seasonality(prices),
    }
    fa_parts = []
    if annual_by_ticker:
        v = fa_value(prices, annual_by_ticker)
        if not v.empty:
            fa_parts.append(zscore(v.reindex(dates)))
    if tmg_score is not None:
        fa_parts.append(zscore(tmg_score.reindex(dates)))
    if fa_parts:
        tables["FA"] = pd.concat(fa_parts).groupby(level=0).mean()
    tables = {k: v.reindex(index=dates, columns=list(prices)) for k, v in tables.items()}

    if cfg.fixed_weights:
        w = pd.DataFrame({k: float(cfg.fixed_weights.get(k, 0.0)) for k in tables}, index=dates)
        w = w.div(w.sum(axis=1), axis=0)
    elif cfg.adaptive_weights:
        fwd = factors.forward_returns(prices, cfg.horizon).reindex(dates)
        w = rolling_ic_weights(tables, fwd, cfg.horizon, cfg.ic_window)
    else:
        w = pd.DataFrame(1.0 / len(tables), index=dates, columns=list(tables))

    total, wsum = None, None
    for k, t in tables.items():
        z = zscore(t)
        c = z.fillna(0).mul(w[k], axis=0)
        n = z.notna().astype(float).mul(w[k], axis=0)
        total = c if total is None else total + c
        wsum = n if wsum is None else wsum + n
    score = total / wsum.replace(0, np.nan)

    if cfg.use_timing and index_close is not None:
        sent = sa_sentiment(vix) if vix is not None else None
        pol = pa_policy(dgs10, dgs2) if dgs10 is not None and dgs2 is not None else None
        expo = exposure(index_close.reindex(dates).ffill(), sent, pol)
    else:
        expo = pd.Series(1.0, index=dates)

    picks = factors.top_n_portfolio(score, n=cfg.top_n)
    holdings = picks.mul(expo, axis=0)
    rets = factors.portfolio_returns(prices, holdings, cost_bps=cost_bps)
    return SixAResult(tables, w, score, expo, holdings, rets)


def latest_picks(result: SixAResult) -> pd.DataFrame:
    """最新一天的选股结果和各因子分数，便于每天查看。"""
    d = result.score.index[-1]
    h = result.holdings.loc[d]
    rows = []
    for tk in result.score.columns:
        row = {"代码": tk, "总分": result.score.loc[d, tk], "目标仓位": h[tk]}
        for k, t in result.factors.items():
            row[k] = zscore(t).loc[d, tk]
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("总分", ascending=False).reset_index(drop=True)
    df.attrs["日期"] = d.date()
    df.attrs["总仓位"] = float(result.exposure.loc[d])
    df.attrs["因子权重"] = result.weights.loc[d].round(3).to_dict()
    return df
