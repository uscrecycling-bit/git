"""多因子模型：计算因子 → 检验预测力（IC）→ 标准化 → 合成总分。

这是 6A 思路的最小可用版本。这里只用价格和成交量就能算的因子；
基本面、情绪、政策、事件因子可以按同样的格式加进 FACTORS。
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from . import indicators as ind

# 每个因子：输入单只股票的价格数据，输出一列因子值。数值越大 = 越看好。
FACTORS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "TA_动量": lambda p: ind.momentum(p["Close"]),
    "TA_RSI反转": lambda p: -ind.rsi(p["Close"]),             # RSI 越低越看好
    "MA_放量": lambda p: ind.volume_ratio(p["Volume"]),
    "TA_均线偏离": lambda p: p["Close"] / ind.sma(p["Close"], 50) - 1,
}


def compute(universe: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """返回 {因子名: 宽表}，宽表的行是日期、列是股票代码。"""
    out = {}
    for name, fn in FACTORS.items():
        out[name] = pd.DataFrame({tk: fn(px) for tk, px in universe.items()})
    return out


def forward_returns(universe: dict[str, pd.DataFrame], horizon: int = 21) -> pd.DataFrame:
    """未来 horizon 个交易日的收益（只用于检验，不能当作信号）。
    在统一交易日历（所有标的日期的并集）上平移，不在单只股票自己的行上平移：
    停牌或缺数据时，标签的结束日仍是日历上的第 d+horizon 天，缺价就记缺失，
    这样"标签何时成熟"对所有股票一致（Codex 审查 P0）。"""
    cal = pd.DatetimeIndex(sorted(set().union(*[px.index for px in universe.values()]))) if universe else pd.DatetimeIndex([])
    out = {}
    for tk, px in universe.items():
        c = px["Close"].reindex(cal)
        out[tk] = c.shift(-horizon) / c - 1
    return pd.DataFrame(out, index=cal)


def information_coefficient(factor: pd.DataFrame, fwd: pd.DataFrame, min_names: int = 5) -> pd.Series:
    """每天横截面的 Spearman 秩相关（Rank IC）。"""
    ic = {}
    for date in factor.index.intersection(fwd.index):
        x, y = factor.loc[date], fwd.loc[date]
        ok = x.notna() & y.notna()
        if ok.sum() >= min_names:
            ic[date] = x[ok].rank().corr(y[ok].rank())
    return pd.Series(ic, dtype=float)


def ic_report(factors: dict[str, pd.DataFrame], fwd: pd.DataFrame) -> pd.DataFrame:
    """IC 均值、IC 标准差、ICIR（均值/标准差）、IC 为正的比例。|ICIR| > 0.3 算比较好。"""
    rows = {}
    for name, f in factors.items():
        ic = information_coefficient(f, fwd)
        rows[name] = {
            "IC均值": ic.mean(),
            "IC标准差": ic.std(),
            "ICIR": ic.mean() / ic.std() if ic.std() > 0 else np.nan,
            "IC>0比例": (ic > 0).mean(),
            "样本天数": len(ic),
        }
    return pd.DataFrame(rows).T


def zscore(f: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """横截面标准化，并把极端值截到 ±clip，防止单个异常值主导总分。"""
    z = f.sub(f.mean(axis=1), axis=0).div(f.std(axis=1), axis=0)
    return z.clip(-clip, clip)


def composite(factors: dict[str, pd.DataFrame], weights: dict[str, float] | None = None) -> pd.DataFrame:
    """把多个因子合成一个总分。默认等权；某只股票缺某个因子时只用它有的因子。"""
    weights = weights or {k: 1.0 for k in factors}
    total, wsum = None, None
    for name, w in weights.items():
        z = zscore(factors[name])
        contrib = z.fillna(0) * w
        present = z.notna().astype(float) * abs(w)
        total = contrib if total is None else total + contrib
        wsum = present if wsum is None else wsum + present
    return total / wsum.replace(0, np.nan)


def top_n_portfolio(score: pd.DataFrame, n: int = 5, rebalance: str = "ME") -> pd.DataFrame:
    """每月末选总分最高的 n 只股票等权持有。返回 日期×股票 的目标权重。"""
    dates = score.resample(rebalance).last().index
    rebal_days = score.index[score.index.searchsorted(dates, side="right") - 1]
    w = pd.DataFrame(np.nan, index=score.index, columns=score.columns)
    for d in pd.Index(rebal_days).unique():
        s = score.loc[d].dropna()
        if len(s) >= n:
            picks = s.nlargest(n).index
            w.loc[d] = 0.0
            w.loc[d, picks] = 1.0 / n
    return w.ffill().fillna(0.0)


def portfolio_returns(universe: dict[str, pd.DataFrame], weights: pd.DataFrame, cost_bps: float = 5.0) -> pd.Series:
    """组合日收益：第 t 天收盘定权重，第 t+1 天开盘调仓，开盘到开盘计收益。"""
    opens = pd.DataFrame({tk: px["Open"] for tk, px in universe.items()})
    oret = opens.shift(-1) / opens - 1
    held = weights.shift(1).fillna(0.0)
    turnover = held.diff().abs().sum(axis=1).fillna(held.abs().sum(axis=1))
    ret = (held * oret).sum(axis=1, min_count=1) - turnover * cost_bps / 10_000
    return ret.dropna()
