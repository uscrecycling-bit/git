"""向量化回测引擎。

修正 Megapro BLSH_Tester 里的问题：
1. 信号在第 t 天收盘后产生，第 t+1 天开盘才成交（不偷看未来）。
2. 每次调仓扣除手续费和滑点。
3. 夏普比率用日收益计算并年化。
4. 同时给出买入持有基准，便于对比。

约定：signal 是 0~1 之间的目标仓位（1 = 满仓，0 = 空仓），索引和价格数据一致。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class Result:
    equity: pd.Series      # 策略净值（起始 1.0）
    benchmark: pd.Series   # 买入持有净值
    position: pd.Series    # 每天实际持仓
    trades: pd.DataFrame   # 每笔完整交易
    stats: pd.DataFrame    # 策略 vs 基准 的统计指标


def run(
    prices: pd.DataFrame,
    signal: pd.Series,
    cost_bps: float = 5.0,
    risk_free: float = 0.0,
) -> Result:
    """cost_bps：单边成本（手续费 + 滑点），单位是万分之一。risk_free：年化无风险利率。"""
    signal = signal.reindex(prices.index).fillna(0.0).clip(0, 1)

    # 开盘到开盘的收益：第 t 天开盘 → 第 t+1 天开盘
    open_ret = prices["Open"].shift(-1) / prices["Open"] - 1
    # 第 t-1 天收盘的信号，在第 t 天开盘执行，持有到第 t+1 天开盘
    position = signal.shift(1).fillna(0.0)

    turnover = position.diff().abs().fillna(position.abs())
    cost = turnover * cost_bps / 10_000
    strat_ret = (position * open_ret - cost).dropna()
    bench_ret = open_ret.dropna()

    equity = (1 + strat_ret).cumprod()
    benchmark = (1 + bench_ret).cumprod()

    stats = pd.DataFrame(
        {
            "策略": _stats(strat_ret, risk_free),
            "买入持有": _stats(bench_ret, risk_free),
        }
    )
    trades = _trades(position.loc[strat_ret.index], prices["Open"], cost_bps)
    stats.loc["交易次数", "策略"] = len(trades)
    stats.loc["胜率", "策略"] = (trades["收益率"] > 0).mean() if len(trades) else np.nan
    stats.loc["持仓时间占比", "策略"] = (position.loc[strat_ret.index] > 0).mean()
    return Result(equity, benchmark, position.loc[strat_ret.index], trades, stats)


def _stats(ret: pd.Series, risk_free: float) -> pd.Series:
    n = len(ret)
    total = (1 + ret).prod() - 1
    years = n / TRADING_DAYS
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else np.nan
    vol = ret.std() * np.sqrt(TRADING_DAYS)
    excess = ret - risk_free / TRADING_DAYS
    sharpe = excess.mean() / ret.std() * np.sqrt(TRADING_DAYS) if ret.std() > 0 else np.nan
    eq = (1 + ret).cumprod()
    max_dd = (eq / eq.cummax() - 1).min()
    return pd.Series(
        {"总收益": total, "年化收益": cagr, "年化波动": vol, "夏普比率": sharpe, "最大回撤": max_dd}
    )


def _trades(position: pd.Series, open_px: pd.Series, cost_bps: float) -> pd.DataFrame:
    """把持仓序列拆成一笔笔完整交易（只统计从 0 进场、回到 0 出场的交易）。"""
    rows, entry_date = [], None
    prev = 0.0
    for date, pos in position.items():
        if prev == 0 and pos > 0:
            entry_date = date
        elif prev > 0 and pos == 0 and entry_date is not None:
            rows.append(_trade_row(entry_date, date, open_px, cost_bps))
            entry_date = None
        prev = pos
    if entry_date is not None:  # 期末仍持仓，按最后一个开盘价平仓
        rows.append(_trade_row(entry_date, position.index[-1], open_px, cost_bps, forced=True))
    cols = ["进场日", "出场日", "进场价", "出场价", "收益率", "持有天数", "期末强平"]
    return pd.DataFrame(rows, columns=cols)


def _trade_row(entry, exit_, open_px, cost_bps, forced=False):
    p0, p1 = open_px.loc[entry], open_px.loc[exit_]
    ret = p1 / p0 * (1 - cost_bps / 10_000) ** 2 - 1
    return [entry.date(), exit_.date(), round(p0, 2), round(p1, 2), ret, (exit_ - entry).days, forced]
