"""暗池仓位（Stockgrid / OpenBB 口径）+ W3Data 式暗池方向，全部由 FINRA 每日场外卖空量算出（用户 2026-12-06：“接通”）。

FINRA CNMS 每日文件：short = 场外卖空股数，total = 场外总成交股数。
- 净卖空 = short − (total − short)：做市商在暗池里先卖空给买家，所以净卖空为正 ≈ 背后买盘强。
- 暗池仓位 = 净卖空 20 日累计（股）；暗池仓位$ = 暗池仓位 × 收盘。
- W3 方向（假设，待每日对比核实）：当天卖空股数 ≥ 过去 250 个交易日均值 → Bullish，否则 Bearish。
- 净卖空方向：当天净卖空 ≥ 0 → Bullish。两种规则都存，每日与 W3Data 对比，留一致率高的。
只用当天及以前的数据。💭 观察，未验证，不构成投资建议。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute(fs: pd.DataFrame, close: pd.DataFrame | None = None, window: int = 20, avg_days: int = 250) -> pd.DataFrame:
    """fs：长表 date, ticker, short, total；close：长表 date, ticker, 收盘（可选）。返回逐日每只的暗池指标。"""
    x = fs[["date", "ticker", "short", "total"]].copy()
    x["date"] = pd.to_datetime(x["date"])
    x = x.sort_values(["ticker", "date"]).reset_index(drop=True)
    x[["short", "total"]] = x[["short", "total"]].astype("float64")
    x["净卖空"] = 2 * x["short"] - x["total"]
    x["卖空占比"] = x["short"] / x["total"].replace(0, np.nan)
    g = x.groupby("ticker", sort=False)
    x["暗池仓位"] = g["净卖空"].transform(lambda s: s.rolling(window, min_periods=window).sum())
    x["卖空均值"] = g["short"].transform(lambda s: s.rolling(avg_days, min_periods=20).mean())
    x["W3方向"] = np.where(x["卖空均值"].isna(), "", np.where(x["short"] >= x["卖空均值"], "Bullish", "Bearish"))
    x["净卖空方向"] = np.where(x["净卖空"] >= 0, "Bullish", "Bearish")
    if close is not None and len(close):
        c = close[["date", "ticker", "收盘"]].copy()
        c["date"] = pd.to_datetime(c["date"])
        x = x.merge(c, on=["date", "ticker"], how="left")
        x["暗池仓位$"] = x["暗池仓位"] * x["收盘"]
        x["净卖空$"] = x["净卖空"] * x["收盘"]
    return x


def position_rolling_mean(position: pd.Series, window: int = 20) -> tuple[pd.Series, pd.Series]:
    """Compare each position value with that ticker's trailing rolling mean."""
    x = pd.to_numeric(position, errors="coerce").sort_index()
    average = x.rolling(window=window, min_periods=window).mean()
    state = pd.Series("数据不足", index=x.index, dtype="object")
    ready = average.notna()
    state.loc[ready & x.gt(average)] = "Above 20d mean"
    state.loc[ready & x.lt(average)] = "Below 20d mean"
    state.loc[ready & x.eq(average)] = "At 20d mean"
    return average, state


def latest(dp: pd.DataFrame) -> pd.DataFrame:
    """每只股票最新一天一行，按暗池仓位$（没有就按股数）从高到低。"""
    last = dp.sort_values("date").groupby("ticker").tail(1)
    key = "暗池仓位$" if "暗池仓位$" in last else "暗池仓位"
    return last.sort_values(key, ascending=False).reset_index(drop=True)
