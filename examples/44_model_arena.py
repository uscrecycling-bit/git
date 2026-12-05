"""Compare four long-horizon stock-selection and five breakout research models."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import model_arena as arena  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab.backtest_utils import newey_west_t  # noqa: E402

PERIODS = {"discovery": "发现期", "validation": "验证期"}


def prepare_market():
    from importlib import import_module

    os.environ["PRICE_SOURCE"] = "alpaca"
    cache = os.getenv("PRICE_CACHE")
    if not ad.has_keys() and not (cache and Path(cache).is_file()):
        raise SystemExit("Alpaca SIP 单源研究需要 Alpaca 密钥或带 SIP 来源标记的行情缓存。")

    roster = import_module("18_honest_eval").load_members()
    if roster is None or roster.empty:
        raise SystemExit("没有历史标普 500 成分名单，研究停止。")
    roster = roster.sort_index()
    start = ad.ALPACA_START
    first = max(0, roster.index.searchsorted(start, side="right") - 1)
    roster = roster.iloc[first:]
    stocks = sorted(set().union(*roster["set"]) - {"SPY"})

    # Use completed sessions only. The API endpoint is midnight before the current session.
    end = pd.Timestamp.now(tz=ad.NY).tz_localize(None).normalize()
    prices = pm.download_prices([*stocks, "SPY"], str(start.date()), str(end.date()))
    daily = prices["Close"].get("SPY", pd.Series(dtype=float)).dropna().sort_index()
    daily = daily.loc[daily.index < end]
    if daily.empty:
        raise SystemExit("Alpaca SIP 缺少 SPY 日线，无法对齐交易日历。")

    member_mask = import_module("43_breadth_market").member_mask
    # A date-only constituent record is available conservatively starting the following day.
    dated_roster = roster.copy()
    dated_roster.index += pd.Timedelta(days=1)
    members = member_mask(dated_roster, daily.index, stocks)
    members.loc[members.index > roster.index[-1]] = False
    panel = {name: prices[name].reindex(index=daily.index, columns=stocks).astype(float)
             for name in ("Open", "Close", "High", "Low", "Volume")}
    available = (panel["Close"].gt(0) & members).sum(axis=1)
    roster_size = members.sum(axis=1).replace(0, np.nan)
    print(f"Alpaca SIP | {daily.index[0].date()} 至 {daily.index[-1].date()}，{len(daily)} 个交易日")
    print(f"名单最后记录 {roster.index[-1].date()}，历史股票 {len(stocks)} 只，"
          f"已知名单日平均收盘价覆盖 {(available / roster_size).mean():.1%}")
    return panel, daily, members, roster.index[-1]


def quarterly_factors(panel, dates):
    from importlib import import_module

    close = panel["Close"]
    stocks = close.columns[close.notna().any()]
    # SEC shares were reported in then-current units, so match with unadjusted Alpaca quotes.
    bars = ad.bars([symbol.replace("-", ".") for symbol in stocks], dates[0],
                   dates[-1] + pd.Timedelta(days=1), adjustment="raw")
    raw_close = pd.DataFrame({
        symbol.replace(".", "-"): bar["Close"].set_axis(bar.index.tz_localize(None).normalize())
        for symbol, bar in bars.items()
    }).reindex(index=close.index, columns=stocks)
    if raw_close.loc[dates].isna().all().all():
        raise RuntimeError("Alpaca 缺少未复权调仓日价格")
    prior = close.index[close.index.get_indexer(dates) - 1]
    # Use the previous session for filing information but the signal-day quote for valuation.
    # fundamental_panels takes a single set of dates for both price and filing lookups.
    prices_for_filing_dates = raw_close.loc[dates].set_axis(prior)
    _, panels = import_module("19_fundamental_factors").fundamental_panels({
        "rebal": prior, "cols": stocks, "raw_close": prices_for_filing_dates,
    })
    value = panels["盈利收益率"].set_axis(dates).reindex(columns=close.columns)
    quality = panels["盈利能力"].set_axis(dates).reindex(columns=close.columns)
    return value, quality


def print_fundamental(panel, members, roster_end):
    print("\n=== 长周期 | 季末等权选股，持有 12 个月 ===")
    if not os.getenv("SEC_USER_AGENT") or not ad.has_keys():
        print("资料未齐。此组需要 SEC_USER_AGENT 及 Alpaca 授权获取未复权估值价格。")
        return
    dates = arena.quarterly_dates(panel["Close"].index, roster_end)
    sessions = panel["Close"].index
    # Require a complete momentum lookback and enough data for the complete holding horizon.
    dates = dates[(sessions.get_indexer(dates) >= 252)
                  & (dates + pd.DateOffset(months=12) < sessions[-1])]
    if dates.empty:
        print("行情覆盖不足，没有可检验批次。")
        return
    try:
        value, quality = quarterly_factors(panel, dates)
    except (requests.RequestException, RuntimeError, ValueError, OSError) as exc:
        print(f"财报组数据获取失败（{type(exc).__name__}）。")
        return
    result = arena.cohort_returns(panel["Open"], panel["Close"], members, value, quality)
    for key, label in PERIODS.items():
        part = result[result["period"] == key]
        print(f"{label} | {len(part)} 批")
        if part.empty:
            continue
        print(f"  {part.index.min().date()} 至 {part.index.max().date()}（信号日），"
              f"共同样本 {part['pool'].mean():.0f} 只/批，覆盖 {(part['pool'] / part['members']).mean():.1%}，"
              f"每臂选 {part['picked'].mean():.0f} 只/批。"
              f"未成交 {part['unfilled'].sum()}，退出代理 {part['exit_proxy'].sum()}，"
              f"零回收 {part['zero_recovery'].sum()}（股票批次，含基准）。")
        for name in arena.FUNDAMENTAL:
            delta = part[name] - part["同池等权"]
            print(f"  {name:<12} 净收益 {part[name].mean():+.2%}  超额 {delta.mean():+.2%}  "
                  f"超额为正 {(delta > 0).mean():.0%}  NW-t {newey_west_t(delta, 3):+.2f}")
        delta = part["价值加质量"] - part["价值"]
        print(f"  添加质量的增量 {delta.mean():+.2%}  NW-t {newey_west_t(delta, 3):+.2f}")


def print_technical(panel, spy, members):
    print("\n=== 技术突破 | 同日同池随机入场期望、基础突破及同一事件配对 ===")
    signals = arena.technical_signals(panel["Close"], panel["High"], panel["Low"],
                                      panel["Volume"], spy, members)
    result = arena.event_returns(panel["Open"], panel["Close"], signals)
    for key, label in PERIODS.items():
        part = result[result["period"] == key]
        filled = part.loc[part["filled"].eq(True)]
        print(f"{label} | 突破 {len(part)} 笔，开盘成交 {len(filled)} 笔")
        if filled.empty:
            continue
        print(f"  {filled['date'].min().date()} 至 {filled['date'].max().date()}（信号日），"
              f"固定/海龟式退出代理 {filled['fixed_proxy'].sum()}/{filled['turtle_proxy'].sum()}，"
              f"零回收 {filled['fixed_zero'].sum()}/{filled['turtle_zero'].sum()}，"
              f"海龟式提前退出 {filled['turtle_early'].sum()} 笔。")
        for name, sample, returns, daily in arena.event_comparisons(filled):
            monthly = daily.groupby(daily.index.to_period("M")).mean() if len(daily) else daily
            print(f"  {name:<15} {len(sample):>6} 笔/{len(daily):>4} 日/{len(monthly):>3} 月，"
                  f"{sample['stock'].nunique():>3} 只，净收益 {returns.mean():+.2%}，"
                  f"上涨 {(returns > 0).mean():.1%}，日等权增量 {daily.mean():+.2%}，"
                  f"月聚合 NW-t {newey_west_t(monthly, 1):+.2f}")


def main():
    print("多模型研究 | 状态观察 | 2021-01-01 分界 | 次日开盘 | 单边成本 0.10%")
    panel, spy, members, roster_end = prepare_market()
    print_technical(panel, spy, members)
    print_fundamental(panel, members, roster_end)
    print("\n结果为历史批次及事件统计。样本覆盖、退出代理、多组比较和独立复查须纳入解读。")


if __name__ == "__main__":
    main()
