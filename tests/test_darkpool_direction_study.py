from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab.darkpool_direction_study import (
    assign_quintiles, block_ratio, evaluate, is_third_friday, open_return, resonance_universe,
)

ROOT = Path(__file__).resolve().parents[1]


def _direction(days, tickers, buy):
    rows = []
    for day in days:
        for ticker in tickers:
            rows.append({
                "session_date": day, "ticker": ticker,
                "block_buy_notional": buy[ticker], "block_sell_notional": 0,
                "classified_notional_fraction": 0.2,
            })
    return pd.DataFrame(rows)


def test_expiry_missing_turnover_and_no_future_quintile():
    assert is_third_friday(date(2026, 12, 18))
    assert not is_third_friday(date(2026, 12, 17))
    days = [date(2026, 12, 17), date(2026, 12, 18)]
    tickers = [f"S{i}" for i in range(5)]
    buy = {ticker: (i + 1) * 1_000_000 for i, ticker in enumerate(tickers)}
    turnover = pd.DataFrame([{"日期": day, "代码": ticker, "成交额": 100_000_000}
                              for day in days for ticker in tickers])
    ratios = block_ratio(_direction(days, tickers, buy), turnover)
    assigned = assign_quintiles(ratios)
    assert assigned.loc[assigned["日期"].eq(date(2026, 12, 18)), "分档"].isna().all()
    assert assigned.loc[assigned["日期"].eq(date(2026, 12, 17)), "分档"].nunique() == 5
    blank = turnover.copy()
    blank.loc[blank["代码"].eq("S0"), "成交额"] = np.nan
    missing = block_ratio(_direction(days[:1], tickers, buy), blank)
    assert missing.loc[missing["代码"].eq("S0"), "净买占比"].isna().all()
    later = ratios.copy()
    later.loc[later["日期"].eq(date(2026, 12, 18)), "净买占比"] = 99
    again = assign_quintiles(later)
    left = assigned.loc[assigned["日期"].eq(date(2026, 12, 17)), ["代码", "分档"]]
    right = again.loc[again["日期"].eq(date(2026, 12, 17)), ["代码", "分档"]]
    assert left.reset_index(drop=True).equals(right.reset_index(drop=True))


def test_return_uses_the_next_open_and_cost():
    sessions = pd.bdate_range("2026-01-05", periods=8)
    opens = pd.DataFrame({"AAA": [100, 110, 110, 110, 110, 121, 121, 121]}, index=sessions)
    got = open_return(opens, pd.DatetimeIndex(sessions), sessions[0].date(), "AAA", 5)
    assert got == (121 / 110) * (0.999 ** 2) - 1
    assert open_return(opens, pd.DatetimeIndex(sessions), sessions[0].date(), "ZZZ", 5) is None


def _panel(days, rising: bool):
    tickers = [f"S{i}" for i in range(10)]
    dates = list(days)
    ratios = _direction(dates, tickers, {ticker: (i + 1) * 1e6 for i, ticker in enumerate(tickers)})
    turnover = pd.DataFrame([{"日期": day, "代码": ticker, "成交额": 1e8} for day in dates for ticker in tickers])
    assigned = assign_quintiles(block_ratio(ratios, turnover))
    prices = {ticker: [100.0] for ticker in tickers}
    for step in range(1, len(dates)):
        for ticker in tickers:
            growth = 1.0
            if rising and ticker in {"S8", "S9"}:
                growth = 1.012 + 0.002 * ((step % 3) - 1)
            prices[ticker].append(prices[ticker][-1] * growth)
    opens = pd.DataFrame(prices, index=pd.DatetimeIndex(pd.to_datetime(dates)))
    return assigned, opens


def test_strong_spread_can_pass_and_a_short_or_flat_sample_cannot():
    days = pd.bdate_range("2026-01-05", periods=90)
    assigned, opens = _panel([day.date() for day in days], rising=True)
    result = evaluate(assigned, opens, 5, days[50])
    assert result["结论"] == "有效"
    assert result["验证期"]["p"] < 0.01
    flat = evaluate(_panel([day.date() for day in days], rising=False)[0], _panel([day.date() for day in days], False)[1], 5, days[50])
    assert flat["结论"] == "无效"
    short_days = pd.bdate_range("2026-03-02", periods=20)
    short = evaluate(*_panel([day.date() for day in short_days], True)[:2], 5, short_days[10])
    assert short["结论"] == "无效"


def test_universe_is_only_the_resonance_names():
    names = resonance_universe(ROOT)
    board = pd.read_csv(ROOT / "data" / "resonance_board.csv", usecols=["代码", "price_as_of", "共振"])
    latest = board.loc[board["price_as_of"].eq(board["price_as_of"].max())]
    marked = latest.loc[latest["共振"].astype(str).str.contains("共振"), "代码"].nunique()
    assert names and len(names) == marked < len(latest) / 2
