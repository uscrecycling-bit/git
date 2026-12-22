"""月度股票期权到期日。

第三个周五。若当天不是 NYSE 交易日，改取当周最后一个交易日。
日历超出内置范围时返回空，不把工作日假装成交易日。
"""
from __future__ import annotations

from datetime import date, timedelta

from apps.sqrc_data_mcp.schemas import nyse_session_bounds


def third_friday(year: int, month: int) -> date:
    first = date(year, month, 1)
    offset = (4 - first.weekday()) % 7
    return first + timedelta(days=offset + 14)


def monthly_option_expiry(year: int, month: int) -> date | None:
    """Return the monthly expiration, or None when the calendar cannot be checked."""
    friday = third_friday(year, month)
    for delta in range(5):
        day = friday - timedelta(days=delta)
        opened, _closed, _half, source = nyse_session_bounds(day)
        if source == "calendar_range_unknown":
            return None
        if opened is not None:
            return day
    return None


def expiry_dates(start: date, end: date) -> set[date]:
    found: set[date] = set()
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        day = monthly_option_expiry(year, month)
        if day is not None and start <= day <= end:
            found.add(day)
        month += 1
        if month == 13:
            year, month = year + 1, 1
    return found


def is_monthly_option_expiry(day: date) -> bool:
    return monthly_option_expiry(day.year, day.month) == day
