"""Regular trading sessions for complete-day Alpaca SIP reports."""
from __future__ import annotations

import pandas as pd

from quant_lab import alpaca_data as ad


def session_schedule(start, end):
    return {
        pd.Timestamp(row["date"]): tuple(
            pd.Timestamp(f"{row['date']} {row[field]}", tz=ad.NY)
            for field in ("open", "close")
        )
        for row in ad.market_calendar(str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date()))
    }


def completed_sessions(schedule, cutoff=None):
    cutoff = pd.Timestamp(ad._default_end()) if cutoff is None else pd.Timestamp(cutoff)
    return {day: bounds for day, bounds in schedule.items() if bounds[1] <= cutoff}


def session_trades(ticker, bounds):
    # Alpaca's end bound is exclusive. Extend the request by one second so a
    # print timestamped exactly at the exchange close (closing auction) arrives;
    # classify() then filters strictly to <= close and excludes after-hours.
    return ad.classify(ad.trades(ticker, bounds[0], bounds[1] + pd.Timedelta(seconds=1)), bounds=bounds)


def fetch_error(exc):
    """Keep HTTP status and provider error code, without URL or credentials."""
    response = getattr(exc, "response", None)
    if response is None:
        # 解析类错误带上简短原因（只含数据格式，不含网址或钥匙），否则日志里只见 ValueError 查不出问题
        return f"{type(exc).__name__}：{str(exc)[:80]}" if type(exc) is ValueError else type(exc).__name__
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    code = payload.get("code") if isinstance(payload, dict) else None
    suffix = f"，Alpaca 代码 {code}" if isinstance(code, int) else ""
    if code in (42210000, 40010001):
        suffix += "，请核对 SIP 权限与最近 15 分钟限制"
    return f"HTTP {response.status_code}{suffix}"

