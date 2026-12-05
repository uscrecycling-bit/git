"""Finnhub company events and derived analyst observations."""
from __future__ import annotations

import csv
import math
import os
import time
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import requests

API = "https://finnhub.io/api/v1"
RATINGS = ("strongBuy", "buy", "hold", "sell", "strongSell")
FIELDS = ("ticker", "observed_at", "period", "buy_share", "change_1m_pp", "change_3m_pp")
EPS_FIELDS = ("ticker", "observed_at", "release_date", "fiscal_year", "fiscal_quarter", "eps_estimate")


class FinnhubError(RuntimeError):
    """Provider error without request details or credentials."""


class Client:
    def __init__(self, token=None):
        self.token = (os.getenv("FINNHUB_API_KEY", "") if token is None else token).strip()
        self.next_request = 0.0
        self.quota_exhausted = False

    def get(self, endpoint, **params):
        if not self.token:
            raise FinnhubError("Finnhub 未配置")
        if self.quota_exhausted:
            raise FinnhubError("Finnhub HTTP 429")
        for attempt in range(3):
            time.sleep(max(0.0, self.next_request - time.monotonic()))
            self.next_request = time.monotonic() + 1.05
            response = None
            try:
                response = requests.get(API + endpoint, params=params, timeout=12,
                                        headers={"X-Finnhub-Token": self.token}, allow_redirects=False)
            except (requests.Timeout, requests.ConnectionError):
                pass
            except requests.RequestException:
                raise FinnhubError("Finnhub 请求失败") from None
            if response is not None:
                status = response.status_code
                if status == 200:
                    try:
                        return response.json()
                    except ValueError:
                        raise FinnhubError("Finnhub 返回无效 JSON") from None
                if status != 429 and not 500 <= status < 600:
                    raise FinnhubError(f"Finnhub HTTP {status}")
                retry_after = response.headers.get("Retry-After", "")
                if status == 429:
                    # Honor the server delay or surface quota exhaustion for the rest of this run.
                    if not retry_after.isdigit() or int(retry_after) > 10:
                        self.quota_exhausted = True
                        raise FinnhubError("Finnhub HTTP 429")
                    wait = int(retry_after)
                else:
                    wait = 2 ** attempt
            else:
                wait = 2 ** attempt
            if attempt < 2:
                self.next_request = max(self.next_request, time.monotonic() + wait)
        raise FinnhubError("Finnhub 暂时不可用")

    def next_earnings(self, ticker, day, horizon=90):
        raw = self.get("/calendar/earnings", symbol=ticker,
                       **{"from": day.isoformat(), "to": (day + timedelta(days=horizon)).isoformat()})
        events = []
        for row in raw.get("earningsCalendar", []) or []:
            release = provider_date(row.get("date"))
            if (row.get("symbol") == ticker and release is not None
                    and 0 <= (release - day).days <= horizon and row.get("epsActual") is None):
                estimate = row.get("epsEstimate")
                year, quarter = row.get("year"), row.get("quarter")
                events.append({"date": release.isoformat(), "days_to_earnings": (release - day).days,
                               "session": {"bmo": "盘前", "amc": "盘后", "dmh": "盘中"}.get(row.get("hour")),
                               "source": "Finnhub", "status": "observation"})
                if (type(estimate) in (float, int) and math.isfinite(estimate)
                        and type(year) is int and type(quarter) is int and 1 <= quarter <= 4):
                    events[-1].update(eps_estimate=estimate, fiscal_year=year, fiscal_quarter=quarter)
        return min(events, key=lambda event: event["date"]) if events else None

    def recommendation(self, ticker, day):
        raw = self.get("/stock/recommendation", symbol=ticker)
        monthly = {}
        for row in raw:
            period = provider_date(row.get("period"))
            counts = [row.get(key) for key in RATINGS]
            if (row.get("symbol") != ticker or period is None or period > day
                    or not all(type(n) is int and n >= 0 for n in counts) or sum(counts) == 0):
                continue
            month = pd.Period(period, freq="M")
            if month not in monthly or period > monthly[month][0]:
                monthly[month] = (period, (counts[0] + counts[1]) / sum(counts))
        if not monthly:
            return None
        month = max(monthly)
        period, share = monthly[month]

        def change(n):
            prior = monthly.get(month - n)
            return round((share - prior[1]) * 100, 4) if prior is not None else None

        return {"period": period.isoformat(), "buy_share": round(share, 6),
                "change_1m_pp": change(1), "change_3m_pp": change(3)}

    def earnings_beats(self, ticker, day):
        raw = self.get("/stock/earnings", symbol=ticker, limit=4)
        quarters = {}
        for row in raw:
            period = provider_date(row.get("period"))
            released = provider_date(row.get("date"))
            if (row.get("symbol") == ticker and period is not None and period < day
                    and (released is None or released <= day)):
                actual, estimate = row.get("actual"), row.get("estimate")
                quarters.setdefault(period, (actual, estimate))
        recent = sorted(quarters, reverse=True)[:4]
        comparable = [quarters[period] for period in recent
                      if all(type(v) in (float, int) and math.isfinite(v) for v in quarters[period])]
        return {"beats": sum(actual > estimate for actual, estimate in comparable),
                "comparable_quarters": len(comparable), "latest_period": recent[0].isoformat()} if comparable else None


def provider_date(value):
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def archive_recommendations(root: Path, observed_at, rows):
    """Keep one per ticker each NY date, including the capture time and derived values."""
    return archive_observations(root / "data/finnhub/recommendation", observed_at, rows, FIELDS)


def archive_eps(root: Path, observed_at, events):
    rows = {ticker: {"release_date": event["date"], **{k: event[k] for k in EPS_FIELDS[3:]}}
            for ticker, event in events.items() if "eps_estimate" in event}
    return archive_observations(root / "data/finnhub/eps_estimates", observed_at, rows, EPS_FIELDS)


def archive_observations(folder, observed_at, rows, fields):
    if not rows:
        return
    target = folder / f"{observed_at.date()}.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    current = {}
    if target.is_file():
        with target.open(encoding="utf-8", newline="") as stream:
            current = {row["ticker"]: row for row in csv.DictReader(stream)}
    for ticker, metrics in rows.items():
        stamp = observed_at.isoformat()
        if ticker not in current or stamp >= current[ticker]["observed_at"]:
            current[ticker] = {"ticker": ticker, "observed_at": stamp, **metrics}
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(current[ticker] for ticker in sorted(current))
    try:
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def earnings_warning(earning):
    if earning and 0 <= earning["days_to_earnings"] <= 3:
        return f"距下次财报 {earning['days_to_earnings']} 天（{earning['date']}），留意事件波动。"
    return None
