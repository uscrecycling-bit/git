"""Causal Black-Scholes delta. Never uses post-trade Greeks or premium weights."""
from __future__ import annotations

import math
from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo

from quant_lab.ocim_v3.constants import DEFAULT_DIVIDEND, DEFAULT_RATE, SETTLEMENT_HHMM

NY = ZoneInfo("America/New_York")


def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def year_fraction_to_settlement(
    trade_ts_ns: int,
    expiry: str,
    *,
    settlement_hhmm: str = SETTLEMENT_HHMM,
) -> float:
    """Remaining time to settlement in years. 0DTE uses leftover session time."""
    trade = datetime.fromtimestamp(int(trade_ts_ns) / 1e9, tz=timezone.utc).astimezone(NY)
    hh, mm = (int(x) for x in settlement_hhmm.split(":"))
    exp_date = datetime.strptime(expiry[:10], "%Y-%m-%d").date()
    settle = datetime.combine(exp_date, time(hh, mm), tzinfo=NY)
    seconds = (settle - trade).total_seconds()
    return seconds / (365.25 * 24.0 * 3600.0)


def bs_delta(
    spot: float,
    strike: float,
    t_years: float,
    sigma: float,
    right: str,
    *,
    rate: float = DEFAULT_RATE,
    dividend: float = DEFAULT_DIVIDEND,
) -> float | None:
    """European Black-Scholes delta. Expired contracts use intrinsic 0/1 signs."""
    if spot is None or strike is None or spot <= 0 or strike <= 0:
        return None
    call = str(right).upper().startswith("C")
    if t_years <= 0:
        if abs(spot - strike) < 1e-12:
            return 0.5 if call else -0.5
        if call:
            return 1.0 if spot > strike else 0.0
        return -1.0 if spot < strike else 0.0
    if sigma is None or sigma <= 0:
        return None
    d1 = (math.log(spot / strike) + (rate - dividend + 0.5 * sigma * sigma) * t_years) / (
        sigma * math.sqrt(t_years)
    )
    df = math.exp(-dividend * t_years)
    if call:
        return df * _ncdf(d1)
    return df * (_ncdf(d1) - 1.0)


def causal_delta(
    *,
    right: str,
    strike: float,
    expiry: str,
    trade_ts_ns: int,
    spot: float | None,
    iv: float | None,
    stored_delta: float | None = None,
    greeks_asof_ns: int | None = None,
    greeks_source: str | None = None,
    rate: float = DEFAULT_RATE,
    dividend: float = DEFAULT_DIVIDEND,
) -> tuple[float | None, str]:
    """Prefer point-in-time stored Greeks only when as-of <= trade time."""
    if (
        stored_delta is not None
        and greeks_asof_ns is not None
        and int(greeks_asof_ns) <= int(trade_ts_ns)
        and greeks_source
    ):
        return float(stored_delta), greeks_source
    if stored_delta is not None and greeks_asof_ns is not None and int(greeks_asof_ns) > int(trade_ts_ns):
        return None, "POST_TRADE_GREEKS_REJECTED"
    t_years = year_fraction_to_settlement(trade_ts_ns, expiry)
    delta = bs_delta(spot or 0.0, strike, t_years, iv or 0.0, right, rate=rate, dividend=dividend)
    if delta is None:
        return None, "MISSING_GREEKS_INPUT"
    return delta, "BLACK_SCHOLES"
