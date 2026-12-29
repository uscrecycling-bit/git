"""Fill missing option IV/Delta/Gamma with Vollib. Never overwrite Alpaca values.

Observation only. PRODUCTION_WEIGHT stays 0.0. Import of vollib / py_vollib is
optional: if the library is missing, fields stay null.
"""
from __future__ import annotations

import os
from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo

PRODUCTION_WEIGHT = 0.0
NY = ZoneInfo("America/New_York")
DEFAULT_RATE = float(os.environ.get("SQRC_RISK_FREE_RATE", "0.04") or 0.04)
SETTLEMENT_HHMM = "16:00"

_VOLLIB = None
_VOLLIB_ERROR = None


def _fnum(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def load_vollib():
    """Return (implied_volatility, delta, gamma) callables or None."""
    global _VOLLIB, _VOLLIB_ERROR
    if _VOLLIB is not None or _VOLLIB_ERROR is not None:
        return _VOLLIB
    try:
        from vollib.black_scholes.greeks.analytical import delta, gamma
        from vollib.black_scholes.implied_volatility import implied_volatility
    except Exception:
        try:
            from py_vollib.black_scholes.greeks.analytical import delta, gamma
            from py_vollib.black_scholes.implied_volatility import implied_volatility
        except Exception as exc:  # noqa: BLE001
            _VOLLIB_ERROR = exc
            return None
    _VOLLIB = (implied_volatility, delta, gamma)
    return _VOLLIB


def year_fraction(trade_ns, expiry: str | None) -> float | None:
    if trade_ns is None or not expiry:
        return None
    try:
        trade = datetime.fromtimestamp(int(trade_ns) / 1e9, tz=timezone.utc).astimezone(NY)
        exp = date.fromisoformat(str(expiry)[:10])
        hh, mm = (int(x) for x in SETTLEMENT_HHMM.split(":"))
        settle = datetime.combine(exp, time(hh, mm), tzinfo=NY)
        seconds = (settle - trade).total_seconds()
    except Exception:
        return None
    if seconds <= 0:
        return None
    return seconds / (365.25 * 24.0 * 3600.0)


def _flag(right: str) -> str | None:
    text = str(right or "").upper()
    if text in {"C", "CALL"}:
        return "c"
    if text in {"P", "PUT"}:
        return "p"
    return None


def compute_vollib_greeks(
    *,
    price,
    spot,
    strike,
    t_years,
    right,
    rate: float | None = None,
) -> dict:
    """Black-Scholes IV/Delta/Gamma. Any failure returns nulls; never invents."""
    empty = {"iv": None, "delta": None, "gamma": None}
    lib = load_vollib()
    px, s, k, t = _fnum(price), _fnum(spot), _fnum(strike), _fnum(t_years)
    flag = _flag(right)
    r = DEFAULT_RATE if rate is None else float(rate)
    if lib is None or None in (px, s, k, t, flag) or px <= 0 or s <= 0 or k <= 0 or t <= 0:
        return empty
    implied_volatility, delta_fn, gamma_fn = lib
    try:
        iv = float(implied_volatility(px, s, k, t, r, flag))
    except Exception:
        return empty
    if not (iv == iv) or iv <= 0 or iv > 5:
        return empty
    try:
        delta = float(delta_fn(flag, s, k, t, r, iv))
        gamma = float(gamma_fn(flag, s, k, t, r, iv))
    except Exception:
        return {"iv": iv, "delta": None, "gamma": None}
    if delta != delta:
        delta = None
    if gamma != gamma:
        gamma = None
    return {"iv": iv, "delta": delta, "gamma": gamma}


def fill_missing_greeks(row: dict, *, spot=None, rate: float | None = None) -> dict:
    """Add greek_source / delta_notional. Fill only missing IV/Delta/Gamma."""
    if not isinstance(row, dict):
        return row
    greeks = row.get("greeks") if isinstance(row.get("greeks"), dict) else {}
    alpaca_iv = row.get("iv", row.get("implied_volatility", greeks.get("iv")))
    alpaca_delta = row.get("delta", greeks.get("delta"))
    alpaca_gamma = row.get("gamma", greeks.get("gamma"))
    had_alpaca = any(v is not None for v in (alpaca_iv, alpaca_delta, alpaca_gamma))
    need = alpaca_iv is None or alpaca_delta is None or alpaca_gamma is None
    computed = {"iv": None, "delta": None, "gamma": None}
    if need:
        expiry = row.get("exp") or row.get("expiry") or row.get("expiration")
        computed = compute_vollib_greeks(
            price=row.get("price"),
            spot=spot if spot is not None else row.get("spot", row.get("underlying_price")),
            strike=row.get("strike"),
            t_years=year_fraction(row.get("ns", row.get("execution_ts")), expiry),
            right=row.get("right"),
            rate=rate,
        )
    used_vollib = False
    if alpaca_iv is None and computed.get("iv") is not None:
        row["iv"] = computed["iv"]
        row["implied_volatility"] = computed["iv"]
        used_vollib = True
    if alpaca_delta is None and computed.get("delta") is not None:
        row["delta"] = computed["delta"]
        used_vollib = True
    if alpaca_gamma is None and computed.get("gamma") is not None:
        row["gamma"] = computed["gamma"]
        used_vollib = True
    if used_vollib:
        row["greek_source"] = "VOLLIB"
    elif had_alpaca:
        row["greek_source"] = "ALPACA"
    else:
        row.setdefault("greek_source", "")
    delta = _fnum(row.get("delta"))
    premium = _fnum(row.get("money", row.get("premium")))
    if premium is None:
        px, size = _fnum(row.get("price")), _fnum(row.get("size"))
        if px is not None and size is not None:
            premium = px * size * 100.0
    row["delta_notional"] = None if delta is None or premium is None else premium * abs(delta)
    if isinstance(row.get("greeks"), dict):
        packed = dict(row["greeks"])
        for key in ("delta", "gamma"):
            if packed.get(key) is None and row.get(key) is not None:
                packed[key] = row[key]
        row["greeks"] = packed
    elif row.get("delta") is not None or row.get("gamma") is not None:
        row["greeks"] = {
            "delta": row.get("delta"),
            "gamma": row.get("gamma"),
            "theta": row.get("theta"),
            "vega": row.get("vega"),
            "rho": row.get("rho"),
        }
    return row
