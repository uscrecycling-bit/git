#!/usr/bin/env python3
"""
SQRC 期权组合方向识别 V2.1 (Research Mode — Mathematical Upgrade)
=================================================================
Upgrades over V2.0:
1. Iron Butterfly & Iron Condor volatility direction fixed using actual
   terminal payoff curvature, Net Gamma, and Net Vega:
   - Long wings + Short body (+1, -1, -1, +1) => SHORT_VOL / PIN_AT_MIDDLE
   - Short wings + Long body (-1, +1, +1, -1) => LONG_VOL / AWAY_FROM_MIDDLE
2. Incomplete 2-leg Box tickets reclassified to:
   Structure=POTENTIAL_BOX, Data_Quality+=INCOMPLETE, Direction=UNCONFIRMED,
   Confidence=NONE (excluded from confirmed NEUTRAL_STRUCTURE).
3. Exact time-to-expiry (T) accounting for 2026-12-24 Christmas Eve early close
   (13:00 ET equity/SPXW, 13:15 ET ETFs) and AM (09:30 ET) vs PM settlement.
4. Per-candidate conditional Greeks computed separately for every candidate
   structure on multi-candidate combos (Candidate_Greeks_JSON).
5. Strict Confidence cap at MEDIUM whenever QUOTE_TS_NA is present (HIGH = 0).
6. European BSM (with r(T), q) for European index options (SPX/NDX/RUT/VIX) and
   American CRR Binomial Tree (N=100) + finite-difference Greeks for American
   equity/ETF options, with realistic tenor-interpolated r(T) and ticker q.
7. Three disjoint structure coverage metrics summing to 100.00%:
   Unique Structure Match Rate + Multi-Candidate Match Rate + Unrecognized Rate.

Governance:
- RESEARCH_MODE = True
- PRODUCTION_WEIGHT = 0.0
- Raw private sqrc-data rows remain local / private and are never uploaded.
"""

from __future__ import annotations

import csv
import json
import math
import os
import pickle
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation, getcontext
from functools import reduce
from math import gcd
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

getcontext().prec = 28

RESEARCH_MODE: bool = True
PRODUCTION_WEIGHT: float = 0.0

# Exact Decimal net-price thresholds
AT_ASK_THRESHOLD = Decimal("0.60")
AT_BID_THRESHOLD = Decimal("0.40")
AT_OUTSIDE_LOW = Decimal("-0.50")
AT_OUTSIDE_HIGH = Decimal("1.50")
BOUNDARY_EPS = Decimal("0.03")  # [0.37, 0.43] and [0.57, 0.63]

CONTRACT_MULTIPLIER = 100
CRR_STEPS = 100

# OPRA condition code sets
STOCK_TIED_CODES = {"k", "n", "o", "p"}
FLOOR_CODES = {"t", "m", "e", "i", "p"}
AUCTION_CODES = {"a", "g", "j"}
LATE_CODES = {"D"}

WIDE_SPREAD_RATIO = Decimal("0.25")
SPLIT_WINDOWS_MS = [1, 5, 10, 50, 100, 500, 1000]

# Market classification for pricing style & close times
EUROPEAN_INDEX_SYMBOLS: Set[str] = {"SPX", "NDX", "RUT", "VIX", "XSP"}
ETF_SYMBOLS: Set[str] = {
    "SPY", "QQQ", "IWM", "SMH", "SOXX", "IBIT", "SPCX",
    "DIA", "TLT", "GLD", "SLV", "XLF", "XLE", "XLK", "ARKK", "EEM", "HYG",
}

# US Options early-close half-days (13:00 ET equity/index, 13:15 ET ETFs)
EARLY_CLOSE_DATES: Set[str] = {
    "2026-07-02",
    "2026-11-27",
    "2026-12-24",
}

# Tenor-interpolated risk-free rate curve (US Treasury / SOFR Dec 2026 benchmark)
# Pairs of (T_years, annualized_continuous_rate)
RISK_FREE_CURVE: List[Tuple[float, float]] = [
    (0.0, 0.0430),
    (30.0 / 365.0, 0.0430),
    (90.0 / 365.0, 0.0432),
    (180.0 / 365.0, 0.0428),
    (365.0 / 365.0, 0.0420),
    (730.0 / 365.0, 0.0425),
    (1095.0 / 365.0, 0.0435),
    (3650.0 / 365.0, 0.0445),
]

# Continuous dividend yield assumptions by underlying (Dec 2026 annualized)
DIVIDEND_YIELDS: Dict[str, float] = {
    "SPX": 0.0130,
    "SPY": 0.0125,
    "NDX": 0.0065,
    "QQQ": 0.0060,
    "IWM": 0.0115,
    "SMH": 0.0045,
    "SOXX": 0.0065,
    "IBIT": 0.0000,
    "SPCX": 0.0000,
    "AAPL": 0.0045,
    "AMD": 0.0000,
    "AMZN": 0.0000,
    "ANT": 0.0000,
    "AVGO": 0.0110,
    "GOOGL": 0.0045,
    "INTC": 0.0000,
    "META": 0.0035,
    "MSFT": 0.0070,
    "MU": 0.0045,
    "NVDA": 0.0003,
    "PLTR": 0.0000,
    "TSLA": 0.0000,
    "TSM": 0.0135,
    "VST": 0.0060,
}


def risk_free_rate(T: float) -> float:
    """Linearly interpolate annualized continuous risk-free rate r(T)."""
    if T <= RISK_FREE_CURVE[0][0]:
        return RISK_FREE_CURVE[0][1]
    for i in range(1, len(RISK_FREE_CURVE)):
        t0, r0 = RISK_FREE_CURVE[i - 1]
        t1, r1 = RISK_FREE_CURVE[i]
        if T <= t1:
            frac = (T - t0) / (t1 - t0)
            return r0 + frac * (r1 - r0)
    return RISK_FREE_CURVE[-1][1]


def dividend_yield(symbol: str) -> float:
    return DIVIDEND_YIELDS.get(symbol.upper(), 0.0)


def is_european_option(symbol: str) -> bool:
    return symbol.upper() in EUROPEAN_INDEX_SYMBOLS


def D(val) -> Optional[Decimal]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    try:
        return Decimal(str(val))
    except (InvalidOperation, ValueError):
        return None


def _gcd_list(nums: Sequence[int]) -> int:
    vals = [abs(int(n)) for n in nums if int(n) != 0]
    if not vals:
        return 1
    return reduce(gcd, vals)


def parse_time_to_ms(time_str: str) -> int:
    parts = time_str.strip().split(":")
    h = int(parts[0])
    m = int(parts[1])
    sec_parts = parts[2].split(".")
    s = int(sec_parts[0])
    ms = int(sec_parts[1].ljust(3, "0")[:3]) if len(sec_parts) > 1 else 0
    return ((h * 3600 + m * 60 + s) * 1000) + ms


def parse_ticket_prev_oi(full_text: str) -> Dict[int, Tuple[Optional[int], Optional[int]]]:
    if not isinstance(full_text, str):
        return {}
    lines = full_text.splitlines()
    out: Dict[int, Tuple[Optional[int], Optional[int]]] = {}
    leg_idx = -1
    for line in lines:
        s = line.strip()
        if s.startswith(("🟢", "🔴", "⚪")):
            leg_idx += 1
            out[leg_idx] = (None, None)
        elif leg_idx >= 0 and ("Day Vol" in s or "Prev OI" in s):
            dv = poi = None
            m_dv = re.search(r"Day Vol\s+([\d,]+)", s)
            if m_dv:
                dv = int(m_dv.group(1).replace(",", ""))
            m_oi = re.search(r"Prev OI\s+([\d,]+)", s)
            if m_oi:
                poi = int(m_oi.group(1).replace(",", ""))
            out[leg_idx] = (dv, poi)
    return out


# =============================================================================
# 3. Exact Settlement Time & Time-to-Expiry (AM/PM & Early Close)
# =============================================================================

def is_third_friday(d: datetime) -> bool:
    return d.weekday() == 4 and 15 <= d.day <= 21


def extract_opra_root(contract_symbol: str) -> str:
    m = re.match(r"^([A-Z]+)", str(contract_symbol).strip().upper())
    return m.group(1) if m else ""


def get_settlement_info(
    underlying: str, contract_symbol: str, exp_date: str
) -> Tuple[datetime, str]:
    """
    Determine exact ET settlement datetime and settlement label (AM vs PM):
    - Standard monthly SPX/NDX/RUT (root without W/P) on 3rd Friday => AM-settled 09:30 ET.
    - Weekly/daily/EOM SPXW/NDXP/RUTW or non-3rd-Friday => PM-settled at market close.
    - ETFs close at 13:15 ET on early-close dates (e.g. 2026-12-24), 16:15 ET normally.
    - Equities & PM-settled index close at 13:00 ET on early-close dates, 16:00 ET normally.
    """
    d_ex = datetime.strptime(exp_date, "%Y-%m-%d")
    u = underlying.upper()
    root = extract_opra_root(contract_symbol)

    # AM-settled European index standard monthly
    if u in ("SPX", "NDX", "RUT") and root == u and is_third_friday(d_ex):
        return d_ex.replace(hour=9, minute=30, second=0, microsecond=0), "AM_0930"

    early = exp_date in EARLY_CLOSE_DATES
    if u in ETF_SYMBOLS:
        if early:
            return d_ex.replace(hour=13, minute=15, second=0, microsecond=0), "PM_1315_EARLY"
        return d_ex.replace(hour=16, minute=15, second=0, microsecond=0), "PM_1615"
    else:
        if early:
            return d_ex.replace(hour=13, minute=0, second=0, microsecond=0), "PM_1300_EARLY"
        return d_ex.replace(hour=16, minute=0, second=0, microsecond=0), "PM_1600"


def compute_exact_time_to_expiry(
    trade_date: str,
    trade_time: str,
    underlying: str,
    contract_symbol: str,
    exp_date: str,
) -> Tuple[float, str]:
    """Return (T_years, settlement_label) with millisecond precision and 60s floor."""
    d_tr = datetime.strptime(trade_date, "%Y-%m-%d")
    ms = parse_time_to_ms(trade_time)
    trade_dt = d_tr + timedelta(milliseconds=ms)
    settle_dt, settle_label = get_settlement_info(underlying, contract_symbol, exp_date)
    rem_sec = max(60.0, (settle_dt - trade_dt).total_seconds())
    return rem_sec / (365.0 * 86400.0), settle_label


# =============================================================================
# 2. Exact Decimal Net-Price Engine
# =============================================================================

@dataclass
class NetPriceResult:
    net_price: Optional[Decimal]
    net_bid: Optional[Decimal]
    net_ask: Optional[Decimal]
    at: Optional[Decimal]
    zone: str  # "HIGH", "LOW", "MID", "OUTSIDE", "NO_QUOTE"
    boundary_sensitive: bool


def compute_decimal_net_price(
    legs: Sequence[dict],
    signed_ratios: Sequence[int],
) -> NetPriceResult:
    if len(legs) != len(signed_ratios) or not legs:
        return NetPriceResult(None, None, None, None, "NO_QUOTE", False)

    net_price = Decimal("0")
    net_bid = Decimal("0")
    net_ask = Decimal("0")

    for leg, q_raw in zip(legs, signed_ratios):
        q = Decimal(int(q_raw))
        p = D(leg.get("price"))
        b = D(leg.get("bid"))
        a = D(leg.get("ask"))
        if p is None or b is None or a is None or b <= 0 or a <= b:
            return NetPriceResult(None, None, None, None, "NO_QUOTE", False)
        net_price += q * p
        if q > 0:
            net_bid += q * b
            net_ask += q * a
        else:
            net_bid += q * a
            net_ask += q * b

    spread = net_ask - net_bid
    if spread <= Decimal("0"):
        return NetPriceResult(net_price, net_bid, net_ask, None, "NO_QUOTE", False)

    at = (net_price - net_bid) / spread
    if at < AT_OUTSIDE_LOW or at > AT_OUTSIDE_HIGH:
        zone = "OUTSIDE"
    elif at >= AT_ASK_THRESHOLD:
        zone = "HIGH"
    elif at <= AT_BID_THRESHOLD:
        zone = "LOW"
    else:
        zone = "MID"

    boundary = (
        abs(at - AT_BID_THRESHOLD) <= BOUNDARY_EPS
        or abs(at - AT_ASK_THRESHOLD) <= BOUNDARY_EPS
    )
    return NetPriceResult(net_price, net_bid, net_ask, at, zone, boundary)


def compute_single_leg_w(leg: dict) -> Tuple[Optional[Decimal], str, bool]:
    p = D(leg.get("price"))
    b = D(leg.get("bid"))
    a = D(leg.get("ask"))
    if p is None or b is None or a is None or b <= 0 or a <= b:
        return None, "NO_QUOTE", False
    w = (p - b) / (a - b)
    if w < AT_OUTSIDE_LOW or w > AT_OUTSIDE_HIGH:
        zone = "OUTSIDE"
    elif w >= AT_ASK_THRESHOLD:
        zone = "HIGH"
    elif w <= AT_BID_THRESHOLD:
        zone = "LOW"
    else:
        zone = "MID"
    boundary = (
        abs(w - AT_BID_THRESHOLD) <= BOUNDARY_EPS
        or abs(w - AT_ASK_THRESHOLD) <= BOUNDARY_EPS
    )
    return w, zone, boundary


# =============================================================================
# 6. European BSM & American CRR Binomial Pricing + Greeks Engine
# =============================================================================

def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bsm_european_price(
    right: str, S: float, K: float, T: float, r: float, q: float, sigma: float
) -> float:
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return max(0.0, (S - K) if right == "C" else (K - S))
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    if right == "C":
        return S * disc_q * _norm_cdf(d1) - K * disc_r * _norm_cdf(d2)
    return K * disc_r * _norm_cdf(-d2) - S * disc_q * _norm_cdf(-d1)


def bsm_european_greeks(
    right: str, S: float, K: float, T: float, r: float, q: float, sigma: float
) -> Dict[str, float]:
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    pdf_d1 = _norm_pdf(d1)

    if right == "C":
        delta = disc_q * _norm_cdf(d1)
        theta_ann = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_T)
            - r * K * disc_r * _norm_cdf(d2)
            + q * S * disc_q * _norm_cdf(d1)
        )
    else:
        delta = disc_q * (_norm_cdf(d1) - 1.0)
        theta_ann = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_T)
            + r * K * disc_r * _norm_cdf(-d2)
            - q * S * disc_q * _norm_cdf(-d1)
        )

    gamma = (disc_q * pdf_d1) / (S * sigma * sqrt_T)
    vega_per_1pct = (S * disc_q * pdf_d1 * sqrt_T) / 100.0
    theta_per_day = theta_ann / 365.0
    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega_per_1pct,
        "theta": theta_per_day,
    }


def crr_american_price(
    right: str,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    steps: int = CRR_STEPS,
) -> float:
    """Cox-Ross-Rubinstein binomial tree for American options (NumPy vectorized)."""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return max(0.0, (S - K) if right == "C" else (K - S))
    # American Call with q == 0 has no optimal early exercise => equals European BSM
    if right == "C" and q <= 1e-12:
        return bsm_european_price(right, S, K, T, r, q, sigma)

    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    growth = math.exp((r - q) * dt)
    p = (growth - d) / (u - d)
    if not (0.0 <= p <= 1.0):
        # Fallback to BSM if extreme dt/sigma makes risk-neutral prob leave [0,1]
        return bsm_european_price(right, S, K, T, r, q, sigma)
    q_prob = 1.0 - p

    j = np.arange(steps + 1, dtype=np.float64)
    ST = S * (u ** j) * (d ** (steps - j))
    if right == "C":
        V = np.maximum(ST - K, 0.0)
    else:
        V = np.maximum(K - ST, 0.0)

    # Precompute u/d powers for early exercise check
    for i in range(steps - 1, -1, -1):
        V = disc * (p * V[1:] + q_prob * V[:-1])
        # Stock prices at step i
        S_i = S * (u ** np.arange(i + 1, dtype=np.float64)) * (d ** (i - np.arange(i + 1, dtype=np.float64)))
        if right == "C":
            intrinsic = np.maximum(S_i - K, 0.0)
        else:
            intrinsic = np.maximum(K - S_i, 0.0)
        V = np.maximum(V, intrinsic)
    return float(V[0])


def crr_american_greeks(
    right: str,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    steps: int = CRR_STEPS,
) -> Dict[str, float]:
    """Finite-difference Greeks on the American CRR model."""
    if right == "C" and q <= 1e-12:
        return bsm_european_greeks(right, S, K, T, r, q, sigma)

    dS = max(1e-3, 0.005 * S)
    v0 = crr_american_price(right, S, K, T, r, q, sigma, steps)
    v_up = crr_american_price(right, S + dS, K, T, r, q, sigma, steps)
    v_dn = crr_american_price(right, S - dS, K, T, r, q, sigma, steps)
    delta = (v_up - v_dn) / (2.0 * dS)
    gamma = (v_up - 2.0 * v0 + v_dn) / (dS * dS)

    dsigma = 0.005  # 0.5% vol bump
    v_sig_up = crr_american_price(right, S, K, T, r, q, sigma + dsigma, steps)
    v_sig_dn = crr_american_price(right, S, K, T, r, q, max(1e-4, sigma - dsigma), steps)
    vega_per_1pct = ((v_sig_up - v_sig_dn) / (2.0 * dsigma)) / 100.0

    dt_day = min(1.0 / 365.0, 0.5 * T)
    if T - dt_day > 1e-6:
        v_t = crr_american_price(right, S, K, T - dt_day, r, q, sigma, steps)
        theta_per_day = (v_t - v0) / (dt_day * 365.0)
    else:
        theta_per_day = 0.0

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega_per_1pct,
        "theta": theta_per_day,
    }


def solve_implied_vol(
    right: str,
    price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    european: bool,
) -> Optional[float]:
    if S is None or K is None or price is None or S <= 0 or K <= 0 or T <= 0 or price <= 0:
        return None

    if european:
        disc_q = math.exp(-q * T)
        disc_r = math.exp(-r * T)
        lower_bound = (
            max(0.0, S * disc_q - K * disc_r)
            if right == "C"
            else max(0.0, K * disc_r - S * disc_q)
        )
        pricer = lambda sig: bsm_european_price(right, S, K, T, r, q, sig)
        max_iter = 55
    else:
        lower_bound = max(0.0, (S - K) if right == "C" else (K - S))
        pricer = lambda sig: crr_american_price(right, S, K, T, r, q, sig, CRR_STEPS)
        max_iter = 32

    if price <= lower_bound + 1e-6:
        return None

    lo, hi = 1e-4, 5.0
    p_lo = pricer(lo)
    p_hi = pricer(hi)
    if price < p_lo or price > p_hi:
        return None

    mid = 0.30
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        pm = pricer(mid)
        if abs(pm - price) < 1e-5:
            return mid
        if pm < price:
            lo = mid
        else:
            hi = mid
    return mid


# Cache per-leg Greeks within a run so multi-candidate evaluation is instant!
def compute_leg_greeks(
    leg: dict,
    underlying: str,
    spot: Optional[float],
    trade_date: str,
    trade_time: str,
    cache: Optional[dict] = None,
) -> Optional[Dict[str, float]]:
    if spot is None or math.isnan(spot) or spot <= 0:
        return None
    key = (leg["symbol"], trade_date, trade_time, round(float(leg["price"]), 4), round(float(spot), 4))
    if cache is not None and key in cache:
        return cache[key]

    T, settle_label = compute_exact_time_to_expiry(
        trade_date, trade_time, underlying, leg["symbol"], leg["exp"]
    )
    r = risk_free_rate(T)
    q = dividend_yield(underlying)
    euro = is_european_option(underlying)

    iv = solve_implied_vol(
        leg["right"], float(leg["price"]), float(spot), float(leg["strike"]), T, r, q, euro
    )
    if iv is None:
        if cache is not None:
            cache[key] = None
        return None

    if euro:
        g = bsm_european_greeks(leg["right"], float(spot), float(leg["strike"]), T, r, q, iv)
    else:
        g = crr_american_greeks(leg["right"], float(spot), float(leg["strike"]), T, r, q, iv, CRR_STEPS)
    g["iv"] = iv
    g["T"] = T
    g["r"] = r
    g["q"] = q
    g["model"] = "EUROPEAN_BSM" if euro else "AMERICAN_CRR"
    g["settlement"] = settle_label
    if cache is not None:
        cache[key] = g
    return g


def compute_combo_greeks(
    legs: Sequence[dict],
    signed_qtys: Sequence[int],
    underlying: str,
    spot: Optional[float],
    trade_date: str,
    trade_time: str,
    cache: Optional[dict] = None,
) -> Optional[Dict[str, float]]:
    if len(legs) != len(signed_qtys) or not legs:
        return None
    tot_d = tot_g = tot_v = tot_t = 0.0
    for leg, sq in zip(legs, signed_qtys):
        g = compute_leg_greeks(leg, underlying, spot, trade_date, trade_time, cache)
        if g is None:
            return None
        mult = float(sq) * CONTRACT_MULTIPLIER
        tot_d += mult * g["delta"]
        tot_g += mult * g["gamma"]
        tot_v += mult * g["vega"]
        tot_t += mult * g["theta"]
    return {
        "delta": round(tot_d, 2),
        "gamma": round(tot_g, 4),
        "vega": round(tot_v, 2),
        "theta": round(tot_t, 2),
    }


# =============================================================================
# 1. Terminal Payoff Curve & Volatility Curvature Verification
# =============================================================================

def terminal_payoff_at(legs: Sequence[dict], signed_qtys: Sequence[int], S_T: float) -> float:
    """Exact expiration intrinsic payoff (excluding initial premium) at underlying price S_T."""
    val = 0.0
    for L, q in zip(legs, signed_qtys):
        K = float(L["strike"])
        intr = max(0.0, S_T - K) if L["right"] == "C" else max(0.0, K - S_T)
        val += float(q) * intr
    return val


def verify_vol_payoff_curvature(
    legs: Sequence[dict], signed_qtys: Sequence[int]
) -> Tuple[str, float]:
    """
    Evaluate terminal payoff at middle vs outer wings to determine whether
    signed_qtys peaks at the middle (SHORT_VOL / PIN_AT_MIDDLE) or troughs
    at the middle (LONG_VOL / AWAY_FROM_MIDDLE).
    """
    ks = sorted({float(L["strike"]) for L in legs})
    if len(ks) < 3:
        return "UNKNOWN", 0.0
    k_lo, k_hi = ks[0], ks[-1]
    k_mid = 0.5 * (ks[1] + ks[-2]) if len(ks) >= 4 else ks[1]
    span = max(1.0, k_hi - k_lo)
    p_mid = terminal_payoff_at(legs, signed_qtys, k_mid)
    p_lo = terminal_payoff_at(legs, signed_qtys, max(0.01, k_lo - span))
    p_hi = terminal_payoff_at(legs, signed_qtys, k_hi + span)
    curvature = p_mid - 0.5 * (p_lo + p_hi)
    if curvature > 1e-6:
        return "SHORT_VOL / PIN_AT_MIDDLE", curvature
    if curvature < -1e-6:
        return "LONG_VOL / AWAY_FROM_MIDDLE", curvature
    return "FLAT", curvature


# =============================================================================
# 4 & 7. Strategy Template Engine with Per-Candidate Orientations
# =============================================================================

@dataclass
class StructureMatch:
    primary: str
    candidates: List[str]
    ref_signed_qtys: Optional[List[int]]
    candidate_ref_qtys: Dict[str, Optional[List[int]]]
    direction_map: Optional[Tuple[str, str]]  # (if_HIGH_at_ask, if_LOW_at_bid)
    payoff_note: str
    is_cross_expiry: bool = False
    dual_net_straddle: bool = False
    is_complete_structure: bool = True  # False for Orphan, POTENTIAL_BOX, Complex Unmatched
    verify_iron_vol_curvature: bool = False


def _map_sorted_weights(
    legs: Sequence[dict], sorted_indices: Sequence[int], sorted_signs: Sequence[int]
) -> List[int]:
    out = [0] * len(legs)
    for idx, sgn in zip(sorted_indices, sorted_signs):
        out[idx] = int(sgn) * int(legs[idx]["size"])
    return out


def identify_structure(
    legs: Sequence[dict],
    v1_name: str,
    is_stock_tied: bool,
) -> StructureMatch:
    n = len(legs)

    if v1_name == "Combo leg (others not seen)" or (n == 1 and "Combo" in v1_name):
        return StructureMatch(
            "Orphan Combo Leg", ["Orphan Combo Leg"], None, {}, None,
            "Only 1 leg recorded from multi-leg print", False, False, False
        )

    # Requirement 2: Incomplete 2-leg Box => POTENTIAL_BOX / INCOMPLETE / UNCONFIRMED
    if v1_name == "Box (financing)" and n < 4:
        return StructureMatch(
            "POTENTIAL_BOX", ["POTENTIAL_BOX"], None, {}, None,
            f"Ticket labeled Box (financing) but only {n}/4 legs recorded (INCOMPLETE)",
            False, False, False
        )

    # --- 1-Leg ---
    if n == 1:
        r = legs[0]["right"]
        q = [int(legs[0]["size"])]
        if r == "C":
            return StructureMatch(
                "Single Call", ["Single Call"], q, {"Single Call": q},
                ("BULLISH", "BEARISH"), "Long call (+1) vs Short call (-1)"
            )
        return StructureMatch(
            "Single Put", ["Single Put"], q, {"Single Put": q},
            ("BEARISH", "BULLISH"), "Long put (+1) vs Short put (-1)"
        )

    exps = sorted({L["exp"] for L in legs})
    rights = sorted({L["right"] for L in legs})
    strikes = sorted({L["strike"] for L in legs})
    sizes = [int(L["size"]) for L in legs]
    equal_size = (len(set(sizes)) == 1)

    # --- 2-Leg ---
    if n == 2:
        if len(exps) == 2:
            idx_e = sorted(range(2), key=lambda i: legs[i]["exp"])
            ref_e = _map_sorted_weights(legs, idx_e, [-1, +1])
            if len(rights) == 1:
                if len(strikes) == 1:
                    if equal_size:
                        return StructureMatch(
                            "Calendar Spread", ["Calendar Spread", "Calendar Roll"],
                            ref_e, {"Calendar Spread": ref_e, "Calendar Roll": ref_e},
                            None, "Same strike, 2 expiries: time spread or roll", True
                        )
                    return StructureMatch(
                        "Ratio Calendar Spread", ["Ratio Calendar Spread"],
                        ref_e, {"Ratio Calendar Spread": ref_e},
                        None, "Unequal size across 2 expiries, same strike", True
                    )
                else:
                    if equal_size:
                        return StructureMatch(
                            "Diagonal Spread", ["Diagonal Spread", "Diagonal Roll"],
                            ref_e, {"Diagonal Spread": ref_e, "Diagonal Roll": ref_e},
                            None, "Different strikes & expiries, same right", True
                        )
                    return StructureMatch(
                        "Ratio Diagonal Spread", ["Ratio Diagonal Spread"],
                        ref_e, {"Ratio Diagonal Spread": ref_e},
                        None, "Unequal size across 2 expiries & 2 strikes", True
                    )
            else:
                c_idx = next(i for i, L in enumerate(legs) if L["right"] == "C")
                p_idx = next(i for i, L in enumerate(legs) if L["right"] == "P")
                q_vol = [int(legs[0]["size"]), int(legs[1]["size"])]
                q_rr = [0, 0]
                q_rr[c_idx], q_rr[p_idx] = int(legs[c_idx]["size"]), -int(legs[p_idx]["size"])
                return StructureMatch(
                    "Cross-Expiry C+P", ["Cross-Expiry C+P", "Multi-Term Volatility"],
                    None, {"Cross-Expiry C+P": q_rr, "Multi-Term Volatility": q_vol},
                    None, "Call and Put on different expiries", True
                )

        # Same-expiry 2-leg
        if len(rights) == 1:
            if len(strikes) == 2:
                idx_s = sorted(range(2), key=lambda i: legs[i]["strike"])
                ref_vert = _map_sorted_weights(legs, idx_s, [+1, -1])
                ref_same = _map_sorted_weights(legs, idx_s, [+1, +1])
                r_name = "Call" if rights[0] == "C" else "Put"
                if equal_size:
                    if v1_name in ("2x Call same side", "2x Put same side"):
                        return StructureMatch(
                            f"2x Same-Side {r_name}",
                            [f"2x Same-Side {r_name}", f"Vertical {r_name} Spread"],
                            ref_same,
                            {f"2x Same-Side {r_name}": ref_same, f"Vertical {r_name} Spread": ref_vert},
                            ("BULLISH", "BEARISH") if rights[0] == "C" else ("BEARISH", "BULLISH"),
                            "Two same-right strikes traded on same side"
                        )
                    return StructureMatch(
                        f"Vertical {r_name} Spread", [f"Vertical {r_name} Spread"],
                        ref_vert, {f"Vertical {r_name} Spread": ref_vert},
                        ("BULLISH", "BEARISH"),
                        "Buy low strike / Sell high strike => bullish terminal payoff"
                    )
                else:
                    return StructureMatch(
                        f"{r_name} Ratio Spread", [f"{r_name} Ratio Spread"],
                        ref_vert, {f"{r_name} Ratio Spread": ref_vert},
                        None, "Unequal contract sizes across 2 strikes"
                    )
            return StructureMatch("2-Leg Same-Strike", ["2-Leg Same-Strike"], None, {}, None, "Duplicate strike")

        # Same-expiry 1 Call + 1 Put
        if len(rights) == 2:
            c_idx = next(i for i, L in enumerate(legs) if L["right"] == "C")
            p_idx = next(i for i, L in enumerate(legs) if L["right"] == "P")
            q_vol = [0, 0]
            q_vol[c_idx], q_vol[p_idx] = int(legs[c_idx]["size"]), int(legs[p_idx]["size"])
            q_rr = [0, 0]
            q_rr[c_idx], q_rr[p_idx] = int(legs[c_idx]["size"]), -int(legs[p_idx]["size"])
            if is_stock_tied:
                if len(strikes) == 1 and equal_size:
                    return StructureMatch(
                        "Conversion / Reversal", ["Conversion / Reversal"],
                        q_rr, {"Conversion / Reversal": q_rr},
                        None, "Same-strike C+P tied to stock (arbitrage/financing)"
                    )
                return StructureMatch(
                    "Collar", ["Collar", "Stock-Tied Risk Reversal"],
                    q_rr, {"Collar": q_rr, "Stock-Tied Risk Reversal": q_rr},
                    None, "Different-strike C+P tied to stock"
                )
            if not equal_size:
                return StructureMatch(
                    "Ratio Straddle/Strangle", ["Ratio Straddle/Strangle"],
                    q_vol, {"Ratio Straddle/Strangle": q_vol},
                    None, "Unequal Call/Put contract sizes"
                )
            if len(strikes) == 1:
                return StructureMatch(
                    "Straddle / Synthetic", ["Straddle", "Synthetic Forward"],
                    None, {"Straddle": q_vol, "Synthetic Forward": q_rr},
                    None, "Requires dual Vol (C+P) and RR (C-P) disambiguation",
                    False, dual_net_straddle=True
                )
            return StructureMatch(
                "Strangle / Risk Reversal", ["Strangle", "Risk Reversal"],
                None, {"Strangle": q_vol, "Risk Reversal": q_rr},
                None, "Requires dual Vol (C+P) and RR (C-P) disambiguation",
                False, dual_net_straddle=True
            )

    # --- 3-Leg ---
    if n == 3:
        if len(exps) == 1 and len(rights) == 1 and len(strikes) == 3:
            idx_s = sorted(range(3), key=lambda i: legs[i]["strike"])
            k1, k2, k3 = [legs[i]["strike"] for i in idx_s]
            q1, q2, q3 = [int(legs[i]["size"]) for i in idx_s]
            g = _gcd_list([q1, q2, q3])
            r1, r2, r3 = q1 // g, q2 // g, q3 // g
            sym_wings = abs((k2 - k1) - (k3 - k2)) < 1e-6
            r_name = "Call" if rights[0] == "C" else "Put"

            if (r1, r2, r3) == (1, 2, 1):
                ref_q = _map_sorted_weights(legs, idx_s, [+1, -1, +1])
                name = f"{r_name} Butterfly" if sym_wings else f"Broken Wing {r_name} Butterfly"
                return StructureMatch(
                    name, [name], ref_q, {name: ref_q},
                    ("SHORT_VOL / PIN_AT_MIDDLE", "LONG_VOL / AWAY_FROM_MIDDLE"),
                    f"1:-2:1 butterfly (wings {k2-k1:g} vs {k3-k2:g}); +1,-2,+1 peaks at K2",
                    verify_iron_vol_curvature=True
                )
            if (r1, r2, r3) == (1, 1, 1):
                # Two candidate orientations: (+1, -1, -1) long-low tree vs (-1, -1, +1) long-high tree
                q_lo = _map_sorted_weights(legs, idx_s, [+1, -1, -1])
                q_hi = _map_sorted_weights(legs, idx_s, [-1, -1, +1])
                c1 = f"Christmas Tree ({r_name} 1-1-1 Ladder)"
                c2 = f"3-Strike {r_name} Ladder"
                return StructureMatch(
                    c1, [c1, c2], None, {c1: q_lo, c2: q_hi},
                    None, "1:1:1 three-strike same-right ladder"
                )
            q_bfly = _map_sorted_weights(legs, idx_s, [+1, -1, +1])
            q_tree = _map_sorted_weights(legs, idx_s, [+1, -1, -1])
            c1 = f"Ratio {r_name} Butterfly"
            c2 = f"Christmas Tree ({r_name})"
            return StructureMatch(
                c1, [c1, c2], None, {c1: q_bfly, c2: q_tree},
                None, f"3-strike same-right ratio {r1}:{r2}:{r3}"
            )

        if len(exps) == 1 and len(rights) == 2 and len(strikes) == 3 and equal_size:
            idx_s = sorted(range(3), key=lambda i: legs[i]["strike"])
            q_sg = _map_sorted_weights(legs, idx_s, [-1, +1, -1])
            if is_stock_tied:
                return StructureMatch(
                    "Collar (3-Leg)", ["Collar (3-Leg)", "Seagull"],
                    None, {"Collar (3-Leg)": q_sg, "Seagull": q_sg},
                    None, "3-strike C+P tied to stock"
                )
            return StructureMatch(
                "Seagull", ["Seagull"], q_sg, {"Seagull": q_sg},
                None, "3-strike same-expiry C+P seagull"
            )

        cp_pairs = defaultdict(list)
        for i, L in enumerate(legs):
            cp_pairs[(L["exp"], L["strike"])].append((i, L["right"], L["size"]))
        synth_key = next(
            (k for k, v in cp_pairs.items() if len(v) == 2 and {x[1] for x in v} == {"C", "P"} and v[0][2] == v[1][2]),
            None,
        )
        if synth_key is not None:
            pair_idxs = {x[0] for x in cp_pairs[synth_key]}
            q_syn = [0, 0, 0]
            for idx, rgt, sz in cp_pairs[synth_key]:
                q_syn[idx] = +int(sz) if rgt == "C" else -int(sz)
            third = next(i for i in range(3) if i not in pair_idxs)
            q_syn[third] = +int(legs[third]["size"])
            if len(exps) == 1:
                return StructureMatch(
                    "Synthetic-Hedged Option (Same-Expiry)",
                    ["Synthetic-Hedged Option", "Conversion / Reversal + Wing"],
                    None, {"Synthetic-Hedged Option": q_syn, "Conversion / Reversal + Wing": q_syn},
                    None, "Same-strike C+P synthetic paired with 3rd option leg"
                )
            return StructureMatch(
                "Synthetic-Hedged Option (Cross-Expiry)",
                ["Synthetic-Hedged Option (Cross-Expiry)", "Multi-Term Delta-Hedged Option"],
                None,
                {"Synthetic-Hedged Option (Cross-Expiry)": q_syn, "Multi-Term Delta-Hedged Option": q_syn},
                None, "Same-strike C+P synthetic paired with option on another expiry", True
            )

        if len(exps) >= 2 and len(rights) == 1:
            idx_e = sorted(range(3), key=lambda i: (legs[i]["exp"], legs[i]["strike"]))
            q_lad = _map_sorted_weights(legs, idx_e, [-1, +1, +1])
            if len(strikes) == 1:
                return StructureMatch(
                    "Calendar Roll Ladder", ["Calendar Roll Ladder", "Calendar Spread"],
                    None, {"Calendar Roll Ladder": q_lad, "Calendar Spread": q_lad},
                    None, "Same strike across multiple expiries", True
                )
            return StructureMatch(
                "Multi-Expiry Diagonal", ["Multi-Expiry Diagonal", "Calendar Roll"],
                None, {"Multi-Expiry Diagonal": q_lad, "Calendar Roll": q_lad},
                None, "3-leg same-right across multiple expiries", True
            )

        if len(exps) >= 2 and len(rights) == 2:
            return StructureMatch(
                "Multi-Term Volatility (3-Leg)",
                ["Multi-Term Volatility (3-Leg)", "Cross-Expiry Complex"],
                None, {}, None, "3-leg C+P across multiple expiries", True
            )

    # --- 4-Leg ---
    if n == 4:
        if len(exps) == 1:
            # Box Spread
            if len(rights) == 2 and len(strikes) == 2:
                c_legs = [i for i, L in enumerate(legs) if L["right"] == "C"]
                p_legs = [i for i, L in enumerate(legs) if L["right"] == "P"]
                if len(c_legs) == 2 and len(p_legs) == 2:
                    if equal_size:
                        c_s = sorted(c_legs, key=lambda i: legs[i]["strike"])
                        p_s = sorted(p_legs, key=lambda i: legs[i]["strike"])
                        ref_q = _map_sorted_weights(legs, [c_s[0], c_s[1], p_s[0], p_s[1]], [+1, -1, -1, +1])
                        return StructureMatch(
                            "Box Spread", ["Box Spread"], ref_q, {"Box Spread": ref_q},
                            None, f"Constant terminal payoff K2-K1 = {strikes[1]-strikes[0]:g}"
                        )
                    return StructureMatch(
                        "Ratio Box / Financing Combo", ["Ratio Box / Financing Combo", "Box Spread"],
                        None, {}, None, "2-strike 2C+2P with unequal leg sizes"
                    )

            # Iron Butterfly (Requirement 1 FIXED: +wings -body => SHORT_VOL / PIN_AT_MIDDLE!)
            if len(rights) == 2 and len(strikes) == 3 and equal_size:
                idx_s = sorted(range(4), key=lambda i: (legs[i]["strike"], legs[i]["right"]))
                ref_q = _map_sorted_weights(legs, idx_s, [+1, -1, -1, +1])
                return StructureMatch(
                    "Iron Butterfly", ["Iron Butterfly"], ref_q, {"Iron Butterfly": ref_q},
                    ("SHORT_VOL / PIN_AT_MIDDLE", "LONG_VOL / AWAY_FROM_MIDDLE"),
                    "Ref [+1 wing_lo, -1 body_P, -1 body_C, +1 wing_hi]: concave peak at middle (Net Gamma<0, Vega<0)",
                    verify_iron_vol_curvature=True
                )

            # Iron Condor (Requirement 1 FIXED: +wings -body => SHORT_VOL / PIN_AT_MIDDLE!)
            if len(rights) == 2 and len(strikes) == 4 and equal_size:
                idx_s = sorted(range(4), key=lambda i: legs[i]["strike"])
                ref_q = _map_sorted_weights(legs, idx_s, [+1, -1, -1, +1])
                return StructureMatch(
                    "Iron Condor", ["Iron Condor"], ref_q, {"Iron Condor": ref_q},
                    ("SHORT_VOL / PIN_AT_MIDDLE", "LONG_VOL / AWAY_FROM_MIDDLE"),
                    "Ref [+1 wing_lo, -1 body_P, -1 body_C, +1 wing_hi]: concave peak at middle (Net Gamma<0, Vega<0)",
                    verify_iron_vol_curvature=True
                )

            # Same-right 4-strike Condor / Broken Wing Condor
            if len(rights) == 1 and len(strikes) == 4 and equal_size:
                idx_s = sorted(range(4), key=lambda i: legs[i]["strike"])
                ks = [legs[i]["strike"] for i in idx_s]
                ref_q = _map_sorted_weights(legs, idx_s, [+1, -1, -1, +1])
                sym = abs((ks[1] - ks[0]) - (ks[3] - ks[2])) < 1e-6
                r_name = "Call" if rights[0] == "C" else "Put"
                if sym:
                    name = f"{r_name} Condor"
                    return StructureMatch(
                        name, [name], ref_q, {name: ref_q},
                        ("SHORT_VOL / PIN_AT_MIDDLE", "LONG_VOL / AWAY_FROM_MIDDLE"),
                        "Symmetric 4-strike condor (+1,-1,-1,+1) peaks at middle",
                        verify_iron_vol_curvature=True
                    )
                else:
                    c1 = f"Broken Wing {r_name} Condor"
                    c2 = f"{r_name} Condor"
                    return StructureMatch(
                        c1, [c1, c2], ref_q, {c1: ref_q, c2: ref_q},
                        ("SHORT_VOL / PIN_AT_MIDDLE", "LONG_VOL / AWAY_FROM_MIDDLE"),
                        f"Asymmetric 4-strike condor (wings {ks[1]-ks[0]:g} vs {ks[3]-ks[2]:g})",
                        verify_iron_vol_curvature=True
                    )

        # 4-leg across 2 expiries
        if len(exps) == 2:
            exp_counts = Counter(L["exp"] for L in legs)
            if sorted(exp_counts.values()) == [2, 2]:
                e_near, e_far = exps[0], exps[1]
                # Jelly Roll vs Straddle Calendar
                if len(rights) == 2 and len(strikes) == 1 and equal_size:
                    q_jr = [
                        (+int(L["size"]) if L["right"] == "C" else -int(L["size"])) if L["exp"] == e_near
                        else (-int(L["size"]) if L["right"] == "C" else +int(L["size"]))
                        for L in legs
                    ]
                    q_sc = [
                        (-int(L["size"]) if L["exp"] == e_near else +int(L["size"]))
                        for L in legs
                    ]
                    return StructureMatch(
                        "Jelly Roll", ["Jelly Roll", "Straddle Calendar"],
                        q_jr, {"Jelly Roll": q_jr, "Straddle Calendar": q_sc},
                        None, "Same strike C+P across 2 expiries: Jelly Roll or Straddle Calendar", True
                    )

                if len(rights) == 1:
                    near_i = sorted([i for i, L in enumerate(legs) if L["exp"] == e_near], key=lambda i: legs[i]["strike"])
                    far_i = sorted([i for i, L in enumerate(legs) if L["exp"] == e_far], key=lambda i: legs[i]["strike"])
                    q_roll = _map_sorted_weights(legs, near_i + far_i, [-1, +1, +1, -1])
                    q_dcal = _map_sorted_weights(legs, near_i + far_i, [-1, -1, +1, +1])
                    if len(strikes) == 2:
                        return StructureMatch(
                            "Vertical Spread Roll", ["Vertical Spread Roll", "Double Calendar"],
                            None, {"Vertical Spread Roll": q_roll, "Double Calendar": q_dcal},
                            None, "Same 2 strikes across 2 expiries", True
                        )
                    if len(strikes) == 4:
                        return StructureMatch(
                            "Vertical Spread Roll", ["Vertical Spread Roll", "Double Diagonal"],
                            None, {"Vertical Spread Roll": q_roll, "Double Diagonal": q_dcal},
                            None, "2 strikes per expiry (4 total)", True
                        )
                    return StructureMatch(
                        "Double Diagonal", ["Double Diagonal", "Vertical Spread Roll"],
                        None, {"Double Diagonal": q_dcal, "Vertical Spread Roll": q_roll},
                        None, "3 strikes across 2 expiries, same right", True
                    )

                if len(rights) == 2:
                    q_cal = [(-int(L["size"]) if L["exp"] == e_near else +int(L["size"])) for L in legs]
                    if len(strikes) == 2:
                        return StructureMatch(
                            "Double Calendar", ["Double Calendar", "Multi-Term Volatility"],
                            None, {"Double Calendar": q_cal, "Multi-Term Volatility": q_cal},
                            None, "C+P across 2 strikes and 2 expiries", True
                        )
                    return StructureMatch(
                        "Double Diagonal", ["Double Diagonal", "Multi-Term Volatility"],
                        None, {"Double Diagonal": q_cal, "Multi-Term Volatility": q_cal},
                        None, "C+P across 3-4 strikes and 2 expiries", True
                    )

        cp_pairs = defaultdict(list)
        for i, L in enumerate(legs):
            cp_pairs[(L["exp"], L["strike"])].append((i, L["right"], L["size"]))
        if any(len(v) == 2 and {x[1] for x in v} == {"C", "P"} for v in cp_pairs.values()):
            return StructureMatch(
                "Multi-Term Volatility (Synthetic-Hedged)",
                ["Multi-Term Volatility (Synthetic-Hedged)", "Complex 4-Leg Institutional"],
                None, {}, None, "4-leg multi-expiry containing synthetic C+P pair", len(exps) >= 2
            )

    return StructureMatch(
        f"Complex Unmatched ({n}-Leg)", [f"Complex Unmatched ({n}-Leg)"],
        None, {}, None,
        f"{n}-leg structure ({len(exps)} exp, {''.join(rights)}, {len(strikes)} strikes)",
        len(exps) >= 2, False, False
    )


# =============================================================================
# OI Validation & Quote Quality Control
# =============================================================================

def evaluate_position_intent(
    legs: Sequence[dict],
    leg_oi_info: Dict[int, Tuple[Optional[int], Optional[int]]],
    structure_primary: str,
    is_cross_expiry: bool,
    trade_date: str,
    oi_post_map: Optional[Dict[str, float]] = None,
) -> Tuple[str, str]:
    if oi_post_map:
        open_votes = close_votes = 0
        for i, L in enumerate(legs):
            prev_oi = leg_oi_info.get(i, (None, None))[1]
            post_oi = oi_post_map.get(L["symbol"])
            if prev_oi is not None and post_oi is not None:
                delta_oi = post_oi - prev_oi
                if delta_oi >= 0.5 * L["size"]:
                    open_votes += 1
                elif delta_oi <= -0.5 * L["size"]:
                    close_votes += 1
        if is_cross_expiry and open_votes > 0 and close_votes > 0:
            return "POTENTIAL_ROLL", "T+1 OI shows near reduction and far increase (auxiliary)"
        if open_votes == len(legs) and open_votes > 0:
            return "POTENTIAL_OPEN", "T+1 OI increased across legs (auxiliary)"
        if close_votes == len(legs) and close_votes > 0:
            return "POTENTIAL_CLOSE", "T+1 OI decreased across legs (auxiliary)"

    if is_cross_expiry and structure_primary in (
        "Vertical Spread Roll", "Calendar Roll", "Calendar Roll Ladder", "Jelly Roll"
    ):
        d_tr = datetime.strptime(trade_date, "%Y-%m-%d")
        min_dte = min((datetime.strptime(L["exp"], "%Y-%m-%d") - d_tr).days for L in legs)
        if min_dte <= 7:
            return "POTENTIAL_ROLL", f"Cross-expiry roll structure with near DTE={min_dte}d (T+1 OI pending)"

    strict_open_legs = known_oi_legs = 0
    for i, L in enumerate(legs):
        _, poi = leg_oi_info.get(i, (None, None))
        if poi is not None:
            known_oi_legs += 1
            if L["size"] > poi:
                strict_open_legs += 1

    if known_oi_legs > 0 and strict_open_legs == known_oi_legs:
        return "POTENTIAL_OPEN", "Trade size > Prev OI (2026-12-22) on all OI-known legs; T+1 OI pending"
    if known_oi_legs > 0:
        return "UNCONFIRMED", "Prev OI (2026-12-22) >= trade size; T+1 OI unavailable"
    return "UNCONFIRMED", "Prev OI missing; T+1 OI unavailable"


def assess_quote_quality(
    legs: Sequence[dict],
    v1_name: str,
    v1_label: str,
    is_single: bool,
) -> Tuple[List[str], bool]:
    flags: Set[str] = set()
    blocking = False

    if v1_name == "Combo leg (others not seen)":
        flags.add("ORPHAN_LEG")
        flags.add("INCOMPLETE")
        blocking = True
    if v1_name == "Box (financing)" and len(legs) < 4:
        flags.add("INCOMPLETE")
        flags.add("INCOMPLETE_BOX_LEGS")
        blocking = True

    all_hows = set()
    all_codes = set()
    for L in legs:
        all_hows |= set(L.get("hows", set()))
        all_codes |= set(L.get("codes", set()))
        b = D(L.get("bid"))
        a = D(L.get("ask"))
        p = D(L.get("price"))
        if b is None or a is None or b <= 0 or a <= b:
            flags.add("NO_QUOTE")
            blocking = True
        else:
            mid = (a + b) / Decimal("2")
            if mid > 0 and (a - b) / mid > WIDE_SPREAD_RATIO:
                flags.add("WIDE_SPREAD")
            if p is not None:
                w = (p - b) / (a - b)
                if w < AT_OUTSIDE_LOW or w > AT_OUTSIDE_HIGH:
                    flags.add("OUTSIDE_NBBO")
                    blocking = True

    if any("STOCK-TIED" in str(h) for h in all_hows) or bool(all_codes & STOCK_TIED_CODES):
        flags.add("STOCK_TIED")
        blocking = True
    if bool(all_codes & LATE_CODES):
        flags.add("LATE")
        blocking = True
    if any("FLOOR" in str(h) or "CROSS" in str(h) for h in all_hows) or bool(all_codes & FLOOR_CODES):
        flags.add("FLOOR_OR_CROSS")
    if any("AUCTION" in str(h) for h in all_hows) or bool(all_codes & AUCTION_CODES):
        flags.add("AUCTION")

    flags.add("QUOTE_TS_NA")

    if is_single and v1_label == "UNCLEAR" and not blocking:
        _, z, _ = compute_single_leg_w(legs[0])
        if z in ("HIGH", "LOW"):
            flags.add("LIKELY_STALE_QUOTE")
            blocking = True

    return sorted(flags), blocking


def run_split_order_study(ticket_records: List[dict]) -> Dict[str, dict]:
    buckets = defaultdict(list)
    for rec in ticket_records:
        key = (rec["Symbol"], rec["_contracts_key"], rec["_ratio_key"])
        buckets[key].append(rec)
    for key in buckets:
        buckets[key].sort(key=lambda r: r["_time_ms"])

    summary: Dict[str, dict] = {}
    for win_ms in SPLIT_WINDOWS_MS:
        clusters = []
        for _, items in buckets.items():
            if len(items) < 2:
                continue
            cur = [items[0]]
            for nxt in items[1:]:
                prev = cur[-1]
                dt = nxt["_time_ms"] - prev["_time_ms"]
                price_ok = all(
                    abs(p1 - p2) <= max(0.05, 0.005 * max(p1, p2))
                    for p1, p2 in zip(prev["_leg_prices"], nxt["_leg_prices"])
                )
                code_ok = bool(prev["_codes"] & nxt["_codes"]) or (not prev["_codes"] and not nxt["_codes"])
                how_ok = (prev["_hows"] == nxt["_hows"])
                if 0 <= dt <= win_ms and price_ok and code_ok and how_ok:
                    cur.append(nxt)
                else:
                    if len(cur) >= 2:
                        clusters.append(cur)
                    cur = [nxt]
            if len(cur) >= 2:
                clusters.append(cur)

        tickets_in_clusters = sum(len(c) for c in clusters)
        notional_in_clusters = sum(sum(r["Notional"] for r in c) for c in clusters)
        summary[f"{win_ms}ms"] = {
            "window_ms": win_ms,
            "cluster_count": len(clusters),
            "tickets_in_clusters": tickets_in_clusters,
            "pct_of_all_tickets": round(100.0 * tickets_in_clusters / len(ticket_records), 2),
            "total_notional": round(notional_in_clusters, 2),
        }
    return summary


# =============================================================================
# Main V2.1 Benchmark Pipeline
# =============================================================================

def run_benchmark(base_dir: str = "/tmp/opt_eval/") -> dict:
    assert RESEARCH_MODE is True and PRODUCTION_WEIGHT == 0.0

    G = pickle.load(open(os.path.join(base_dir, "groups.pkl"), "rb"))["groups"]
    ct = pd.read_pickle(os.path.join(base_dir, "ct.pkl"))
    st = pd.read_pickle(os.path.join(base_dir, "st.pkl"))
    tr = pd.read_pickle(os.path.join(base_dir, "trades.pkl"))
    tk = pd.read_csv(os.path.join(base_dir, "tickets.csv"))
    v1_1_df = pd.read_csv(os.path.join(base_dir, "results.csv"))

    tk["v1_dir"] = tk["标注"].str.split("|").str[0].str.strip()
    v1_counts = tk["v1_dir"].value_counts().to_dict()
    expected_v1 = {
        "UNCLEAR": 1284, "BEARISH": 107, "NEUTRAL": 91, "BULLISH": 83,
        "LONG VOL": 8, "SHORT VOL": 4, "AWAY FROM MIDDLE": 1, "PIN AT MIDDLE": 1,
    }
    assert v1_counts == expected_v1, f"V1 baseline mismatch: {v1_counts}"

    v1_1_map = {
        (r["代码"], r["时间"], r["单子"], float(r["money"])): r["after"]
        for _, r in v1_1_df.iterrows()
    }

    greeks_cache: dict = {}
    records: List[dict] = []
    ticket_id = 0

    def process_one(row, legs: List[dict], is_single: bool):
        nonlocal ticket_id
        ticket_id += 1
        sym = row["代码"]
        tm = row["时间"]
        dt_str = row["日期"]
        v1_name = row["单子"]
        v1_label = row["dir"]
        notional = float(row["合计金额"])
        spot = float(row["现价"]) if pd.notna(row["现价"]) else None
        v1_1_label = v1_1_map.get((sym, tm, v1_name, notional), "")

        q_flags, q_blocking = assess_quote_quality(legs, v1_name, v1_label, is_single)
        is_stock_tied = "STOCK_TIED" in q_flags
        sm = identify_structure(legs, v1_name, is_stock_tied)

        np_res = NetPriceResult(None, None, None, None, "NO_QUOTE", False)
        aggressor = "INDETERMINATE"
        direction = "UNCONFIRMED"
        confidence = "NONE"
        evidence_parts = [sm.payoff_note]
        resolved_signed_qtys: Optional[List[int]] = None

        if q_blocking:
            evidence_parts.append(f"Blocked by quality: {','.join(f for f in q_flags if f != 'QUOTE_TS_NA')}")
            # Requirement 2: POTENTIAL_BOX stays UNCONFIRMED (NOT NEUTRAL_STRUCTURE!)
            if sm.primary in ("Box Spread", "Conversion / Reversal", "Jelly Roll"):
                direction = "NEUTRAL_STRUCTURE"
        elif sm.dual_net_straddle:
            c_idx = next(i for i, L in enumerate(legs) if L["right"] == "C")
            p_idx = next(i for i, L in enumerate(legs) if L["right"] == "P")
            sz = int(legs[c_idx]["size"])
            vol_q = [0, 0]
            vol_q[c_idx], vol_q[p_idx] = sz, sz
            rr_q = [0, 0]
            rr_q[c_idx], rr_q[p_idx] = sz, -sz
            np_vol = compute_decimal_net_price(legs, vol_q)
            np_rr = compute_decimal_net_price(legs, rr_q)
            vol_dec = np_vol.zone in ("HIGH", "LOW")
            rr_dec = np_rr.zone in ("HIGH", "LOW")
            if vol_dec and np_rr.zone == "MID":
                np_res = np_vol
                aggressor = "BUY_PACKAGE" if np_vol.zone == "HIGH" else "SELL_PACKAGE"
                direction = "LONG_VOL" if np_vol.zone == "HIGH" else "SHORT_VOL"
                resolved_signed_qtys = vol_q if np_vol.zone == "HIGH" else [-x for x in vol_q]
                sm.primary = "Straddle" if len({L["strike"] for L in legs}) == 1 else "Strangle"
                sm.candidates = [sm.primary]
                evidence_parts.append(f"Vol AT={np_vol.at:.4f} decisive, RR AT={np_rr.at:.4f} mid")
            elif rr_dec and np_vol.zone == "MID":
                np_res = np_rr
                aggressor = "BUY_PACKAGE" if np_rr.zone == "HIGH" else "SELL_PACKAGE"
                direction = "BULLISH" if np_rr.zone == "HIGH" else "BEARISH"
                resolved_signed_qtys = rr_q if np_rr.zone == "HIGH" else [-x for x in rr_q]
                sm.primary = "Synthetic Forward" if len({L["strike"] for L in legs}) == 1 else "Risk Reversal"
                sm.candidates = [sm.primary]
                evidence_parts.append(f"RR AT={np_rr.at:.4f} decisive, Vol AT={np_vol.at:.4f} mid")
            elif np_vol.zone == "MID" and np_rr.zone == "MID":
                np_res = np_vol
                aggressor = "MID"
                direction = "UNCONFIRMED"
                evidence_parts.append(f"Both Vol AT={np_vol.at:.4f} and RR AT={np_rr.at:.4f} at mid")
            else:
                np_res = np_vol
                aggressor = "INDETERMINATE"
                direction = "UNCONFIRMED"
                evidence_parts.append(f"Dual-net conflict/outside (Vol={np_vol.zone}, RR={np_rr.zone})")
        elif sm.ref_signed_qtys is not None:
            np_res = compute_decimal_net_price(legs, sm.ref_signed_qtys)
            if np_res.zone in ("HIGH", "LOW"):
                aggressor = "BUY_PACKAGE" if np_res.zone == "HIGH" else "SELL_PACKAGE"
                resolved_signed_qtys = (
                    list(sm.ref_signed_qtys) if np_res.zone == "HIGH"
                    else [-x for x in sm.ref_signed_qtys]
                )
                if sm.verify_iron_vol_curvature:
                    # Requirement 1: Derive direction directly from terminal payoff curvature!
                    curv_dir, curv_val = verify_vol_payoff_curvature(legs, resolved_signed_qtys)
                    direction = curv_dir
                    evidence_parts.append(
                        f"Decimal AT={np_res.at:.4f} ({aggressor}); payoff_curvature={curv_val:+.2f} => {direction}"
                    )
                elif sm.direction_map:
                    direction = sm.direction_map[0] if np_res.zone == "HIGH" else sm.direction_map[1]
                    evidence_parts.append(f"Decimal AT={np_res.at:.4f} ({aggressor})")
                elif sm.primary in ("Box Spread", "Conversion / Reversal", "Jelly Roll"):
                    direction = "NEUTRAL_STRUCTURE"
                    evidence_parts.append(f"Decimal AT={np_res.at:.4f} ({aggressor}); neutral arbitrage structure")
            elif np_res.zone == "MID":
                aggressor = "MID"
                direction = "NEUTRAL_STRUCTURE" if sm.primary in ("Box Spread", "Jelly Roll") else "UNCONFIRMED"
                evidence_parts.append(f"Decimal AT={np_res.at:.4f} in (0.40, 0.60) => MID")
            else:
                aggressor = "INDETERMINATE"
                direction = "UNCONFIRMED"
                evidence_parts.append(f"Decimal net price {np_res.zone}")
        else:
            evidence_parts.append("No unique net-price orientation for multi-candidate/complex structure")

        # Confidence scoring + Requirement 5: Cap at MEDIUM when QUOTE_TS_NA!
        if aggressor in ("BUY_PACKAGE", "SELL_PACKAGE") and direction != "UNCONFIRMED":
            if np_res.boundary_sensitive:
                confidence = "LOW"
                evidence_parts.append("BOUNDARY_SENSITIVE")
            elif "WIDE_SPREAD" in q_flags or "FLOOR_OR_CROSS" in q_flags or len(sm.candidates) > 1:
                confidence = "MEDIUM"
            else:
                confidence = "HIGH"
        elif aggressor == "MID":
            confidence = "LOW" if np_res.boundary_sensitive else "MEDIUM"
        else:
            confidence = "NONE"

        if "QUOTE_TS_NA" in q_flags and confidence == "HIGH":
            confidence = "MEDIUM"
            evidence_parts.append("Confidence capped at MEDIUM (QUOTE_TS_NA)")

        # Pricing model & settlement info (from first leg)
        pricing_model = "EUROPEAN_BSM" if is_european_option(sym) else "AMERICAN_CRR"
        _, settle_lbl = get_settlement_info(sym, legs[0]["symbol"], legs[0]["exp"])

        # Greeks calculation: direct, conditional, AND Requirement 4 per-candidate!
        net_greeks = cond_long = cond_short = None
        if resolved_signed_qtys is not None:
            net_greeks = compute_combo_greeks(legs, resolved_signed_qtys, sym, spot, dt_str, tm, greeks_cache)
            # Consistency check for Iron Butterfly / Iron Condor / Butterfly / Condor
            if sm.verify_iron_vol_curvature and net_greeks is not None:
                g_sign = "NEG" if net_greeks["gamma"] < 0 else ("POS" if net_greeks["gamma"] > 0 else "ZERO")
                v_sign = "NEG" if net_greeks["vega"] < 0 else ("POS" if net_greeks["vega"] > 0 else "ZERO")
                evidence_parts.append(f"GreeksVerify(Gamma={g_sign},Vega={v_sign})")
        elif sm.ref_signed_qtys is not None:
            cond_long = compute_combo_greeks(legs, sm.ref_signed_qtys, sym, spot, dt_str, tm, greeks_cache)
            cond_short = compute_combo_greeks(legs, [-x for x in sm.ref_signed_qtys], sym, spot, dt_str, tm, greeks_cache)

        # Requirement 4: Per-candidate conditional Greeks whenever len(candidates) > 1
        cand_greeks: Dict[str, dict] = {}
        if len(sm.candidates) > 1:
            for cand_name in sm.candidates:
                cq = sm.candidate_ref_qtys.get(cand_name)
                if cq is not None:
                    gl = compute_combo_greeks(legs, cq, sym, spot, dt_str, tm, greeks_cache)
                    gs = compute_combo_greeks(legs, [-x for x in cq], sym, spot, dt_str, tm, greeks_cache)
                    if gl is not None and gs is not None:
                        cand_greeks[cand_name] = {"if_long": gl, "if_short": gs}
            # Populate primary Cond_Long/Cond_Short from first available candidate if not already set
            if cond_long is None and cand_greeks:
                first_cg = next(iter(cand_greeks.values()))
                cond_long = first_cg["if_long"]
                cond_short = first_cg["if_short"]

        # OI Validation
        leg_oi = parse_ticket_prev_oi(row["完整单子"])
        pos_intent, oi_note = evaluate_position_intent(
            legs, leg_oi, sm.primary, sm.is_cross_expiry, dt_str, oi_post_map=None
        )
        evidence_parts.append(f"OI: {oi_note}")

        # Requirement 7: Structure match tier
        if not sm.is_complete_structure:
            match_tier = "UNRECOGNIZED"
        elif len(sm.candidates) == 1:
            match_tier = "UNIQUE"
        else:
            match_tier = "MULTI_CANDIDATE"

        # Split-order keys
        legs_sorted_sym = sorted(legs, key=lambda L: L["symbol"])
        g_sz = _gcd_list([int(L["size"]) for L in legs_sorted_sym])
        contracts_key = tuple(L["symbol"] for L in legs_sorted_sym)
        ratio_key = tuple(int(L["size"]) // g_sz for L in legs_sorted_sym)
        leg_prices = [float(L["price"]) for L in legs_sorted_sym]
        all_codes = set().union(*(set(L.get("codes", set())) for L in legs))
        all_hows = frozenset().union(*(set(L.get("hows", set())) for L in legs))

        records.append({
            "Ticket_ID": ticket_id,
            "Date": dt_str,
            "Time": tm,
            "Symbol": sym,
            "Notional": notional,
            "Spot": spot,
            "Leg_Count": len(legs),
            "V1_Name": v1_name,
            "V1_Label": v1_label,
            "V1_1_Label": v1_1_label,
            "Pricing_Model": pricing_model,
            "Settlement_Type": settle_lbl,
            "Structure": sm.primary,
            "Candidate_Structures": " | ".join(sm.candidates),
            "Structure_Match_Tier": match_tier,
            "Ambiguous_Structure": len(sm.candidates) > 1,
            "Aggressor": aggressor,
            "Direction": direction,
            "Net_Price": f"{np_res.net_price:.4f}" if np_res.net_price is not None else "",
            "Net_Bid": f"{np_res.net_bid:.4f}" if np_res.net_bid is not None else "",
            "Net_Ask": f"{np_res.net_ask:.4f}" if np_res.net_ask is not None else "",
            "AT": f"{np_res.at:.6f}" if np_res.at is not None else "",
            "Boundary_Sensitive": np_res.boundary_sensitive,
            "Net_Delta": net_greeks["delta"] if net_greeks else None,
            "Net_Gamma": net_greeks["gamma"] if net_greeks else None,
            "Net_Vega": net_greeks["vega"] if net_greeks else None,
            "Net_Theta": net_greeks["theta"] if net_greeks else None,
            "Cond_Long_Delta": cond_long["delta"] if cond_long else None,
            "Cond_Short_Delta": cond_short["delta"] if cond_short else None,
            "Cond_Long_Vega": cond_long["vega"] if cond_long else None,
            "Cond_Short_Vega": cond_short["vega"] if cond_short else None,
            "Candidate_Greeks_JSON": json.dumps(cand_greeks, ensure_ascii=False) if cand_greeks else "",
            "Position_Intent": pos_intent,
            "Confidence": confidence,
            "Evidence": " ; ".join(evidence_parts),
            "Data_Quality": ",".join(q_flags),
            "_time_ms": parse_time_to_ms(tm),
            "_contracts_key": contracts_key,
            "_ratio_key": ratio_key,
            "_leg_prices": leg_prices,
            "_codes": all_codes,
            "_hows": all_hows,
        })

    for _, row in st.iterrows():
        x = tr.loc[int(row["ti"])]
        how = x["成交方式"] if isinstance(x["成交方式"], str) else ""
        leg = {
            "symbol": x["合约"],
            "right": "C" if x["类型"] == "看涨" else "P",
            "strike": float(x["行权价"]),
            "exp": str(x["到期"]),
            "size": int(x["张数"]),
            "price": float(x["价格"]),
            "bid": None if pd.isna(x["买价"]) else float(x["买价"]),
            "ask": None if pd.isna(x["卖价"]) else float(x["卖价"]),
            "codes": {str(x["条件码"])} if pd.notna(x["条件码"]) else set(),
            "hows": {how} if how else set(),
        }
        process_one(row, [leg], is_single=True)

    for _, row in ct.iterrows():
        g = G[int(row["gi"])]
        process_one(row, g["legs"], is_single=False)

    # Save local CSV
    out_cols = [k for k in records[0].keys() if not k.startswith("_")]
    out_csv = os.path.join(base_dir, "v2_1_results.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out_cols)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in out_cols})

    total = len(records)
    tier_counts = Counter(r["Structure_Match_Tier"] for r in records)
    assert sum(tier_counts.values()) == total

    conf_counts = dict(Counter(r["Confidence"] for r in records))
    assert conf_counts.get("HIGH", 0) == 0, f"HIGH confidence must be 0 when QUOTE_TS_NA! Got {conf_counts}"

    split_study = run_split_order_study(records)

    # Iron Butterfly & Iron Condor audit
    iron_recs = [r for r in records if r["Structure"] in ("Iron Butterfly", "Iron Condor")]
    iron_decisive = [r for r in iron_recs if r["Aggressor"] in ("BUY_PACKAGE", "SELL_PACKAGE")]

    summary = {
        "version": "V2.1",
        "research_mode": RESEARCH_MODE,
        "production_weight": PRODUCTION_WEIGHT,
        "total_tickets": total,
        "structure_match_tiers": {
            "unique_count": tier_counts["UNIQUE"],
            "unique_pct": round(100.0 * tier_counts["UNIQUE"] / total, 2),
            "multi_candidate_count": tier_counts["MULTI_CANDIDATE"],
            "multi_candidate_pct": round(100.0 * tier_counts["MULTI_CANDIDATE"] / total, 2),
            "unrecognized_count": tier_counts["UNRECOGNIZED"],
            "unrecognized_pct": round(100.0 * tier_counts["UNRECOGNIZED"] / total, 2),
            "unrecognized_breakdown": dict(
                Counter(r["Structure"] for r in records if r["Structure_Match_Tier"] == "UNRECOGNIZED")
            ),
        },
        "aggressor_counts": dict(Counter(r["Aggressor"] for r in records)),
        "direction_counts": dict(Counter(r["Direction"] for r in records)),
        "confidence_counts": conf_counts,
        "pricing_model_counts": dict(Counter(r["Pricing_Model"] for r in records)),
        "settlement_type_counts": dict(Counter(r["Settlement_Type"] for r in records)),
        "position_intent_counts": dict(Counter(r["Position_Intent"] for r in records)),
        "quality_flag_counts": dict(Counter(
            f for r in records for f in r["Data_Quality"].split(",") if f
        ).most_common()),
        "greeks_summary": {
            "direct_net_greeks": sum(1 for r in records if r["Net_Delta"] is not None),
            "conditional_greeks": sum(1 for r in records if r["Cond_Long_Delta"] is not None),
            "multi_candidate_per_cand_greeks": sum(1 for r in records if r["Candidate_Greeks_JSON"]),
            "mid_with_greeks": sum(1 for r in records if r["Aggressor"] == "MID" and r["Cond_Long_Delta"] is not None),
            "mid_with_abs_cond_delta_ge_1": sum(
                1 for r in records
                if r["Aggressor"] == "MID" and r["Cond_Long_Delta"] is not None and abs(r["Cond_Long_Delta"]) >= 1.0
            ),
        },
        "iron_audit": {
            "total_iron_tickets": len(iron_recs),
            "decisive_iron_tickets": len(iron_decisive),
            "decisive_breakdown": [
                {
                    "Symbol": r["Symbol"], "Time": r["Time"], "Structure": r["Structure"],
                    "AT": r["AT"], "Aggressor": r["Aggressor"], "Direction": r["Direction"],
                    "Net_Gamma": r["Net_Gamma"], "Net_Vega": r["Net_Vega"],
                }
                for r in iron_decisive
            ],
        },
        "split_order_study": split_study,
    }

    with open(os.path.join(base_dir, "v2_1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    s = run_benchmark()
    print(json.dumps(s, ensure_ascii=False, indent=2))
