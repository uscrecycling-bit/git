"""SQRC V3.1 Stage 2 — G-MATH02 V0.2: Options Mathematics Research Module.

Upgrades V0.1 with full mathematical rigor addressing ChatGPT Issue #283 static
review (comment 8069930478) and SQRC V3.1 Stage 2 Task 2 requirements:
1. BSM analytical pricing & 1st/2nd/3rd-order Greeks with exact zero-vol/zero-T
   ITM analytical limits (non-zero Theta/Rho/Charm when applicable) and explicit
   ATM singular-Greek flagging (None + singular_greek=True, NEVER 0.0).
2. Structured IV solver (IVSolveResult) with finite-input validation, strict BSM
   no-arbitrage bound enforcement, convergence residual tracking, and zero silent
   fallback on max_iter exhaustion.
3. Heston (1993) Albrecher-trap-free + Lewis (2001) quadrature pricer with
   independent dual-quadrature refinement & Full-Truncation antithetic Monte Carlo
   benchmarks plus long-maturity & Feller-violation stress support.
4. SVI (Gatheral 2004/2014) & SABR (Hagan 2002) volatility surface models with
   Durrleman butterfly, Rogers-Lee wing, calendar-spread, Put-Call Parity, and
   SABR extreme-wing negative-density checks + positive-finite output guards.
5. Cboe-aligned GEX / VEX / Charm Exposure Engine with:
   - Exact mathematical box bounds +/- sum_i(|unit_exposure_i| * OI_i) under
     independent N_i in [-OI_i, +OI_i] (illustrative 5 scenarios labeled as such).
   - Strict KNOWN_DEALER_NET validation: |net| <= OI, position_source, PIT
     available_at <= as_of, expiry_scope consistency against actual DTEs, finite
     input & valid enum checks, and blocking of singular ATM contracts.
   - 0DTE intraday trading-clock vs calendar-clock conversion & American equity
     option applicability warnings.
   - HIR with explicit same-window liquidity metadata, UNCALIBRATED thresholds,
     and UNKNOWN_DEPTH status (NEVER classifying unknown depth as absorbable).
6. Strictly causal Volatility Surface x Institutional Capital Flow joint research
   signal (PRODUCTION_WEIGHT = 0.0, UNCALIBRATED) preserving unknown-side flow
   uncertainty bounds.

Governance:
- RESEARCH_MODE = True
- PRODUCTION_WEIGHT = 0.0
- CALIBRATION_STATUS = "UNCALIBRATED"
- Does NOT modify V3.0 framework or frozen O02/O03/O04 modules.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

# =============================================================================
# Governance Constants
# =============================================================================
VERSION: str = "V0.2"
MODULE_ID: str = "SQRC-V3.1-G-MATH02"
RESEARCH_MODE: bool = True
PRODUCTION_WEIGHT: float = 0.0
CALIBRATION_STATUS: str = "UNCALIBRATED"

OptionType = Literal["call", "put"]
ExpiryScopeType = Literal["0DTE_ONLY", "SINGLE_EXPIRY", "MULTI_EXPIRY"]
CounterpartyMode = Literal["KNOWN_DEALER_NET", "UNOBSERVED_ASSUMPTION_ENVELOPE"]
ExpiryClockMode = Literal["TRADING_HOURS_252", "CALENDAR_DAYS_365"]
ExerciseStyle = Literal["EUROPEAN", "AMERICAN"]
IVSolveStatus = Literal[
    "CONVERGED",
    "OUT_OF_ARBITRAGE_BOUNDS",
    "UNCONVERGED",
    "INVALID_INPUT",
]

_VALID_OPTION_TYPES = ("call", "put")
_VALID_EXPIRY_SCOPES = ("0DTE_ONLY", "SINGLE_EXPIRY", "MULTI_EXPIRY")
_VALID_COUNTERPARTY_MODES = ("KNOWN_DEALER_NET", "UNOBSERVED_ASSUMPTION_ENVELOPE")
_VALID_CLOCK_MODES = ("TRADING_HOURS_252", "CALENDAR_DAYS_365")
_VALID_EXERCISE_STYLES = ("EUROPEAN", "AMERICAN")

_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT_2: float = math.sqrt(2.0)
_TIME_EPS: float = 1e-10
_VOL_EPS: float = 1e-10
_ATM_REL_EPS: float = 1e-8

# Precompute 64-point and 128-point Gauss-Legendre nodes/weights on [-1, 1]
_GL_NODES_64, _GL_WEIGHTS_64 = np.polynomial.legendre.leggauss(64)
_GL_NODES_128, _GL_WEIGHTS_128 = np.polynomial.legendre.leggauss(128)


# =============================================================================
# General & PIT Validation Utilities
# =============================================================================
def norm_pdf(x: float) -> float:
    """Standard normal probability density function phi(x)."""
    if abs(x) > 38.0:
        return 0.0
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function Phi(x)."""
    return 0.5 * (1.0 + math.erf(x / _SQRT_2))


def _require_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    return float(value)


def _validate_option_type(option_type: str) -> OptionType:
    if not isinstance(option_type, str):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    ot = option_type.lower().strip()
    if ot not in _VALID_OPTION_TYPES:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    return ot  # type: ignore[return-value]


def _validate_enum(value: str, allowed: Sequence[str], name: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {tuple(allowed)}, got {value!r}")
    return value


def _parse_iso_timestamp(ts: str, name: str) -> datetime:
    if not isinstance(ts, str) or not ts.strip():
        raise ValueError(f"{name} must be a non-empty ISO-8601 timestamp string, got {ts!r}")
    raw = ts.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"{name} is not a valid ISO-8601 timestamp: {ts!r}") from exc
    if dt.tzinfo is None:
        raise ValueError(f"{name} must include timezone offset (e.g. 'Z' or '-05:00'): {ts!r}")
    return dt


def _validate_bsm_inputs(
    spot: float,
    strike: float,
    time_to_expiry: float,
    sigma: float,
) -> None:
    s = _require_finite(spot, "spot")
    k = _require_finite(strike, "strike")
    t = _require_finite(time_to_expiry, "time_to_expiry")
    v = _require_finite(sigma, "sigma")
    if s <= 0.0:
        raise ValueError(f"spot must be > 0, got {spot}")
    if k <= 0.0:
        raise ValueError(f"strike must be > 0, got {strike}")
    if t < 0.0:
        raise ValueError(f"time_to_expiry must be >= 0, got {time_to_expiry}")
    if v < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")


def compute_time_to_expiry_years(
    remaining_trading_minutes: float,
    clock_mode: ExpiryClockMode = "TRADING_HOURS_252",
    trading_minutes_per_day: float = 390.0,
    trading_days_per_year: float = 252.0,
) -> float:
    """Convert intraday remaining minutes to annualized T under explicit 0DTE clock mode.

    - TRADING_HOURS_252: T = remaining_trading_minutes / (trading_minutes_per_day * trading_days_per_year)
    - CALENDAR_DAYS_365: T = remaining_trading_minutes / (365.0 * 24.0 * 60.0)
    """
    _validate_enum(clock_mode, _VALID_CLOCK_MODES, "clock_mode")
    mins = _require_finite(remaining_trading_minutes, "remaining_trading_minutes")
    mpd = _require_finite(trading_minutes_per_day, "trading_minutes_per_day")
    tdpy = _require_finite(trading_days_per_year, "trading_days_per_year")
    if mins < 0.0:
        raise ValueError(f"remaining_trading_minutes must be >= 0, got {mins}")
    if mpd <= 0.0 or tdpy <= 0.0:
        raise ValueError("trading_minutes_per_day and trading_days_per_year must be > 0")
    if clock_mode == "TRADING_HOURS_252":
        return mins / (mpd * tdpy)
    return mins / (365.0 * 24.0 * 60.0)


# =============================================================================
# 1. Black-Scholes-Merton Pricing & Full 1st/2nd/3rd-Order Greeks
# =============================================================================
@dataclass(frozen=True)
class BSMGreeksResult:
    """Full BSM analytical pricing and 1st/2nd/3rd-order Greeks.

    Boundary behavior (V0.2 P0):
    - Strictly ITM at T -> 0 or sigma -> 0: exact analytical limits preserved
      (e.g., ITM Call: Delta=e^{-qT}, Rho=K*T*e^{-rT}, Theta=q*S*e^{-qT}-r*K*e^{-rT},
       Charm=q*e^{-qT}; Gamma=Vega=Vanna=Volga=Speed=Zomma=0.0; singular_greek=False).
    - Strictly OTM at T -> 0 or sigma -> 0: all values and Greeks identically 0.0,
      singular_greek=False.
    - Singular ATM (|S*e^{-qT} - K*e^{-rT}| <= 1e-8 * max(...) at T <= 1e-10 or
      sigma <= 1e-10): singular_greek=True and singular Greeks (Gamma, Vega, Theta,
      Vanna, Charm, Volga, Speed, Zomma) are None (NEVER 0.0).
    """

    option_type: OptionType
    price: float
    delta: float
    gamma: Optional[float]
    vega: Optional[float]
    theta: Optional[float]
    rho: Optional[float]
    vanna: Optional[float]
    charm: Optional[float]
    volga: Optional[float]
    speed: Optional[float]
    zomma: Optional[float]
    d1: Optional[float]
    d2: Optional[float]
    boundary_clamped: bool = False
    singular_greek: bool = False
    boundary_note: str = ""


def bsm_price_and_greeks(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    sigma: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
) -> BSMGreeksResult:
    """Compute analytical BSM price and 1st/2nd/3rd-order Greeks with exact boundary limits."""
    ot = _validate_option_type(option_type)
    _validate_bsm_inputs(spot, strike, time_to_expiry, sigma)
    r = _require_finite(rate, "rate")
    q = _require_finite(dividend_yield, "dividend_yield")

    disc_q = math.exp(-q * time_to_expiry)
    disc_r = math.exp(-r * time_to_expiry)

    # Boundary regime: T -> 0 or sigma -> 0
    if time_to_expiry <= _TIME_EPS or sigma <= _VOL_EPS:
        pv_spot = spot * disc_q
        pv_strike = strike * disc_r
        scale = max(pv_spot, pv_strike, 1e-12)
        rel_gap = (pv_spot - pv_strike) / scale

        # Singular ATM kink: higher-order Greeks diverge (Dirac delta) -> mark None + singular_greek=True
        if abs(rel_gap) <= _ATM_REL_EPS:
            if ot == "call":
                intrinsic = max(pv_spot - pv_strike, 0.0)
                delta = 0.5 * disc_q
            else:
                intrinsic = max(pv_strike - pv_spot, 0.0)
                delta = -0.5 * disc_q
            return BSMGreeksResult(
                option_type=ot,
                price=intrinsic,
                delta=delta,
                gamma=None,
                vega=None,
                theta=None,
                rho=None,
                vanna=None,
                charm=None,
                volga=None,
                speed=None,
                zomma=None,
                d1=None,
                d2=None,
                boundary_clamped=True,
                singular_greek=True,
                boundary_note=(
                    "ATM singular boundary (|PV(S)-PV(K)|/scale <= 1e-8 with T<=1e-10 or sigma<=1e-10): "
                    "higher-order Greeks are singular (None) and blocked from exposure aggregation."
                ),
            )

        # Strictly ITM or strictly OTM: exact analytical limits (phi(d1) = 0 exponentially fast)
        is_itm = (rel_gap > 0.0) if ot == "call" else (rel_gap < 0.0)
        if not is_itm:
            return BSMGreeksResult(
                option_type=ot,
                price=0.0,
                delta=0.0,
                gamma=0.0,
                vega=0.0,
                theta=0.0,
                rho=0.0,
                vanna=0.0,
                charm=0.0,
                volga=0.0,
                speed=0.0,
                zomma=0.0,
                d1=None,
                d2=None,
                boundary_clamped=True,
                singular_greek=False,
                boundary_note="Strictly OTM at T->0 or sigma->0 boundary: exact limit 0.0.",
            )

        if ot == "call":
            intrinsic = pv_spot - pv_strike
            delta = disc_q
            rho = strike * time_to_expiry * disc_r
            theta = q * pv_spot - r * pv_strike
            charm = q * disc_q
        else:
            intrinsic = pv_strike - pv_spot
            delta = -disc_q
            rho = -strike * time_to_expiry * disc_r
            theta = r * pv_strike - q * pv_spot
            charm = -q * disc_q

        return BSMGreeksResult(
            option_type=ot,
            price=max(intrinsic, 0.0),
            delta=delta,
            gamma=0.0,
            vega=0.0,
            theta=theta,
            rho=rho,
            vanna=0.0,
            charm=charm,
            volga=0.0,
            speed=0.0,
            zomma=0.0,
            d1=None,
            d2=None,
            boundary_clamped=True,
            singular_greek=False,
            boundary_note=(
                "Strictly ITM at T->0 or sigma->0 boundary: exact analytical limits "
                "(non-zero Theta/Rho/Charm preserved)."
            ),
        )

    sqrt_t = math.sqrt(time_to_expiry)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (
        math.log(spot / strike)
        + (r - q + 0.5 * sigma * sigma) * time_to_expiry
    ) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    pdf_d1 = norm_pdf(d1)
    cdf_d1 = norm_cdf(d1)
    cdf_d2 = norm_cdf(d2)
    cdf_neg_d1 = norm_cdf(-d1)
    cdf_neg_d2 = norm_cdf(-d2)

    if ot == "call":
        price = spot * disc_q * cdf_d1 - strike * disc_r * cdf_d2
        delta = disc_q * cdf_d1
        theta = (
            -(spot * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - r * strike * disc_r * cdf_d2
            + q * spot * disc_q * cdf_d1
        )
        rho = strike * time_to_expiry * disc_r * cdf_d2
    else:
        price = strike * disc_r * cdf_neg_d2 - spot * disc_q * cdf_neg_d1
        delta = -disc_q * cdf_neg_d1
        theta = (
            -(spot * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + r * strike * disc_r * cdf_neg_d2
            - q * spot * disc_q * cdf_neg_d1
        )
        rho = -strike * time_to_expiry * disc_r * cdf_neg_d2

    gamma = (disc_q * pdf_d1) / (spot * vol_sqrt_t)
    vega = spot * disc_q * pdf_d1 * sqrt_t
    vanna = -disc_q * pdf_d1 * (d2 / sigma)
    volga = vega * (d1 * d2 / sigma)
    speed = -(gamma / spot) * (d1 / vol_sqrt_t + 1.0)
    zomma = gamma * ((d1 * d2 - 1.0) / sigma)

    charm_common = (
        disc_q
        * pdf_d1
        * (2.0 * (r - q) * time_to_expiry - d2 * vol_sqrt_t)
        / (2.0 * time_to_expiry * vol_sqrt_t)
    )
    if ot == "call":
        charm = q * disc_q * cdf_d1 - charm_common
    else:
        charm = -q * disc_q * cdf_neg_d1 - charm_common

    return BSMGreeksResult(
        option_type=ot,
        price=max(price, 0.0),
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta=theta,
        rho=rho,
        vanna=vanna,
        charm=charm,
        volga=volga,
        speed=speed,
        zomma=zomma,
        d1=d1,
        d2=d2,
        boundary_clamped=False,
        singular_greek=False,
        boundary_note="",
    )


def bsm_price(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    sigma: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
) -> float:
    """Convenience wrapper returning only the BSM option price."""
    return bsm_price_and_greeks(
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        rate=rate,
        sigma=sigma,
        option_type=option_type,
        dividend_yield=dividend_yield,
    ).price


def finite_difference_greeks(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    sigma: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    ds_rel: float = 1e-4,
    dsigma: float = 1e-4,
    dt: float = 1e-5,
    dr: float = 1e-5,
) -> Dict[str, float]:
    """Central finite-difference verification helper for BSM Greeks."""
    ot = _validate_option_type(option_type)
    ds = spot * ds_rel
    dt_eff = min(dt, 0.25 * time_to_expiry) if time_to_expiry > 0 else dt

    def p(s: float = spot, t: float = time_to_expiry, v: float = sigma, r: float = rate) -> float:
        return bsm_price(s, strike, t, r, v, ot, dividend_yield)

    def d_analytic(s: float = spot, t: float = time_to_expiry, v: float = sigma) -> float:
        return bsm_price_and_greeks(s, strike, t, rate, v, ot, dividend_yield).delta

    p0 = p()
    p_sp = p(s=spot + ds)
    p_sm = p(s=spot - ds)
    delta_fd = (p_sp - p_sm) / (2.0 * ds)
    gamma_fd = (p_sp - 2.0 * p0 + p_sm) / (ds * ds)

    p_vp = p(v=sigma + dsigma)
    p_vm = p(v=sigma - dsigma)
    vega_fd = (p_vp - p_vm) / (2.0 * dsigma)
    volga_fd = (p_vp - 2.0 * p0 + p_vm) / (dsigma * dsigma)

    theta_fd = -(p(t=time_to_expiry + dt_eff) - p(t=time_to_expiry - dt_eff)) / (2.0 * dt_eff)
    rho_fd = (p(r=rate + dr) - p(r=rate - dr)) / (2.0 * dr)

    vanna_fd = (
        p(s=spot + ds, v=sigma + dsigma)
        - p(s=spot + ds, v=sigma - dsigma)
        - p(s=spot - ds, v=sigma + dsigma)
        + p(s=spot - ds, v=sigma - dsigma)
    ) / (4.0 * ds * dsigma)

    charm_fd = -(
        d_analytic(t=time_to_expiry + dt_eff) - d_analytic(t=time_to_expiry - dt_eff)
    ) / (2.0 * dt_eff)

    g_sp = bsm_price_and_greeks(spot + ds, strike, time_to_expiry, rate, sigma, ot, dividend_yield).gamma
    g_sm = bsm_price_and_greeks(spot - ds, strike, time_to_expiry, rate, sigma, ot, dividend_yield).gamma
    assert g_sp is not None and g_sm is not None
    speed_fd = (g_sp - g_sm) / (2.0 * ds)

    g_vp = bsm_price_and_greeks(spot, strike, time_to_expiry, rate, sigma + dsigma, ot, dividend_yield).gamma
    g_vm = bsm_price_and_greeks(spot, strike, time_to_expiry, rate, sigma - dsigma, ot, dividend_yield).gamma
    assert g_vp is not None and g_vm is not None
    zomma_fd = (g_vp - g_vm) / (2.0 * dsigma)

    return {
        "delta": delta_fd,
        "gamma": gamma_fd,
        "vega": vega_fd,
        "theta": theta_fd,
        "rho": rho_fd,
        "vanna": vanna_fd,
        "charm": charm_fd,
        "volga": volga_fd,
        "speed": speed_fd,
        "zomma": zomma_fd,
    }


@dataclass(frozen=True)
class IVSolveResult:
    """Structured BSM implied-volatility inversion result (V0.2 P0).

    NEVER silently returns an unconverged guess when max_iter is exhausted.
    """

    iv: Optional[float]
    converged: bool
    residual: Optional[float]
    iterations: int
    status: IVSolveStatus
    message: str = ""


def solve_implied_volatility_bsm(
    target_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    tol: float = 1e-9,
    max_iter: int = 100,
    max_vol: float = 20.0,
) -> IVSolveResult:
    """Solve for BSM implied volatility with strict no-arbitrage bounds & convergence checks."""
    try:
        ot = _validate_option_type(option_type)
        tp = _require_finite(target_price, "target_price")
        s = _require_finite(spot, "spot")
        k = _require_finite(strike, "strike")
        t = _require_finite(time_to_expiry, "time_to_expiry")
        r = _require_finite(rate, "rate")
        q = _require_finite(dividend_yield, "dividend_yield")
        tol_v = _require_finite(tol, "tol")
        mv = _require_finite(max_vol, "max_vol")
        if s <= 0.0 or k <= 0.0 or t <= _TIME_EPS or tol_v <= 0.0 or max_iter < 1 or mv <= 1e-4:
            return IVSolveResult(
                iv=None,
                converged=False,
                residual=None,
                iterations=0,
                status="INVALID_INPUT",
                message="Requires positive finite S, K, T > 1e-10, tol > 0, max_iter >= 1, max_vol > 1e-4.",
            )
    except ValueError as exc:
        return IVSolveResult(
            iv=None,
            converged=False,
            residual=None,
            iterations=0,
            status="INVALID_INPUT",
            message=str(exc),
        )

    disc_q = math.exp(-q * t)
    disc_r = math.exp(-r * t)
    if ot == "call":
        lower_bound = max(0.0, s * disc_q - k * disc_r)
        upper_bound = s * disc_q
    else:
        lower_bound = max(0.0, k * disc_r - s * disc_q)
        upper_bound = k * disc_r

    # Strict open interval (lower_bound, upper_bound): exact bounds are only attained at sigma=0 or sigma=+inf
    if tp <= lower_bound or tp >= upper_bound:
        return IVSolveResult(
            iv=None,
            converged=False,
            residual=None,
            iterations=0,
            status="OUT_OF_ARBITRAGE_BOUNDS",
            message=(
                f"target_price={tp} outside strict reachable BSM interval "
                f"({lower_bound:.10g}, {upper_bound:.10g})."
            ),
        )

    lo = 1e-8
    hi = min(5.0, mv)
    p_lo = bsm_price(s, k, t, r, lo, ot, q)
    if p_lo > tp:
        return IVSolveResult(
            iv=None,
            converged=False,
            residual=p_lo - tp,
            iterations=0,
            status="UNCONVERGED",
            message=f"target_price={tp} below minimum bracket price at sigma={lo}.",
        )

    while bsm_price(s, k, t, r, hi, ot, q) < tp and hi < mv:
        hi = min(hi * 2.0, mv)

    p_hi = bsm_price(s, k, t, r, hi, ot, q)
    if p_hi < tp:
        return IVSolveResult(
            iv=None,
            converged=False,
            residual=p_hi - tp,
            iterations=0,
            status="UNCONVERGED",
            message=f"target_price={tp} exceeds price at max_vol={mv} ({p_hi:.10g}); unreachable within bracket.",
        )

    vol = min(max(0.25, lo), hi)
    last_diff = math.inf
    for it in range(1, max_iter + 1):
        res = bsm_price_and_greeks(s, k, t, r, vol, ot, q)
        diff = res.price - tp
        last_diff = diff
        if abs(diff) <= tol_v:
            return IVSolveResult(
                iv=vol,
                converged=True,
                residual=diff,
                iterations=it,
                status="CONVERGED",
                message="Converged within tolerance.",
            )
        if diff < 0.0:
            lo = max(lo, vol)
        else:
            hi = min(hi, vol)

        vega = res.vega if res.vega is not None else 0.0
        if vega > 1e-12:
            cand = vol - diff / vega
            if lo < cand < hi:
                vol = cand
                continue
        vol = 0.5 * (lo + hi)

    return IVSolveResult(
        iv=None,
        converged=False,
        residual=last_diff,
        iterations=max_iter,
        status="UNCONVERGED",
        message=f"Failed to converge within max_iter={max_iter} (last residual={last_diff:.3e}).",
    )


def implied_volatility_bsm(
    target_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    tol: float = 1e-9,
    max_iter: int = 100,
) -> float:
    """Wrapper returning converged IV float or raising ValueError on failure."""
    res = solve_implied_volatility_bsm(
        target_price=target_price,
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        rate=rate,
        option_type=option_type,
        dividend_yield=dividend_yield,
        tol=tol,
        max_iter=max_iter,
    )
    if res.status != "CONVERGED" or res.iv is None:
        raise ValueError(f"IV solve failed [{res.status}]: {res.message}")
    return res.iv


# =============================================================================
# 2. Heston (1993) Stochastic Volatility Model + Independent Benchmarks
# =============================================================================
@dataclass(frozen=True)
class HestonParams:
    """Parameters of the Heston (1993) stochastic volatility model."""

    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def __post_init__(self) -> None:
        v0 = _require_finite(self.v0, "v0")
        kappa = _require_finite(self.kappa, "kappa")
        theta = _require_finite(self.theta, "theta")
        xi = _require_finite(self.xi, "xi")
        rho = _require_finite(self.rho, "rho")
        if v0 <= 0.0:
            raise ValueError(f"v0 must be > 0, got {self.v0}")
        if kappa <= 0.0:
            raise ValueError(f"kappa must be > 0, got {self.kappa}")
        if theta <= 0.0:
            raise ValueError(f"theta must be > 0, got {self.theta}")
        if xi < 0.0:
            raise ValueError(f"xi must be >= 0, got {self.xi}")
        if not (-1.0 < rho < 1.0):
            raise ValueError(f"rho must be in (-1, 1), got {self.rho}")


@dataclass(frozen=True)
class FellerDiagnostic:
    """Feller condition 2 * kappa * theta > xi^2 diagnostic."""

    lhs_2_kappa_theta: float
    rhs_xi_sq: float
    ratio: float
    satisfied: bool
    warning: str


def check_feller_condition(params: HestonParams) -> FellerDiagnostic:
    """Evaluate the Feller strict-positivity condition 2*kappa*theta > xi^2."""
    lhs = 2.0 * params.kappa * params.theta
    rhs = params.xi * params.xi
    if rhs == 0.0:
        return FellerDiagnostic(
            lhs_2_kappa_theta=lhs,
            rhs_xi_sq=0.0,
            ratio=math.inf,
            satisfied=True,
            warning="",
        )
    ratio = lhs / rhs
    satisfied = lhs > rhs
    warning = (
        ""
        if satisfied
        else (
            f"Feller condition violated (2*kappa*theta={lhs:.6f} <= xi^2={rhs:.6f}, "
            f"ratio={ratio:.4f}); variance process can hit zero."
        )
    )
    return FellerDiagnostic(
        lhs_2_kappa_theta=lhs,
        rhs_xi_sq=rhs,
        ratio=ratio,
        satisfied=satisfied,
        warning=warning,
    )


def heston_centered_cf(
    u: complex,
    time_to_expiry: float,
    params: HestonParams,
) -> complex:
    """Albrecher et al. (2007) Little-Heston-Trap-free characteristic function
    of centered log-return X_T = ln(S_T / F_T), with rationalized small-xi guard.
    """
    t = time_to_expiry
    if t <= _TIME_EPS:
        return 1.0 + 0.0j

    if params.xi < 1e-8:
        avg_var = params.theta + (params.v0 - params.theta) * (
            1.0 - math.exp(-params.kappa * t)
        ) / (params.kappa * t)
        return cmath.exp(-0.5 * avg_var * t * (u * u + 1j * u))

    iu = 1j * u
    b_term = params.kappa - params.rho * params.xi * iu
    xi_sq = params.xi * params.xi
    d = cmath.sqrt(b_term * b_term + xi_sq * (u * u + iu))
    if d.real < 0.0:
        d = -d

    denom = b_term + d
    if abs(denom) < 1e-15:
        g = 0.0 + 0.0j
        b_minus_d_over_xi2 = 0.0 + 0.0j
    else:
        b_minus_d_over_xi2 = -(u * u + iu) / denom
        g = (xi_sq * b_minus_d_over_xi2) / denom

    exp_neg_dt = cmath.exp(-d * t)
    one_minus_g = 1.0 - g
    one_minus_g_exp = 1.0 - g * exp_neg_dt

    z_over_xi2 = (
        (b_minus_d_over_xi2 / denom) * ((1.0 - exp_neg_dt) / one_minus_g)
        if abs(denom) >= 1e-15
        else 0.0j
    )
    z_val = xi_sq * z_over_xi2
    if abs(z_val) < 1e-5:
        log_term_over_xi2 = z_over_xi2 * (1.0 - 0.5 * z_val + (z_val * z_val) / 3.0)
    else:
        log_term_over_xi2 = cmath.log(one_minus_g_exp / one_minus_g) / xi_sq

    c_val = params.kappa * params.theta * (b_minus_d_over_xi2 * t - 2.0 * log_term_over_xi2)
    d_val = b_minus_d_over_xi2 * ((1.0 - exp_neg_dt) / one_minus_g_exp)
    return cmath.exp(c_val + d_val * params.v0)


@dataclass(frozen=True)
class HestonPriceResult:
    """Result of Heston (1993) semi-analytical option pricing."""

    option_type: OptionType
    price: float
    implied_vol: Optional[float]
    feller: FellerDiagnostic
    integration_upper_bound: float


def heston_price(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    params: HestonParams,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    compute_iv: bool = False,
    u_segments: Tuple[Tuple[float, float], ...] = ((0.0, 10.0), (10.0, 50.0), (50.0, 150.0), (150.0, 400.0)),
    quadrature_order: Literal[64, 128] = 64,
) -> HestonPriceResult:
    """Price European call/put under Heston (1993) using Lewis (2001) + Gauss-Legendre."""
    ot = _validate_option_type(option_type)
    _validate_bsm_inputs(spot, strike, time_to_expiry, math.sqrt(params.v0))
    r = _require_finite(rate, "rate")
    q = _require_finite(dividend_yield, "dividend_yield")
    feller = check_feller_condition(params)

    disc_q = math.exp(-q * time_to_expiry)
    disc_r = math.exp(-r * time_to_expiry)

    if time_to_expiry <= _TIME_EPS:
        intrinsic = (
            max(spot * disc_q - strike * disc_r, 0.0)
            if ot == "call"
            else max(strike * disc_r - spot * disc_q, 0.0)
        )
        return HestonPriceResult(
            option_type=ot,
            price=intrinsic,
            implied_vol=None,
            feller=feller,
            integration_upper_bound=0.0,
        )

    nodes, weights = (
        (_GL_NODES_64, _GL_WEIGHTS_64) if quadrature_order == 64 else (_GL_NODES_128, _GL_WEIGHTS_128)
    )
    forward = spot * math.exp((r - q) * time_to_expiry)
    log_fk = math.log(forward / strike)

    integral = 0.0
    u_max = 0.0
    for a, b in u_segments:
        u_max = max(u_max, b)
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        for node, weight in zip(nodes, weights):
            u = mid + half * float(node)
            cf_val = heston_centered_cf(u - 0.5j, time_to_expiry, params)
            integrand = (cmath.exp(1j * u * log_fk) * cf_val).real / (u * u + 0.25)
            integral += half * float(weight) * integrand

    call_price = (
        spot * disc_q
        - (math.sqrt(spot * strike) * math.exp(-0.5 * (r + q) * time_to_expiry) / math.pi)
        * integral
    )
    call_price = max(call_price, max(spot * disc_q - strike * disc_r, 0.0))

    price = call_price if ot == "call" else max(call_price - spot * disc_q + strike * disc_r, 0.0)

    iv: Optional[float] = None
    if compute_iv:
        iv_res = solve_implied_volatility_bsm(
            target_price=price,
            spot=spot,
            strike=strike,
            time_to_expiry=time_to_expiry,
            rate=r,
            option_type=ot,
            dividend_yield=q,
        )
        iv = iv_res.iv if iv_res.converged else None

    return HestonPriceResult(
        option_type=ot,
        price=price,
        implied_vol=iv,
        feller=feller,
        integration_upper_bound=u_max,
    )


@dataclass(frozen=True)
class DualQuadratureBenchmark:
    """Independent coarse vs refined quadrature convergence verification for Heston."""

    price_coarse: float
    price_fine: float
    abs_diff: float
    rel_diff: float
    converged: bool


def heston_dual_quadrature_benchmark(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    params: HestonParams,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    tol: float = 1e-7,
) -> DualQuadratureBenchmark:
    """Compare 64-pt [0,200] against 128-pt [0,400] quadrature for Heston convergence."""
    coarse = heston_price(
        spot, strike, time_to_expiry, rate, params, option_type, dividend_yield,
        u_segments=((0.0, 10.0), (10.0, 50.0), (50.0, 150.0), (150.0, 400.0)),
        quadrature_order=64,
    ).price
    fine = heston_price(
        spot, strike, time_to_expiry, rate, params, option_type, dividend_yield,
        u_segments=((0.0, 10.0), (10.0, 50.0), (50.0, 150.0), (150.0, 400.0), (400.0, 800.0)),
        quadrature_order=128,
    ).price
    abs_diff = abs(fine - coarse)
    rel_diff = abs_diff / max(abs(fine), 1e-12)
    return DualQuadratureBenchmark(
        price_coarse=coarse,
        price_fine=fine,
        abs_diff=abs_diff,
        rel_diff=rel_diff,
        converged=(abs_diff <= tol),
    )


@dataclass(frozen=True)
class HestonMCBenchmark:
    """Independent Full-Truncation (Lord et al. 2010) antithetic Monte Carlo cross-check."""

    analytical_price: float
    mc_price: float
    mc_stderr: float
    z_score: float
    within_3sigma: bool
    n_paths: int
    n_steps: int


def heston_antithetic_mc_benchmark(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    params: HestonParams,
    option_type: OptionType = "call",
    dividend_yield: float = 0.0,
    n_paths: int = 20000,
    n_steps: int = 120,
    seed: int = 42,
) -> HestonMCBenchmark:
    """Cross-check analytical Heston price via independent antithetic Full-Truncation MC."""
    ot = _validate_option_type(option_type)
    if n_paths < 100 or n_paths % 2 != 0:
        raise ValueError("n_paths must be an even integer >= 100")
    if n_steps < 10:
        raise ValueError("n_steps must be >= 10")

    analytical = heston_price(
        spot, strike, time_to_expiry, rate, params, ot, dividend_yield
    ).price

    rng = np.random.default_rng(seed)
    half = n_paths // 2
    dt = time_to_expiry / n_steps
    sqrt_dt = math.sqrt(dt)
    rho = params.rho
    sqrt_1_m_rho2 = math.sqrt(1.0 - rho * rho)

    log_s_pos = np.full(half, math.log(spot), dtype=np.float64)
    log_s_neg = np.full(half, math.log(spot), dtype=np.float64)
    v_pos = np.full(half, params.v0, dtype=np.float64)
    v_neg = np.full(half, params.v0, dtype=np.float64)

    drift = rate - dividend_yield
    for _ in range(n_steps):
        z1 = rng.standard_normal(half)
        z2 = rng.standard_normal(half)
        w1 = z1
        w2 = rho * z1 + sqrt_1_m_rho2 * z2

        vp_plus = np.maximum(v_pos, 0.0)
        vn_plus = np.maximum(v_neg, 0.0)
        sqrt_vp = np.sqrt(vp_plus)
        sqrt_vn = np.sqrt(vn_plus)

        log_s_pos += (drift - 0.5 * vp_plus) * dt + sqrt_vp * sqrt_dt * w1
        log_s_neg += (drift - 0.5 * vn_plus) * dt - sqrt_vn * sqrt_dt * w1

        v_pos += params.kappa * (params.theta - vp_plus) * dt + params.xi * sqrt_vp * sqrt_dt * w2
        v_neg += params.kappa * (params.theta - vn_plus) * dt - params.xi * sqrt_vn * sqrt_dt * w2

    disc = math.exp(-rate * time_to_expiry)
    s_pos = np.exp(log_s_pos)
    s_neg = np.exp(log_s_neg)
    if ot == "call":
        pay_pos = np.maximum(s_pos - strike, 0.0)
        pay_neg = np.maximum(s_neg - strike, 0.0)
    else:
        pay_pos = np.maximum(strike - s_pos, 0.0)
        pay_neg = np.maximum(strike - s_neg, 0.0)

    pair_avg = 0.5 * disc * (pay_pos + pay_neg)
    mc_price = float(np.mean(pair_avg))
    mc_stderr = float(np.std(pair_avg, ddof=1) / math.sqrt(half))
    z_score = abs(mc_price - analytical) / max(mc_stderr, 1e-12)
    return HestonMCBenchmark(
        analytical_price=analytical,
        mc_price=mc_price,
        mc_stderr=mc_stderr,
        z_score=z_score,
        within_3sigma=(z_score <= 3.0),
        n_paths=n_paths,
        n_steps=n_steps,
    )


# =============================================================================
# 3. Volatility Surface: SVI (Gatheral 2004/2014) & SABR (Hagan 2002)
# =============================================================================
@dataclass(frozen=True)
class RawSVIParams:
    """Raw SVI total-variance parameterization:
    w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))
    """

    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def __post_init__(self) -> None:
        _require_finite(self.a, "a")
        b = _require_finite(self.b, "b")
        rho = _require_finite(self.rho, "rho")
        _require_finite(self.m, "m")
        sig = _require_finite(self.sigma, "sigma")
        if b < 0.0:
            raise ValueError(f"SVI b must be >= 0, got {self.b}")
        if not (-1.0 < rho < 1.0):
            raise ValueError(f"SVI rho must be in (-1, 1), got {self.rho}")
        if sig <= 0.0:
            raise ValueError(f"SVI sigma must be > 0, got {self.sigma}")


def svi_total_variance(k: float, params: RawSVIParams) -> Tuple[float, float, float]:
    """Return (w(k), w'(k), w''(k)) for Raw SVI at log-moneyness k = ln(K/F)."""
    kv = _require_finite(k, "k")
    dk = kv - params.m
    root = math.sqrt(dk * dk + params.sigma * params.sigma)
    w = params.a + params.b * (params.rho * dk + root)
    dw = params.b * (params.rho + dk / root)
    d2w = params.b * (params.sigma * params.sigma) / (root * root * root)
    return w, dw, d2w


def svi_implied_vol(k: float, time_to_expiry: float, params: RawSVIParams) -> float:
    """Convert SVI total variance w(k) to annualized implied volatility sqrt(w(k)/T)."""
    t = _require_finite(time_to_expiry, "time_to_expiry")
    if t <= 0.0:
        raise ValueError("time_to_expiry must be > 0")
    w, _, _ = svi_total_variance(k, params)
    if w < 0.0:
        raise ValueError(f"Negative SVI total variance w({k}) = {w}")
    return math.sqrt(w / t)


def svi_raw_to_jw(params: RawSVIParams, time_to_expiry: float) -> Dict[str, float]:
    """Convert Raw SVI parameters to Gatheral-Jacquier Jump-Wings (JW) parameters."""
    t = _require_finite(time_to_expiry, "time_to_expiry")
    if t <= 0.0:
        raise ValueError("time_to_expiry must be > 0")
    w0, dw0, _ = svi_total_variance(0.0, params)
    if w0 <= 0.0:
        raise ValueError(f"ATM total variance must be > 0, got {w0}")
    v_t = w0 / t
    sqrt_w0 = math.sqrt(w0)
    psi_t = dw0 / (2.0 * sqrt_w0)
    p_t = params.b * (1.0 - params.rho) / sqrt_w0
    c_t = params.b * (1.0 + params.rho) / sqrt_w0
    w_min = params.a + params.b * params.sigma * math.sqrt(1.0 - params.rho * params.rho)
    v_tilde_t = w_min / t
    return {
        "v_t": v_t,
        "psi_t": psi_t,
        "p_t": p_t,
        "c_t": c_t,
        "v_tilde_t": v_tilde_t,
    }


def durrleman_g(k: float, w: float, dw: float, d2w: float) -> float:
    """Gatheral-Jacquier (2014) Durrleman butterfly no-arbitrage function g(k)."""
    if w <= 0.0:
        return -math.inf
    term1 = (1.0 - (k * dw) / (2.0 * w)) ** 2
    term2 = 0.25 * dw * dw * (1.0 / w + 0.25)
    term3 = 0.5 * d2w
    return term1 - term2 + term3


@dataclass(frozen=True)
class ButterflyArbitrageCheck:
    """Result of butterfly no-arbitrage inspection across a log-moneyness grid."""

    is_arbitrage_free: bool
    min_w: float
    min_g: float
    worst_k_g: float
    rogers_lee_bound_ok: bool
    violations: List[Tuple[float, float]]


def check_svi_butterfly_arbitrage(
    params: RawSVIParams,
    k_grid: Optional[Sequence[float]] = None,
    tol: float = -1e-10,
) -> ButterflyArbitrageCheck:
    """Check Gatheral-Jacquier Durrleman condition g(k) >= 0 and Rogers-Lee wing bound."""
    grid = (
        np.linspace(-2.5, 2.5, 501).tolist()
        if k_grid is None
        else [_require_finite(x, "k") for x in k_grid]
    )
    min_w = math.inf
    min_g = math.inf
    worst_k = 0.0
    violations: List[Tuple[float, float]] = []

    for k in grid:
        w, dw, d2w = svi_total_variance(k, params)
        if w < min_w:
            min_w = w
        g_val = durrleman_g(k, w, dw, d2w)
        if g_val < min_g:
            min_g = g_val
            worst_k = k
        if w <= 0.0 or g_val < tol:
            violations.append((k, g_val))

    rl_ok = params.b * (1.0 + abs(params.rho)) <= 2.0 + 1e-12
    is_free = (len(violations) == 0) and (min_w > 0.0) and rl_ok
    return ButterflyArbitrageCheck(
        is_arbitrage_free=is_free,
        min_w=min_w,
        min_g=min_g,
        worst_k_g=worst_k,
        rogers_lee_bound_ok=rl_ok,
        violations=violations,
    )


def check_arbitrary_slice_butterfly(
    k_grid: Sequence[float],
    w_grid: Sequence[float],
    tol: float = -1e-10,
) -> ButterflyArbitrageCheck:
    """Check Durrleman condition g(k) >= 0 on an arbitrary discrete total-variance slice w(k)."""
    if len(k_grid) < 3 or len(k_grid) != len(w_grid):
        raise ValueError("k_grid and w_grid must have equal length >= 3")
    ks = np.asarray([_require_finite(x, "k") for x in k_grid], dtype=float)
    ws = np.asarray([_require_finite(x, "w") for x in w_grid], dtype=float)
    if np.any(np.diff(ks) <= 0.0):
        raise ValueError("k_grid must be strictly increasing")

    dw = np.gradient(ws, ks)
    d2w = np.gradient(dw, ks)

    min_w = float(np.min(ws))
    min_g = math.inf
    worst_k = float(ks[0])
    violations: List[Tuple[float, float]] = []

    for k, w, d1, d2 in zip(ks, ws, dw, d2w):
        g_val = durrleman_g(float(k), float(w), float(d1), float(d2))
        if g_val < min_g:
            min_g = g_val
            worst_k = float(k)
        if w <= 0.0 or g_val < tol:
            violations.append((float(k), g_val))

    return ButterflyArbitrageCheck(
        is_arbitrage_free=(len(violations) == 0 and min_w > 0.0),
        min_w=min_w,
        min_g=min_g,
        worst_k_g=worst_k,
        rogers_lee_bound_ok=True,
        violations=violations,
    )


@dataclass(frozen=True)
class CalendarArbitrageCheck:
    """Result of calendar-spread no-arbitrage check w(k, T2) >= w(k, T1) for T2 > T1."""

    is_arbitrage_free: bool
    t1: float
    t2: float
    min_diff_w2_minus_w1: float
    worst_k: float
    violations: List[Tuple[float, float]]


def check_calendar_spread_arbitrage(
    params_t1: RawSVIParams,
    t1: float,
    params_t2: RawSVIParams,
    t2: float,
    k_grid: Optional[Sequence[float]] = None,
    tol: float = -1e-10,
) -> CalendarArbitrageCheck:
    """Verify w(k, T2) >= w(k, T1) across log-moneyness grid for T2 > T1."""
    t1_v = _require_finite(t1, "t1")
    t2_v = _require_finite(t2, "t2")
    if t2_v <= t1_v or t1_v <= 0.0:
        raise ValueError(f"Require 0 < t1 < t2, got t1={t1}, t2={t2}")
    grid = (
        np.linspace(-2.0, 2.0, 401).tolist()
        if k_grid is None
        else [_require_finite(x, "k") for x in k_grid]
    )
    min_diff = math.inf
    worst_k = 0.0
    violations: List[Tuple[float, float]] = []

    for k in grid:
        w1, _, _ = svi_total_variance(k, params_t1)
        w2, _, _ = svi_total_variance(k, params_t2)
        diff = w2 - w1
        if diff < min_diff:
            min_diff = diff
            worst_k = k
        if diff < tol:
            violations.append((k, diff))

    return CalendarArbitrageCheck(
        is_arbitrage_free=(len(violations) == 0),
        t1=t1_v,
        t2=t2_v,
        min_diff_w2_minus_w1=min_diff,
        worst_k=worst_k,
        violations=violations,
    )


@dataclass(frozen=True)
class PutCallParityCheck:
    """Put-Call Parity residual check: C - P - (S*e^{-qT} - K*e^{-rT})."""

    is_consistent: bool
    lhs_call_minus_put: float
    rhs_pv_forward_minus_strike: float
    residual: float
    tolerance: float


def check_put_call_parity(
    call_price: float,
    put_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    dividend_yield: float = 0.0,
    tolerance: float = 1e-6,
) -> PutCallParityCheck:
    """Check European Put-Call Parity consistency."""
    cp = _require_finite(call_price, "call_price")
    pp = _require_finite(put_price, "put_price")
    s = _require_finite(spot, "spot")
    k = _require_finite(strike, "strike")
    t = _require_finite(time_to_expiry, "time_to_expiry")
    r = _require_finite(rate, "rate")
    q = _require_finite(dividend_yield, "dividend_yield")
    lhs = cp - pp
    rhs = s * math.exp(-q * t) - k * math.exp(-r * t)
    residual = lhs - rhs
    return PutCallParityCheck(
        is_consistent=(abs(residual) <= tolerance),
        lhs_call_minus_put=lhs,
        rhs_pv_forward_minus_strike=rhs,
        residual=residual,
        tolerance=tolerance,
    )


@dataclass(frozen=True)
class SABRParams:
    """Hagan et al. (2002) SABR stochastic volatility parameters."""

    alpha: float
    beta: float
    rho: float
    nu: float

    def __post_init__(self) -> None:
        alpha = _require_finite(self.alpha, "alpha")
        beta = _require_finite(self.beta, "beta")
        rho = _require_finite(self.rho, "rho")
        nu = _require_finite(self.nu, "nu")
        if alpha <= 0.0:
            raise ValueError(f"SABR alpha must be > 0, got {self.alpha}")
        if not (0.0 <= beta <= 1.0):
            raise ValueError(f"SABR beta must be in [0, 1], got {self.beta}")
        if not (-1.0 < rho < 1.0):
            raise ValueError(f"SABR rho must be in (-1, 1), got {self.rho}")
        if nu < 0.0:
            raise ValueError(f"SABR nu must be >= 0, got {self.nu}")


def sabr_implied_vol(
    forward: float,
    strike: float,
    time_to_expiry: float,
    params: SABRParams,
) -> float:
    """Hagan et al. (2002) asymptotic Black implied volatility with ATM & positive-finite guards."""
    f = _require_finite(forward, "forward")
    k = _require_finite(strike, "strike")
    t = _require_finite(time_to_expiry, "time_to_expiry")
    if f <= 0.0 or k <= 0.0:
        raise ValueError("forward and strike must be > 0")
    if t < 0.0:
        raise ValueError("time_to_expiry must be >= 0")

    alpha, beta, rho, nu = params.alpha, params.beta, params.rho, params.nu
    one_minus_beta = 1.0 - beta

    if abs(f - k) / f < 1e-7:
        f_pow = f ** one_minus_beta
        term1 = (one_minus_beta * one_minus_beta / 24.0) * (alpha * alpha) / (f_pow * f_pow)
        term2 = 0.25 * rho * beta * nu * alpha / f_pow
        term3 = ((2.0 - 3.0 * rho * rho) / 24.0) * nu * nu
        vol = (alpha / f_pow) * (1.0 + (term1 + term2 + term3) * t)
    else:
        fk = f * k
        fk_pow = fk ** (0.5 * one_minus_beta)
        log_fk = math.log(f / k)
        log_fk_sq = log_fk * log_fk

        z = (nu / alpha) * fk_pow * log_fk
        if abs(z) < 1e-8:
            z_over_x = 1.0
        else:
            rad = math.sqrt(max(1.0 - 2.0 * rho * z + z * z, 1e-18))
            arg = (rad + z - rho) / (1.0 - rho)
            if arg <= 0.0:
                raise ValueError(f"SABR x(z) domain failure at z={z}, rho={rho}")
            x_z = math.log(arg)
            z_over_x = z / x_z

        denom_prefactor = fk_pow * (
            1.0
            + (one_minus_beta * one_minus_beta / 24.0) * log_fk_sq
            + ((one_minus_beta ** 4) / 1920.0) * log_fk_sq * log_fk_sq
        )
        corr_t = 1.0 + (
            (one_minus_beta * one_minus_beta / 24.0) * (alpha * alpha) / (fk_pow * fk_pow)
            + 0.25 * rho * beta * nu * alpha / fk_pow
            + ((2.0 - 3.0 * rho * rho) / 24.0) * nu * nu
        ) * t
        vol = (alpha / denom_prefactor) * z_over_x * corr_t

    if not (math.isfinite(vol) and vol > 0.0):
        raise ValueError(
            f"SABR asymptotic formula produced non-positive or non-finite vol ({vol}); "
            "parameters/strike lie outside Hagan (2002) validity domain."
        )
    return vol


def sabr_butterfly_density_check(
    forward: float,
    time_to_expiry: float,
    params: SABRParams,
    k_grid: Optional[Sequence[float]] = None,
) -> ButterflyArbitrageCheck:
    """Detect Hagan (2002) SABR extreme-wing negative-density (butterfly arbitrage) domain."""
    f = _require_finite(forward, "forward")
    t = _require_finite(time_to_expiry, "time_to_expiry")
    if t <= 0.0:
        raise ValueError("time_to_expiry must be > 0")
    ks = (
        np.linspace(-1.5, 1.5, 151).tolist()
        if k_grid is None
        else [_require_finite(x, "k") for x in k_grid]
    )
    ws = [(sabr_implied_vol(f, f * math.exp(k), t, params) ** 2) * t for k in ks]
    return check_arbitrary_slice_butterfly(ks, ws)


# =============================================================================
# 4. Cboe-Aligned GEX / VEX / Charm Exposure Engine (V0.2 P0)
# =============================================================================
@dataclass(frozen=True)
class OptionContractSnapshot:
    """Single option contract snapshot for dealer exposure analysis."""

    strike: float
    expiry_years: float
    option_type: OptionType
    iv: float
    open_interest: float
    expiry_label: str = "UNSPECIFIED"
    contract_multiplier: float = 100.0
    dealer_net_contracts: Optional[float] = None
    exercise_style: ExerciseStyle = "EUROPEAN"

    def __post_init__(self) -> None:
        _validate_option_type(self.option_type)
        _validate_enum(self.exercise_style, _VALID_EXERCISE_STYLES, "exercise_style")
        s = _require_finite(self.strike, "strike")
        ey = _require_finite(self.expiry_years, "expiry_years")
        iv = _require_finite(self.iv, "iv")
        oi = _require_finite(self.open_interest, "open_interest")
        cm = _require_finite(self.contract_multiplier, "contract_multiplier")
        if s <= 0.0:
            raise ValueError(f"strike must be > 0, got {self.strike}")
        if ey < 0.0:
            raise ValueError(f"expiry_years must be >= 0, got {self.expiry_years}")
        if iv < 0.0:
            raise ValueError(f"iv must be >= 0, got {self.iv}")
        if oi < 0.0:
            raise ValueError(f"open_interest must be >= 0, got {self.open_interest}")
        if cm <= 0.0:
            raise ValueError(f"contract_multiplier must be > 0, got {self.contract_multiplier}")
        if self.dealer_net_contracts is not None:
            _require_finite(self.dealer_net_contracts, "dealer_net_contracts")


@dataclass(frozen=True)
class StrictExposureBound:
    """Exact mathematical box bound over independent dealer_net_i in [-OI_i, +OI_i]."""

    strict_lower_bound: float
    strict_upper_bound: float
    unit_sign_mixed: bool
    formula_note: str = "+/- sum_i(|unit_exposure_i| * OI_i)"


@dataclass(frozen=True)
class ExposurePointEstimate:
    """Dollar exposure breakdown for a specific dealer-net positioning scenario."""

    scenario_name: str
    gex_dollars: float
    vex_dollars: float
    charm_dollars: float
    hedging_impact_ratio: Optional[float]
    impact_classification: str
    per_strike_gex: Dict[float, float]


@dataclass(frozen=True)
class DealerExposureReport:
    """Cboe-aligned dealer GEX/VEX/Charm report enforcing all SQRC V0.2 P0 constraints."""

    status: str  # "OK", "OK_UNKNOWN_DEPTH", "BLOCKED_SINGULAR_GREEK"
    underlying_symbol: str
    spot: float
    spot_move_pct: float
    vol_shock_abs: float
    trading_days_per_year: float
    expiry_clock_mode: ExpiryClockMode
    # Constraint 1: Explicit expiry & product scope declaration
    expiry_scope: ExpiryScopeType
    covered_expiries: Tuple[str, ...]
    uncovered_scope_note: str
    # Constraint 2: Counterparty mode, PIT metadata, strict mathematical bounds & illustrative scenarios
    counterparty_mode: CounterpartyMode
    position_source: Optional[str]
    available_at: Optional[str]
    as_of: Optional[str]
    point_estimate_valid: bool
    known_dealer_estimate: Optional[ExposurePointEstimate]
    gex_strict_bounds: Optional[StrictExposureBound]
    vex_strict_bounds: Optional[StrictExposureBound]
    charm_strict_bounds: Optional[StrictExposureBound]
    assumption_envelope: Dict[str, ExposurePointEstimate]  # Explicitly illustrative (not exhaustive)
    illustrative_scenarios_note: str
    gex_interval: Tuple[float, float]
    vex_interval: Tuple[float, float]
    charm_interval: Tuple[float, float]
    gex_sign_can_flip: bool
    # Constraint 3: HIR & liquidity metadata (thresholds UNCALIBRATED)
    underlying_liquidity_dollars: Optional[float]
    liquidity_window: Optional[str]
    liquidity_status: str
    hir_thresholds_calibration_status: str
    max_hedging_impact_ratio: Optional[float]
    # Singular / American applicability guards
    blocked_singular_contracts: Tuple[int, ...]
    american_applicability_warning: str
    # Constraint 4: Anti-single-sign-trigger guard
    acceleration_trigger_allowed: bool
    regime_interpretation: str
    governance: Dict[str, object] = field(
        default_factory=lambda: {
            "module_id": MODULE_ID,
            "version": VERSION,
            "production_weight": PRODUCTION_WEIGHT,
            "calibration_status": CALIBRATION_STATUS,
        }
    )


def _classify_hir(hir: Optional[float]) -> str:
    if hir is None:
        return "UNKNOWN_DEPTH"
    if hir < 0.01:
        return "ABSORBED_LOW_IMPACT_UNCALIBRATED"
    if hir < 0.10:
        return "MODERATE_IMPACT_UNCALIBRATED"
    return "ELEVATED_SQUEEZE_CAPABLE_IMPACT_UNCALIBRATED"


def _validate_expiry_scope_consistency(
    contracts: Sequence[OptionContractSnapshot],
    expiry_scope: ExpiryScopeType,
    expiry_clock_mode: ExpiryClockMode,
    trading_days_per_year: float,
) -> None:
    max_0dte_years = (1.0 / trading_days_per_year) if expiry_clock_mode == "TRADING_HOURS_252" else (1.0 / 365.0)
    distinct_labels = {c.expiry_label for c in contracts}

    if expiry_scope == "0DTE_ONLY":
        for idx, c in enumerate(contracts):
            if c.expiry_years > max_0dte_years + 1e-9:
                raise ValueError(
                    f"expiry_scope='0DTE_ONLY' violated by contract[{idx}] "
                    f"(expiry_years={c.expiry_years:.6f} > 1-day limit {max_0dte_years:.6f})."
                )
        if len(distinct_labels) > 1:
            raise ValueError(
                f"expiry_scope='0DTE_ONLY' expects a single expiry_label, got {sorted(distinct_labels)}."
            )
    elif expiry_scope == "SINGLE_EXPIRY":
        if len(distinct_labels) > 1:
            raise ValueError(
                f"expiry_scope='SINGLE_EXPIRY' violated: multiple expiry_labels {sorted(distinct_labels)}."
            )
        min_t = min(c.expiry_years for c in contracts)
        max_t = max(c.expiry_years for c in contracts)
        if max_t - min_t > 1e-5:
            raise ValueError(
                f"expiry_scope='SINGLE_EXPIRY' violated: inconsistent expiry_years [{min_t}, {max_t}]."
            )


def _compute_scenario_from_unit_exposures(
    scenario_name: str,
    contracts: Sequence[OptionContractSnapshot],
    dealer_nets: Sequence[float],
    unit_gex: Sequence[float],
    unit_vex: Sequence[float],
    unit_charm: Sequence[float],
    underlying_liquidity_dollars: Optional[float],
) -> ExposurePointEstimate:
    gex_total = 0.0
    vex_total = 0.0
    charm_total = 0.0
    per_strike: Dict[float, float] = {}

    for c, net_qty, ug, uv, uc in zip(contracts, dealer_nets, unit_gex, unit_vex, unit_charm):
        gex_i = net_qty * ug
        gex_total += gex_i
        vex_total += net_qty * uv
        charm_total += net_qty * uc
        per_strike[c.strike] = per_strike.get(c.strike, 0.0) + gex_i

    hir: Optional[float] = None
    if underlying_liquidity_dollars is not None:
        hir = abs(gex_total) / underlying_liquidity_dollars

    return ExposurePointEstimate(
        scenario_name=scenario_name,
        gex_dollars=gex_total,
        vex_dollars=vex_total,
        charm_dollars=charm_total,
        hedging_impact_ratio=hir,
        impact_classification=_classify_hir(hir),
        per_strike_gex=per_strike,
    )


def compute_dealer_exposure_report(
    underlying_symbol: str,
    spot: float,
    contracts: Sequence[OptionContractSnapshot],
    expiry_scope: ExpiryScopeType,
    counterparty_mode: CounterpartyMode = "UNOBSERVED_ASSUMPTION_ENVELOPE",
    rate: float = 0.0,
    dividend_yield: float = 0.0,
    spot_move_pct: float = 0.01,
    vol_shock_abs: float = 0.01,
    trading_days_per_year: float = 252.0,
    expiry_clock_mode: ExpiryClockMode = "TRADING_HOURS_252",
    underlying_liquidity_dollars: Optional[float] = None,
    liquidity_window: Optional[str] = None,
    position_source: Optional[str] = None,
    available_at: Optional[str] = None,
    as_of: Optional[str] = None,
    uncovered_scope_note: Optional[str] = None,
) -> DealerExposureReport:
    """Compute Cboe-aligned dealer GEX/VEX/Charm report with strict V0.2 P0 constraints."""
    if not isinstance(underlying_symbol, str) or not underlying_symbol.strip():
        raise ValueError("underlying_symbol must be a non-empty string")
    _validate_enum(expiry_scope, _VALID_EXPIRY_SCOPES, "expiry_scope")
    _validate_enum(counterparty_mode, _VALID_COUNTERPARTY_MODES, "counterparty_mode")
    _validate_enum(expiry_clock_mode, _VALID_CLOCK_MODES, "expiry_clock_mode")

    s = _require_finite(spot, "spot")
    r = _require_finite(rate, "rate")
    q = _require_finite(dividend_yield, "dividend_yield")
    smp = _require_finite(spot_move_pct, "spot_move_pct")
    vsa = _require_finite(vol_shock_abs, "vol_shock_abs")
    tdpy = _require_finite(trading_days_per_year, "trading_days_per_year")

    if s <= 0.0:
        raise ValueError(f"spot must be > 0, got {spot}")
    if smp <= 0.0:
        raise ValueError(f"spot_move_pct must be > 0, got {spot_move_pct}")
    if vsa <= 0.0:
        raise ValueError(f"vol_shock_abs must be > 0, got {vol_shock_abs}")
    if tdpy <= 0.0:
        raise ValueError(f"trading_days_per_year must be > 0, got {trading_days_per_year}")
    if not contracts:
        raise ValueError("contracts must be non-empty")

    if underlying_liquidity_dollars is not None:
        liq = _require_finite(underlying_liquidity_dollars, "underlying_liquidity_dollars")
        if liq <= 0.0:
            raise ValueError("underlying_liquidity_dollars must be > 0 when provided")
        if liquidity_window is None or not liquidity_window.strip():
            raise ValueError(
                "liquidity_window must be explicitly declared (e.g. 'SAME_30M_FUTURES_VOLUME') "
                "whenever underlying_liquidity_dollars is provided."
            )
        liquidity_status = "PROVIDED_SAME_WINDOW"
    else:
        liq = None
        liquidity_status = "UNKNOWN_DEPTH"

    _validate_expiry_scope_consistency(contracts, expiry_scope, expiry_clock_mode, tdpy)

    # Validate PIT timestamps if provided (and require them for KNOWN_DEALER_NET)
    if counterparty_mode == "KNOWN_DEALER_NET":
        if position_source is None or not position_source.strip():
            raise ValueError("KNOWN_DEALER_NET requires explicit non-empty position_source.")
        if available_at is None or as_of is None:
            raise ValueError("KNOWN_DEALER_NET requires explicit PIT timestamps available_at and as_of.")
        dt_avail = _parse_iso_timestamp(available_at, "available_at")
        dt_asof = _parse_iso_timestamp(as_of, "as_of")
        if dt_avail > dt_asof:
            raise ValueError(
                f"PIT lookahead violation: available_at ({available_at}) > as_of ({as_of})."
            )
        for idx, c in enumerate(contracts):
            if c.dealer_net_contracts is None:
                raise ValueError(
                    f"KNOWN_DEALER_NET requires dealer_net_contracts on contract[{idx}]; "
                    "use UNOBSERVED_ASSUMPTION_ENVELOPE when counterparty is unobserved."
                )
            if abs(c.dealer_net_contracts) > c.open_interest + 1e-9:
                raise ValueError(
                    f"Invalid position on contract[{idx}]: |dealer_net_contracts|="
                    f"{abs(c.dealer_net_contracts)} > open_interest={c.open_interest}."
                )
    elif available_at is not None and as_of is not None:
        dt_avail = _parse_iso_timestamp(available_at, "available_at")
        dt_asof = _parse_iso_timestamp(as_of, "as_of")
        if dt_avail > dt_asof:
            raise ValueError(
                f"PIT lookahead violation: available_at ({available_at}) > as_of ({as_of})."
            )

    covered_expiries = tuple(sorted({c.expiry_label for c in contracts}))
    if uncovered_scope_note is None:
        if expiry_scope == "0DTE_ONLY":
            uncovered_scope_note = (
                "ONLY 0DTE covered; multi-expiry book, ETF/futures equivalents "
                "(e.g., SPY/E-mini), and cross-option hedges are UNOBSERVED/UNKNOWN."
            )
        elif expiry_scope == "SINGLE_EXPIRY":
            uncovered_scope_note = (
                "ONLY single expiry covered; other expiries and cross-product offsets are UNKNOWN."
            )
        else:
            uncovered_scope_note = (
                "Listed expiries covered; OTC swaps, cross-product equivalents, and "
                "non-listed hedges remain UNOBSERVED/UNKNOWN."
            )

    has_american = any(c.exercise_style == "AMERICAN" for c in contracts)
    american_warning = (
        "AMERICAN exercise_style detected (e.g., single-stock equity options): "
        "European BSM Greeks omit early-exercise & discrete-dividend boundary effects."
        if has_american
        else ""
    )

    # Evaluate Greeks and block singular ATM contracts
    dt_day = 1.0 / tdpy
    unit_gex: List[float] = []
    unit_vex: List[float] = []
    unit_charm: List[float] = []
    singular_indices: List[int] = []

    for idx, c in enumerate(contracts):
        g = bsm_price_and_greeks(
            spot=s,
            strike=c.strike,
            time_to_expiry=c.expiry_years,
            rate=r,
            sigma=c.iv,
            option_type=c.option_type,
            dividend_yield=q,
        )
        if g.singular_greek or g.gamma is None or g.vanna is None or g.charm is None:
            singular_indices.append(idx)
            continue
        unit_gex.append(c.contract_multiplier * g.gamma * s * s * smp)
        unit_vex.append(c.contract_multiplier * g.vanna * s * vsa)
        unit_charm.append(c.contract_multiplier * g.charm * s * dt_day)

    if singular_indices:
        return DealerExposureReport(
            status="BLOCKED_SINGULAR_GREEK",
            underlying_symbol=underlying_symbol,
            spot=s,
            spot_move_pct=smp,
            vol_shock_abs=vsa,
            trading_days_per_year=tdpy,
            expiry_clock_mode=expiry_clock_mode,
            expiry_scope=expiry_scope,
            covered_expiries=covered_expiries,
            uncovered_scope_note=uncovered_scope_note,
            counterparty_mode=counterparty_mode,
            position_source=position_source,
            available_at=available_at,
            as_of=as_of,
            point_estimate_valid=False,
            known_dealer_estimate=None,
            gex_strict_bounds=None,
            vex_strict_bounds=None,
            charm_strict_bounds=None,
            assumption_envelope={},
            illustrative_scenarios_note="Blocked due to singular ATM contract(s).",
            gex_interval=(math.nan, math.nan),
            vex_interval=(math.nan, math.nan),
            charm_interval=(math.nan, math.nan),
            gex_sign_can_flip=True,
            underlying_liquidity_dollars=liq,
            liquidity_window=liquidity_window,
            liquidity_status=liquidity_status,
            hir_thresholds_calibration_status=CALIBRATION_STATUS,
            max_hedging_impact_ratio=None,
            blocked_singular_contracts=tuple(singular_indices),
            american_applicability_warning=american_warning,
            acceleration_trigger_allowed=False,
            regime_interpretation=(
                f"BLOCKED_SINGULAR_GREEK: contract indices {singular_indices} sit at singular ATM "
                "boundary (T->0 or sigma->0); exposure aggregation refused rather than substituting 0.0."
            ),
        )

    # Exact mathematical box bounds under independent N_i in [-OI_i, +OI_i]
    def _strict_bound(units: Sequence[float]) -> StrictExposureBound:
        max_abs = sum(abs(u) * c.open_interest for u, c in zip(units, contracts))
        has_pos = any(u > 1e-15 for u in units)
        has_neg = any(u < -1e-15 for u in units)
        return StrictExposureBound(
            strict_lower_bound=-max_abs,
            strict_upper_bound=max_abs,
            unit_sign_mixed=(has_pos and has_neg),
        )

    gex_bounds = _strict_bound(unit_gex)
    vex_bounds = _strict_bound(unit_vex)
    charm_bounds = _strict_bound(unit_charm)

    report_status = "OK" if liq is not None else "OK_UNKNOWN_DEPTH"

    if counterparty_mode == "KNOWN_DEALER_NET":
        nets = [float(c.dealer_net_contracts) for c in contracts]  # type: ignore[arg-type]
        known_est = _compute_scenario_from_unit_exposures(
            scenario_name="exchange_verified_dealer_net",
            contracts=contracts,
            dealer_nets=nets,
            unit_gex=unit_gex,
            unit_vex=unit_vex,
            unit_charm=unit_charm,
            underlying_liquidity_dollars=liq,
        )
        max_hir = known_est.hedging_impact_ratio
        if known_est.gex_dollars < 0.0:
            if max_hir is None:
                interp = (
                    "Verified net negative GEX, but underlying depth/liquidity is UNKNOWN_DEPTH: "
                    "cannot classify as absorbable or squeeze-capable."
                )
            elif max_hir >= 0.10:
                interp = (
                    f"Verified net negative GEX with ELEVATED Hedging Impact Ratio (HIR={max_hir:.4f}, "
                    "thresholds UNCALIBRATED): pro-trend hedging pressure is non-trivial, but "
                    "acceleration still requires external price impulse & follow-through."
                )
            else:
                interp = (
                    f"Verified net negative GEX with low HIR={max_hir:.4f} (thresholds UNCALIBRATED): "
                    "same-window liquidity likely absorbs hedging flow."
                )
        else:
            interp = (
                "Verified net non-negative GEX: dealer dynamic hedging is counter-trend "
                "(stabilizing) within the declared scope."
            )

        return DealerExposureReport(
            status=report_status,
            underlying_symbol=underlying_symbol,
            spot=s,
            spot_move_pct=smp,
            vol_shock_abs=vsa,
            trading_days_per_year=tdpy,
            expiry_clock_mode=expiry_clock_mode,
            expiry_scope=expiry_scope,
            covered_expiries=covered_expiries,
            uncovered_scope_note=uncovered_scope_note,
            counterparty_mode=counterparty_mode,
            position_source=position_source,
            available_at=available_at,
            as_of=as_of,
            point_estimate_valid=True,
            known_dealer_estimate=known_est,
            gex_strict_bounds=gex_bounds,
            vex_strict_bounds=vex_bounds,
            charm_strict_bounds=charm_bounds,
            assumption_envelope={"exchange_verified_dealer_net": known_est},
            illustrative_scenarios_note="Exchange-verified net positions provided; strict box bounds shown for reference.",
            gex_interval=(known_est.gex_dollars, known_est.gex_dollars),
            vex_interval=(known_est.vex_dollars, known_est.vex_dollars),
            charm_interval=(known_est.charm_dollars, known_est.charm_dollars),
            gex_sign_can_flip=False,
            underlying_liquidity_dollars=liq,
            liquidity_window=liquidity_window,
            liquidity_status=liquidity_status,
            hir_thresholds_calibration_status=CALIBRATION_STATUS,
            max_hedging_impact_ratio=max_hir,
            blocked_singular_contracts=(),
            american_applicability_warning=american_warning,
            acceleration_trigger_allowed=False,
            regime_interpretation=interp,
        )

    # UNOBSERVED_ASSUMPTION_ENVELOPE: strict mathematical box bounds + 5 illustrative scenarios
    scenarios: Dict[str, List[float]] = {
        "all_dealer_long": [c.open_interest for c in contracts],
        "all_dealer_short": [-c.open_interest for c in contracts],
        "standard_call_long_put_short": [
            c.open_interest if c.option_type == "call" else -c.open_interest
            for c in contracts
        ],
        "inverse_call_short_put_long": [
            -c.open_interest if c.option_type == "call" else c.open_interest
            for c in contracts
        ],
        "balanced_50_50_zero_net": [0.0 for _ in contracts],
    }
    envelope: Dict[str, ExposurePointEstimate] = {
        name: _compute_scenario_from_unit_exposures(
            scenario_name=name,
            contracts=contracts,
            dealer_nets=nets,
            unit_gex=unit_gex,
            unit_vex=unit_vex,
            unit_charm=unit_charm,
            underlying_liquidity_dollars=liq,
        )
        for name, nets in scenarios.items()
    }

    gex_interval = (gex_bounds.strict_lower_bound, gex_bounds.strict_upper_bound)
    vex_interval = (vex_bounds.strict_lower_bound, vex_bounds.strict_upper_bound)
    charm_interval = (charm_bounds.strict_lower_bound, charm_bounds.strict_upper_bound)
    sign_can_flip = (gex_interval[0] < 0.0 < gex_interval[1])
    max_hir = (gex_bounds.strict_upper_bound / liq) if liq is not None else None

    interp = (
        "Counterparty attribution UNOBSERVED: single-point GEX/VEX/Charm is INVALID. "
        f"Strict box bounds under independent N_i in [-OI_i,+OI_i]: "
        f"GEX=[{gex_interval[0]:,.2f}, {gex_interval[1]:,.2f}], "
        f"VEX=[{vex_interval[0]:,.2f}, {vex_interval[1]:,.2f}], "
        f"Charm=[{charm_interval[0]:,.2f}, {charm_interval[1]:,.2f}] USD. "
        "The 5 named scenarios are ILLUSTRATIVE ONLY (not exhaustive for mixed-sign VEX/Charm). "
        f"Liquidity status={liquidity_status}. Do NOT trigger on negative GEX sign."
    )

    return DealerExposureReport(
        status=report_status,
        underlying_symbol=underlying_symbol,
        spot=s,
        spot_move_pct=smp,
        vol_shock_abs=vsa,
        trading_days_per_year=tdpy,
        expiry_clock_mode=expiry_clock_mode,
        expiry_scope=expiry_scope,
        covered_expiries=covered_expiries,
        uncovered_scope_note=uncovered_scope_note,
        counterparty_mode=counterparty_mode,
        position_source=position_source,
        available_at=available_at,
        as_of=as_of,
        point_estimate_valid=False,
        known_dealer_estimate=None,
        gex_strict_bounds=gex_bounds,
        vex_strict_bounds=vex_bounds,
        charm_strict_bounds=charm_bounds,
        assumption_envelope=envelope,
        illustrative_scenarios_note=(
            "The 5 scenarios in assumption_envelope are ILLUSTRATIVE ONLY; "
            "use gex_strict_bounds/vex_strict_bounds/charm_strict_bounds for exact mathematical limits."
        ),
        gex_interval=gex_interval,
        vex_interval=vex_interval,
        charm_interval=charm_interval,
        gex_sign_can_flip=sign_can_flip,
        underlying_liquidity_dollars=liq,
        liquidity_window=liquidity_window,
        liquidity_status=liquidity_status,
        hir_thresholds_calibration_status=CALIBRATION_STATUS,
        max_hedging_impact_ratio=max_hir,
        blocked_singular_contracts=(),
        american_applicability_warning=american_warning,
        acceleration_trigger_allowed=False,
        regime_interpretation=interp,
    )


# =============================================================================
# 5. Joint Research Signal: Volatility Surface x Institutional Capital Flow
# =============================================================================
JointRegimeLabel = Literal[
    "REGIME_BULLISH_CONCORDANCE",
    "REGIME_BEARISH_CONCORDANCE",
    "REGIME_DIVERGENCE",
    "REGIME_LOW_OBSERVABILITY",
    "REGIME_NEUTRAL",
]


@dataclass(frozen=True)
class VolSurfaceFlowJointSignal:
    """Strictly causal research-only joint signal combining Vol Surface shift & Flow."""

    joint_score: float
    surface_directional_score: float
    flow_imbalance_observed: float
    flow_imbalance_bounds: Tuple[float, float]
    observability_discount: float
    stress_penalty: float
    regime: JointRegimeLabel
    as_of: str
    surface_available_at: str
    flow_available_at: str
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    failure_conditions: Tuple[str, ...] = (
        "Fails when unknown_side_notional dominates total flow (observability_discount < 0.25).",
        "Fails during discrete earnings/macro IV crush where RR/BF shifts reflect event-date decay.",
        "Fails if multi-leg dealer-hedged combos are misclassified as directional institutional flow.",
        "UNCALIBRATED research signal (PRODUCTION_WEIGHT = 0.0); never use for live execution.",
    )


def compute_vol_surface_flow_joint_signal(
    rr25_shift: float,
    bf25_shift: float,
    term_slope_shift: float,
    known_buy_notional: float,
    known_sell_notional: float,
    unknown_side_notional: float,
    surface_available_at: str,
    flow_available_at: str,
    as_of: str,
    rr_scale: float = 0.02,
    bf_scale: float = 0.01,
    term_scale: float = 0.02,
    min_observability: float = 0.25,
) -> VolSurfaceFlowJointSignal:
    """Compute strictly causal Volatility Surface x Institutional Flow joint research signal.

    Conventions:
    - rr25_shift > 0: 25D Call IV rose relative to 25D Put IV (bullish skew shift).
    - bf25_shift > 0: 25D Butterfly curvature rose (tail/convexity stress).
    - term_slope_shift > 0: short-dated IV rose relative to long-dated IV (front stress).
    - Unknown-side notional U is NEVER assumed 50/50; it discounts observability lambda_obs
      and widens flow_imbalance_bounds to [(B-S-U)/T, (B-S+U)/T].
    """
    rr = _require_finite(rr25_shift, "rr25_shift")
    bf = _require_finite(bf25_shift, "bf25_shift")
    ts = _require_finite(term_slope_shift, "term_slope_shift")
    buy_n = _require_finite(known_buy_notional, "known_buy_notional")
    sell_n = _require_finite(known_sell_notional, "known_sell_notional")
    unk_n = _require_finite(unknown_side_notional, "unknown_side_notional")
    rr_s = _require_finite(rr_scale, "rr_scale")
    bf_s = _require_finite(bf_scale, "bf_scale")
    ts_s = _require_finite(term_scale, "term_scale")

    if buy_n < 0.0 or sell_n < 0.0 or unk_n < 0.0:
        raise ValueError("Notional flow components must be >= 0")
    if rr_s <= 0.0 or bf_s <= 0.0 or ts_s <= 0.0:
        raise ValueError("Normalization scales must be > 0")

    dt_surf = _parse_iso_timestamp(surface_available_at, "surface_available_at")
    dt_flow = _parse_iso_timestamp(flow_available_at, "flow_available_at")
    dt_asof = _parse_iso_timestamp(as_of, "as_of")
    if dt_surf > dt_asof or dt_flow > dt_asof:
        raise ValueError(
            f"PIT lookahead violation: surface_available_at={surface_available_at}, "
            f"flow_available_at={flow_available_at}, as_of={as_of}."
        )

    total_n = buy_n + sell_n + unk_n
    if total_n <= 0.0:
        return VolSurfaceFlowJointSignal(
            joint_score=0.0,
            surface_directional_score=math.tanh(rr / rr_s),
            flow_imbalance_observed=0.0,
            flow_imbalance_bounds=(0.0, 0.0),
            observability_discount=0.0,
            stress_penalty=1.0 / (1.0 + max(0.0, bf / bf_s) + max(0.0, ts / ts_s)),
            regime="REGIME_LOW_OBSERVABILITY",
            as_of=as_of,
            surface_available_at=surface_available_at,
            flow_available_at=flow_available_at,
        )

    surf_score = math.tanh(rr / rr_s)
    obs_discount = (buy_n + sell_n) / total_n
    flow_imb = (buy_n - sell_n) / total_n
    flow_bounds = ((buy_n - sell_n - unk_n) / total_n, (buy_n - sell_n + unk_n) / total_n)
    stress_pen = 1.0 / (1.0 + max(0.0, bf / bf_s) + max(0.0, ts / ts_s))

    prod = surf_score * flow_imb
    mag = math.sqrt(abs(prod))

    if obs_discount < min_observability:
        regime: JointRegimeLabel = "REGIME_LOW_OBSERVABILITY"
        joint_score = obs_discount * stress_pen * (math.copysign(mag, surf_score) if prod > 0 else 0.0)
    elif abs(surf_score) < 1e-6 or abs(flow_imb) < 1e-6:
        regime = "REGIME_NEUTRAL"
        joint_score = 0.0
    elif prod > 0.0:
        regime = "REGIME_BULLISH_CONCORDANCE" if surf_score > 0.0 else "REGIME_BEARISH_CONCORDANCE"
        joint_score = obs_discount * stress_pen * math.copysign(mag, surf_score)
    else:
        regime = "REGIME_DIVERGENCE"
        joint_score = 0.0

    return VolSurfaceFlowJointSignal(
        joint_score=joint_score,
        surface_directional_score=surf_score,
        flow_imbalance_observed=flow_imb,
        flow_imbalance_bounds=flow_bounds,
        observability_discount=obs_discount,
        stress_penalty=stress_pen,
        regime=regime,
        as_of=as_of,
        surface_available_at=surface_available_at,
        flow_available_at=flow_available_at,
    )
