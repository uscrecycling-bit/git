"""SQRC V3.1 G-MATH02: Options Mathematics Research Module.

Implements institutional-grade options mathematics for SQRC V3.1 research:
1. Black-Scholes-Merton (BSM) analytical pricing and full 1st/2nd/3rd-order Greeks
   (Delta, Gamma, Vega, Theta, Rho, Vanna, Charm, Volga/Vomma, Speed, Zomma)
   with explicit sign/unit conventions, expiry-boundary guards, and central
   finite-difference verification helpers.
2. Heston (1993) stochastic volatility pricing via Albrecher et al. (2007)
   "Little Heston Trap"-free characteristic function and Lewis (2001) single-integral
   Gauss-Legendre quadrature, Feller condition diagnostics, and BSM limit recovery.
3. Volatility surface models: Gatheral (2004, 2014) Raw/JW SVI parameterization
   with Durrleman butterfly no-arbitrage check g(k) >= 0, calendar-spread
   no-arbitrage check, Put-Call parity arbitrage check, and Hagan et al. (2002)
   SABR implied volatility approximation with ATM stability.
4. Cboe-aligned GEX / VEX / Charm Exposure Engine strictly enforcing the four
   SQRC hard constraints verified from Cboe (Mandy Xu, 2023-09-08):
     (1) Explicit expiry & product scope declaration (never hide uncovered book).
     (2) Assumption-sensitivity interval when counterparty is unobserved
         (never emit a fake single-point dealer GEX estimate).
     (3) Explicit Hedging Impact Ratio = |Theoretical Hedge Dollars| / Depth_or_Volume.
     (4) Prohibition against using negative GEX sign alone as an acceleration trigger.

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
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

# =============================================================================
# Governance Constants
# =============================================================================
VERSION: str = "V0.1"
MODULE_ID: str = "SQRC-V3.1-G-MATH02"
RESEARCH_MODE: bool = True
PRODUCTION_WEIGHT: float = 0.0
CALIBRATION_STATUS: str = "UNCALIBRATED"

OptionType = Literal["call", "put"]
ExpiryScopeType = Literal["0DTE_ONLY", "SINGLE_EXPIRY", "MULTI_EXPIRY"]
CounterpartyMode = Literal["KNOWN_DEALER_NET", "UNOBSERVED_ASSUMPTION_ENVELOPE"]

_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT_2: float = math.sqrt(2.0)
_TIME_EPS: float = 1e-10
_VOL_EPS: float = 1e-10

# Precompute 64-point Gauss-Legendre nodes and weights on [-1, 1] for Heston quadrature
_GL_NODES_64, _GL_WEIGHTS_64 = np.polynomial.legendre.leggauss(64)


# =============================================================================
# Normal Distribution Utilities
# =============================================================================
def norm_pdf(x: float) -> float:
    """Standard normal probability density function phi(x)."""
    if abs(x) > 38.0:
        return 0.0
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function Phi(x)."""
    return 0.5 * (1.0 + math.erf(x / _SQRT_2))


def _validate_option_type(option_type: str) -> OptionType:
    ot = option_type.lower().strip()
    if ot not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    return ot  # type: ignore[return-value]


def _validate_bsm_inputs(
    spot: float,
    strike: float,
    time_to_expiry: float,
    sigma: float,
) -> None:
    if not (math.isfinite(spot) and spot > 0.0):
        raise ValueError(f"spot must be finite and > 0, got {spot}")
    if not (math.isfinite(strike) and strike > 0.0):
        raise ValueError(f"strike must be finite and > 0, got {strike}")
    if not (math.isfinite(time_to_expiry) and time_to_expiry >= 0.0):
        raise ValueError(f"time_to_expiry must be finite and >= 0, got {time_to_expiry}")
    if not (math.isfinite(sigma) and sigma >= 0.0):
        raise ValueError(f"sigma must be finite and >= 0, got {sigma}")


# =============================================================================
# 1. Black-Scholes-Merton Pricing & Full 1st/2nd/3rd-Order Greeks
# =============================================================================
@dataclass(frozen=True)
class BSMGreeksResult:
    """Full BSM analytical pricing and 1st/2nd/3rd-order Greeks.

    Unit & sign conventions:
    - price: option value per 1 unit of underlying
    - delta: dV / dS (dimensionless)
    - gamma: d^2V / dS^2 (per dollar^2)
    - vega: dV / dsigma (per 1.00 = 100% vol; divide by 100 for per 1 vol-point)
    - theta: -dV / dT = dV / dt (per year; divide by 252 or 365 for daily decay)
    - rho: dV / dr (per 1.00 = 100% rate)
    - vanna: d^2V / (dS dsigma) = dDelta / dsigma = dVega / dS (per 100% vol)
    - charm: -dDelta / dT = dDelta / dt (per year; divide by 252 for trading-day decay)
    - volga: d^2V / dsigma^2 = dVega / dsigma (per 100% vol^2)
    - speed: d^3V / dS^3 = dGamma / dS
    - zomma: d^3V / (dS^2 dsigma) = dGamma / dsigma
    """

    option_type: OptionType
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    vanna: float
    charm: float
    volga: float
    speed: float
    zomma: float
    d1: Optional[float]
    d2: Optional[float]
    boundary_clamped: bool = False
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
    """Compute analytical BSM price and 1st/2nd/3rd-order Greeks with boundary guards."""
    ot = _validate_option_type(option_type)
    _validate_bsm_inputs(spot, strike, time_to_expiry, sigma)
    if not (math.isfinite(rate) and math.isfinite(dividend_yield)):
        raise ValueError("rate and dividend_yield must be finite")

    disc_q = math.exp(-dividend_yield * time_to_expiry)
    disc_r = math.exp(-rate * time_to_expiry)

    # Boundary guard: T -> 0 or sigma -> 0
    if time_to_expiry <= _TIME_EPS or sigma <= _VOL_EPS:
        fwd_spot = spot * disc_q
        disc_strike = strike * disc_r
        if ot == "call":
            intrinsic = max(fwd_spot - disc_strike, 0.0)
            if fwd_spot > disc_strike:
                delta = disc_q
            elif fwd_spot < disc_strike:
                delta = 0.0
            else:
                delta = 0.5 * disc_q
        else:
            intrinsic = max(disc_strike - fwd_spot, 0.0)
            if fwd_spot < disc_strike:
                delta = -disc_q
            elif fwd_spot > disc_strike:
                delta = 0.0
            else:
                delta = -0.5 * disc_q

        note = (
            "Clamped at expiry/zero-vol boundary (T <= 1e-10 or sigma <= 1e-10); "
            "higher-order Greeks are singular at ATM and set to 0.0."
        )
        return BSMGreeksResult(
            option_type=ot,
            price=intrinsic,
            delta=delta,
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
            boundary_note=note,
        )

    sqrt_t = math.sqrt(time_to_expiry)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (
        math.log(spot / strike)
        + (rate - dividend_yield + 0.5 * sigma * sigma) * time_to_expiry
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
            - rate * strike * disc_r * cdf_d2
            + dividend_yield * spot * disc_q * cdf_d1
        )
        rho = strike * time_to_expiry * disc_r * cdf_d2
    else:
        price = strike * disc_r * cdf_neg_d2 - spot * disc_q * cdf_neg_d1
        delta = -disc_q * cdf_neg_d1
        theta = (
            -(spot * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + rate * strike * disc_r * cdf_neg_d2
            - dividend_yield * spot * disc_q * cdf_neg_d1
        )
        rho = -strike * time_to_expiry * disc_r * cdf_neg_d2

    # Shared 1st/2nd/3rd-order Greeks (identical for Call & Put except Charm when q != 0)
    gamma = (disc_q * pdf_d1) / (spot * vol_sqrt_t)
    vega = spot * disc_q * pdf_d1 * sqrt_t
    vanna = -disc_q * pdf_d1 * (d2 / sigma)
    volga = vega * (d1 * d2 / sigma)
    speed = -(gamma / spot) * (d1 / vol_sqrt_t + 1.0)
    zomma = gamma * ((d1 * d2 - 1.0) / sigma)

    charm_common = (
        disc_q
        * pdf_d1
        * (2.0 * (rate - dividend_yield) * time_to_expiry - d2 * vol_sqrt_t)
        / (2.0 * time_to_expiry * vol_sqrt_t)
    )
    if ot == "call":
        charm = dividend_yield * disc_q * cdf_d1 - charm_common
    else:
        charm = -dividend_yield * disc_q * cdf_neg_d1 - charm_common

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

    # Mixed partials via central differences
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
    speed_fd = (g_sp - g_sm) / (2.0 * ds)

    g_vp = bsm_price_and_greeks(spot, strike, time_to_expiry, rate, sigma + dsigma, ot, dividend_yield).gamma
    g_vm = bsm_price_and_greeks(spot, strike, time_to_expiry, rate, sigma - dsigma, ot, dividend_yield).gamma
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
    """Solve for BSM implied volatility via safeguarded Newton-Raphson + bisection."""
    ot = _validate_option_type(option_type)
    _validate_bsm_inputs(spot, strike, time_to_expiry, 0.2)
    if time_to_expiry <= _TIME_EPS:
        raise ValueError("Cannot invert implied volatility at T <= 1e-10")

    disc_q = math.exp(-dividend_yield * time_to_expiry)
    disc_r = math.exp(-rate * time_to_expiry)
    if ot == "call":
        lower_bound = max(spot * disc_q - strike * disc_r, 0.0)
        upper_bound = spot * disc_q
    else:
        lower_bound = max(strike * disc_r - spot * disc_q, 0.0)
        upper_bound = strike * disc_r

    if target_price < lower_bound - 1e-10 or target_price > upper_bound + 1e-10:
        raise ValueError(
            f"target_price={target_price} violates BSM no-arbitrage bounds "
            f"[{lower_bound}, {upper_bound}]"
        )

    lo, hi = 1e-6, 5.0
    while bsm_price(spot, strike, time_to_expiry, rate, hi, ot, dividend_yield) < target_price and hi < 50.0:
        hi *= 2.0

    vol = 0.25
    for _ in range(max_iter):
        res = bsm_price_and_greeks(spot, strike, time_to_expiry, rate, vol, ot, dividend_yield)
        diff = res.price - target_price
        if abs(diff) < tol:
            return vol
        if diff < 0.0:
            lo = max(lo, vol)
        else:
            hi = min(hi, vol)
        if res.vega > 1e-12:
            cand = vol - diff / res.vega
            if lo < cand < hi:
                vol = cand
                continue
        vol = 0.5 * (lo + hi)
        if hi - lo < tol:
            return vol
    return vol


# =============================================================================
# 2. Heston (1993) Stochastic Volatility Model (Albrecher 2007 + Lewis 2001)
# =============================================================================
@dataclass(frozen=True)
class HestonParams:
    """Parameters of the Heston (1993) stochastic volatility model."""

    v0: float      # Initial variance (> 0)
    kappa: float   # Mean-reversion speed (> 0)
    theta: float   # Long-run variance (> 0)
    xi: float      # Vol-of-vol (>= 0)
    rho: float     # Spot-variance Brownian correlation in (-1, 1)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.v0) and self.v0 > 0.0):
            raise ValueError(f"v0 must be > 0, got {self.v0}")
        if not (math.isfinite(self.kappa) and self.kappa > 0.0):
            raise ValueError(f"kappa must be > 0, got {self.kappa}")
        if not (math.isfinite(self.theta) and self.theta > 0.0):
            raise ValueError(f"theta must be > 0, got {self.theta}")
        if not (math.isfinite(self.xi) and self.xi >= 0.0):
            raise ValueError(f"xi must be >= 0, got {self.xi}")
        if not (math.isfinite(self.rho) and -1.0 < self.rho < 1.0):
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
    of centered log-return X_T = ln(S_T / F_T), where F_T = S_0 * exp((r-q)T).
    """
    t = time_to_expiry
    if t <= _TIME_EPS:
        return 1.0 + 0.0j

    # Deterministic variance limit when xi -> 0 (exact recovery of BSM)
    if params.xi < 1e-8:
        avg_var = params.theta + (params.v0 - params.theta) * (
            1.0 - math.exp(-params.kappa * t)
        ) / (params.kappa * t)
        return cmath.exp(-0.5 * avg_var * t * (u * u + 1j * u))

    iu = 1j * u
    b_term = params.kappa - params.rho * params.xi * iu
    xi_sq = params.xi * params.xi
    d = cmath.sqrt(b_term * b_term + xi_sq * (u * u + iu))
    # Enforce Re(d) >= 0 so |exp(-d*T)| <= 1 (Albrecher et al. 2007 Formulation 2)
    if d.real < 0.0:
        d = -d

    denom = b_term + d
    if abs(denom) < 1e-15:
        g = 0.0 + 0.0j
        b_minus_d_over_xi2 = 0.0 + 0.0j
    else:
        # Rationalized identity (b - d) = -xi^2 * (u^2 + i*u) / (b + d)
        # avoids catastrophic cancellation as xi -> 0.
        b_minus_d_over_xi2 = -(u * u + iu) / denom
        g = (xi_sq * b_minus_d_over_xi2) / denom

    exp_neg_dt = cmath.exp(-d * t)
    one_minus_g = 1.0 - g
    one_minus_g_exp = 1.0 - g * exp_neg_dt

    # Rewrite log((1 - g*e^{-dT}) / (1 - g)) = log(1 + z) with z = g*(1 - e^{-dT}) / (1 - g)
    z_over_xi2 = (b_minus_d_over_xi2 / denom) * ((1.0 - exp_neg_dt) / one_minus_g) if abs(denom) >= 1e-15 else 0.0j
    z_val = xi_sq * z_over_xi2
    if abs(z_val) < 1e-5:
        # Exact Taylor series for log(1 + z) / xi^2 avoiding cancellation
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
    u_segments: Tuple[Tuple[float, float], ...] = ((0.0, 10.0), (10.0, 50.0), (50.0, 200.0)),
) -> HestonPriceResult:
    """Price European call/put under Heston (1993) using Lewis (2001) + Gauss-Legendre.

    Lewis (2001) formula:
        C = S*e^{-qT} - (sqrt(S*K)*e^{-(r+q)T/2} / pi)
            * int_0^inf Re[exp(i*u*ln(F/K)) * psi(u - i/2)] / (u^2 + 1/4) du
    Put is obtained via exact Put-Call Parity.
    """
    ot = _validate_option_type(option_type)
    _validate_bsm_inputs(spot, strike, time_to_expiry, math.sqrt(params.v0))
    feller = check_feller_condition(params)

    disc_q = math.exp(-dividend_yield * time_to_expiry)
    disc_r = math.exp(-rate * time_to_expiry)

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

    forward = spot * math.exp((rate - dividend_yield) * time_to_expiry)
    log_fk = math.log(forward / strike)

    integral = 0.0
    u_max = 0.0
    for a, b in u_segments:
        u_max = max(u_max, b)
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        for node, weight in zip(_GL_NODES_64, _GL_WEIGHTS_64):
            u = mid + half * float(node)
            cf_val = heston_centered_cf(u - 0.5j, time_to_expiry, params)
            integrand = (cmath.exp(1j * u * log_fk) * cf_val).real / (u * u + 0.25)
            integral += half * float(weight) * integrand

    call_price = (
        spot * disc_q
        - (math.sqrt(spot * strike) * math.exp(-0.5 * (rate + dividend_yield) * time_to_expiry) / math.pi)
        * integral
    )
    call_price = max(call_price, max(spot * disc_q - strike * disc_r, 0.0))

    if ot == "call":
        price = call_price
    else:
        price = max(call_price - spot * disc_q + strike * disc_r, 0.0)

    iv: Optional[float] = None
    if compute_iv:
        try:
            iv = implied_volatility_bsm(
                target_price=price,
                spot=spot,
                strike=strike,
                time_to_expiry=time_to_expiry,
                rate=rate,
                option_type=ot,
                dividend_yield=dividend_yield,
            )
        except ValueError:
            iv = None

    return HestonPriceResult(
        option_type=ot,
        price=price,
        implied_vol=iv,
        feller=feller,
        integration_upper_bound=u_max,
    )


# =============================================================================
# 3. Volatility Surface: SVI (Gatheral 2004/2014) & SABR (Hagan 2002)
# =============================================================================
@dataclass(frozen=True)
class RawSVIParams:
    """Raw SVI total-variance parameterization:
    w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))
    where k = ln(K / F) is log-moneyness and w(k) = sigma_imp^2 * T.
    """

    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def __post_init__(self) -> None:
        if self.b < 0.0:
            raise ValueError(f"SVI b must be >= 0, got {self.b}")
        if not (-1.0 < self.rho < 1.0):
            raise ValueError(f"SVI rho must be in (-1, 1), got {self.rho}")
        if self.sigma <= 0.0:
            raise ValueError(f"SVI sigma must be > 0, got {self.sigma}")


def svi_total_variance(k: float, params: RawSVIParams) -> Tuple[float, float, float]:
    """Return (w(k), w'(k), w''(k)) for Raw SVI at log-moneyness k = ln(K/F)."""
    dk = k - params.m
    root = math.sqrt(dk * dk + params.sigma * params.sigma)
    w = params.a + params.b * (params.rho * dk + root)
    dw = params.b * (params.rho + dk / root)
    d2w = params.b * (params.sigma * params.sigma) / (root * root * root)
    return w, dw, d2w


def svi_implied_vol(k: float, time_to_expiry: float, params: RawSVIParams) -> float:
    """Convert SVI total variance w(k) to annualized implied volatility sqrt(w(k)/T)."""
    if time_to_expiry <= 0.0:
        raise ValueError("time_to_expiry must be > 0")
    w, _, _ = svi_total_variance(k, params)
    if w < 0.0:
        raise ValueError(f"Negative SVI total variance w({k}) = {w}")
    return math.sqrt(w / time_to_expiry)


def svi_raw_to_jw(params: RawSVIParams, time_to_expiry: float) -> Dict[str, float]:
    """Convert Raw SVI parameters to Gatheral-Jacquier Jump-Wings (JW) parameters:
    (v_t, psi_t, p_t, c_t, v_tilde_t).
    """
    if time_to_expiry <= 0.0:
        raise ValueError("time_to_expiry must be > 0")
    w0, dw0, _ = svi_total_variance(0.0, params)
    if w0 <= 0.0:
        raise ValueError(f"ATM total variance must be > 0, got {w0}")
    v_t = w0 / time_to_expiry
    sqrt_w0 = math.sqrt(w0)
    psi_t = dw0 / (2.0 * sqrt_w0)
    p_t = params.b * (1.0 - params.rho) / sqrt_w0
    c_t = params.b * (1.0 + params.rho) / sqrt_w0
    w_min = params.a + params.b * params.sigma * math.sqrt(1.0 - params.rho * params.rho)
    v_tilde_t = w_min / time_to_expiry
    return {
        "v_t": v_t,
        "psi_t": psi_t,
        "p_t": p_t,
        "c_t": c_t,
        "v_tilde_t": v_tilde_t,
    }


def durrleman_g(k: float, w: float, dw: float, d2w: float) -> float:
    """Gatheral-Jacquier (2014) Durrleman butterfly no-arbitrage function g(k).

    g(k) = (1 - k * w' / (2 * w))^2 - (w'^2 / 4) * (1 / w + 1 / 4) + w'' / 2.
    No butterfly arbitrage requires w(k) > 0 and g(k) >= 0 for all k.
    """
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
        else [float(x) for x in k_grid]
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

    # Rogers-Lee (2004) asymptotic slope bound: b * (1 + |rho|) <= 2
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
    ks = np.asarray(k_grid, dtype=float)
    ws = np.asarray(w_grid, dtype=float)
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
    if t2 <= t1 or t1 <= 0.0:
        raise ValueError(f"Require 0 < t1 < t2, got t1={t1}, t2={t2}")
    grid = (
        np.linspace(-2.0, 2.0, 401).tolist()
        if k_grid is None
        else [float(x) for x in k_grid]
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
        t1=t1,
        t2=t2,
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
    lhs = call_price - put_price
    rhs = spot * math.exp(-dividend_yield * time_to_expiry) - strike * math.exp(-rate * time_to_expiry)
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

    alpha: float  # Initial vol (> 0)
    beta: float   # CEV exponent in [0, 1]
    rho: float    # Correlation in (-1, 1)
    nu: float     # Vol-of-vol (>= 0)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.alpha) and self.alpha > 0.0):
            raise ValueError(f"SABR alpha must be > 0, got {self.alpha}")
        if not (math.isfinite(self.beta) and 0.0 <= self.beta <= 1.0):
            raise ValueError(f"SABR beta must be in [0, 1], got {self.beta}")
        if not (math.isfinite(self.rho) and -1.0 < self.rho < 1.0):
            raise ValueError(f"SABR rho must be in (-1, 1), got {self.rho}")
        if not (math.isfinite(self.nu) and self.nu >= 0.0):
            raise ValueError(f"SABR nu must be >= 0, got {self.nu}")


def sabr_implied_vol(
    forward: float,
    strike: float,
    time_to_expiry: float,
    params: SABRParams,
) -> float:
    """Hagan et al. (2002) asymptotic Black implied volatility for SABR with ATM stability."""
    if forward <= 0.0 or strike <= 0.0:
        raise ValueError("forward and strike must be > 0")
    if time_to_expiry < 0.0:
        raise ValueError("time_to_expiry must be >= 0")

    alpha, beta, rho, nu = params.alpha, params.beta, params.rho, params.nu
    one_minus_beta = 1.0 - beta

    # Smooth ATM limit guard
    if abs(forward - strike) / forward < 1e-7:
        f_pow = forward ** one_minus_beta
        term1 = (one_minus_beta * one_minus_beta / 24.0) * (alpha * alpha) / (f_pow * f_pow)
        term2 = 0.25 * rho * beta * nu * alpha / f_pow
        term3 = ((2.0 - 3.0 * rho * rho) / 24.0) * nu * nu
        return (alpha / f_pow) * (1.0 + (term1 + term2 + term3) * time_to_expiry)

    fk = forward * strike
    fk_pow = fk ** (0.5 * one_minus_beta)
    log_fk = math.log(forward / strike)
    log_fk_sq = log_fk * log_fk

    z = (nu / alpha) * fk_pow * log_fk
    if abs(z) < 1e-8:
        z_over_x = 1.0
    else:
        rad = math.sqrt(max(1.0 - 2.0 * rho * z + z * z, 1e-18))
        x_z = math.log((rad + z - rho) / (1.0 - rho))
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
    ) * time_to_expiry

    return (alpha / denom_prefactor) * z_over_x * corr_t


# =============================================================================
# 4. Cboe-Aligned GEX / VEX / Charm Exposure Engine
# =============================================================================
@dataclass(frozen=True)
class OptionContractSnapshot:
    """Single option contract snapshot for dealer exposure analysis.

    dealer_net_contracts convention (when known from exchange-level data):
      > 0 => dealer is NET LONG contracts (positive gamma)
      < 0 => dealer is NET SHORT contracts (negative gamma)
      None => counterparty attribution is UNOBSERVED (must use assumption envelope)
    """

    strike: float
    expiry_years: float
    option_type: OptionType
    iv: float
    open_interest: float
    expiry_label: str = "UNSPECIFIED"
    contract_multiplier: float = 100.0
    dealer_net_contracts: Optional[float] = None

    def __post_init__(self) -> None:
        _validate_option_type(self.option_type)
        if self.open_interest < 0.0:
            raise ValueError(f"open_interest must be >= 0, got {self.open_interest}")
        if self.contract_multiplier <= 0.0:
            raise ValueError(f"contract_multiplier must be > 0, got {self.contract_multiplier}")


@dataclass(frozen=True)
class ExposurePointEstimate:
    """Dollar exposure breakdown for a specific dealer-net positioning scenario.

    Definitions (dealer portfolio perspective):
    - gex_dollars: sum_i N_i * M * Gamma_i * S^2 * spot_move_pct
      (+ => dealer long gamma / counter-trend stabilizing; - => dealer short gamma / pro-trend)
    - vex_dollars: sum_i N_i * M * Vanna_i * S * vol_shock_abs
      (dollar Delta change of dealer option book for +vol_shock_abs IV move;
       dealer re-hedge trade in underlying is -vex_dollars)
    - charm_dollars: sum_i N_i * M * Charm_i * S * (1 / trading_days_per_year)
      (dollar Delta change of dealer option book per 1 trading day of time decay;
       dealer re-hedge trade in underlying is -charm_dollars)
    """

    scenario_name: str
    gex_dollars: float
    vex_dollars: float
    charm_dollars: float
    hedging_impact_ratio: Optional[float]
    impact_classification: str
    per_strike_gex: Dict[float, float]


@dataclass(frozen=True)
class DealerExposureReport:
    """Cboe-aligned dealer GEX/VEX/Charm report enforcing all 4 SQRC hard constraints."""

    underlying_symbol: str
    spot: float
    spot_move_pct: float
    vol_shock_abs: float
    trading_days_per_year: float
    # Constraint 1: Explicit expiry & product scope declaration
    expiry_scope: ExpiryScopeType
    covered_expiries: Tuple[str, ...]
    uncovered_scope_note: str
    # Constraint 2: Counterparty mode & assumption sensitivity envelope
    counterparty_mode: CounterpartyMode
    point_estimate_valid: bool
    known_dealer_estimate: Optional[ExposurePointEstimate]
    assumption_envelope: Dict[str, ExposurePointEstimate]
    gex_interval: Tuple[float, float]
    vex_interval: Tuple[float, float]
    charm_interval: Tuple[float, float]
    gex_sign_can_flip: bool
    # Constraint 3: Hedging Impact Ratio
    underlying_liquidity_dollars: Optional[float]
    max_hedging_impact_ratio: Optional[float]
    # Constraint 4: Anti-single-sign-trigger guard
    acceleration_trigger_allowed: bool
    regime_interpretation: str
    governance: Dict[str, object] = field(
        default_factory=lambda: {
            "module_id": MODULE_ID,
            "production_weight": PRODUCTION_WEIGHT,
            "calibration_status": CALIBRATION_STATUS,
        }
    )


def _classify_hir(hir: Optional[float]) -> str:
    if hir is None:
        return "UNKNOWN_LIQUIDITY"
    if hir < 0.01:
        return "ABSORBED_LOW_IMPACT"
    if hir < 0.10:
        return "MODERATE_IMPACT"
    return "ELEVATED_SQUEEZE_CAPABLE_IMPACT"


def _compute_scenario_exposure(
    scenario_name: str,
    contracts: Sequence[OptionContractSnapshot],
    dealer_nets: Sequence[float],
    spot: float,
    rate: float,
    dividend_yield: float,
    spot_move_pct: float,
    vol_shock_abs: float,
    trading_days_per_year: float,
    underlying_liquidity_dollars: Optional[float],
) -> ExposurePointEstimate:
    gex_total = 0.0
    vex_total = 0.0
    charm_total = 0.0
    per_strike: Dict[float, float] = {}

    dt_day = 1.0 / trading_days_per_year
    for c, net_qty in zip(contracts, dealer_nets):
        g = bsm_price_and_greeks(
            spot=spot,
            strike=c.strike,
            time_to_expiry=c.expiry_years,
            rate=rate,
            sigma=c.iv,
            option_type=c.option_type,
            dividend_yield=dividend_yield,
        )
        notional_scale = net_qty * c.contract_multiplier
        gex_i = notional_scale * g.gamma * spot * spot * spot_move_pct
        vex_i = notional_scale * g.vanna * spot * vol_shock_abs
        charm_i = notional_scale * g.charm * spot * dt_day

        gex_total += gex_i
        vex_total += vex_i
        charm_total += charm_i
        per_strike[c.strike] = per_strike.get(c.strike, 0.0) + gex_i

    hir: Optional[float] = None
    if underlying_liquidity_dollars is not None:
        if underlying_liquidity_dollars <= 0.0:
            raise ValueError("underlying_liquidity_dollars must be > 0 when provided")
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
    underlying_liquidity_dollars: Optional[float] = None,
    uncovered_scope_note: Optional[str] = None,
) -> DealerExposureReport:
    """Compute Cboe-aligned dealer GEX/VEX/Charm report with strict SQRC constraints."""
    if spot <= 0.0:
        raise ValueError(f"spot must be > 0, got {spot}")
    if spot_move_pct <= 0.0:
        raise ValueError(f"spot_move_pct must be > 0, got {spot_move_pct}")
    if not contracts:
        raise ValueError("contracts must be non-empty")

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

    if counterparty_mode == "KNOWN_DEALER_NET":
        if any(c.dealer_net_contracts is None for c in contracts):
            raise ValueError(
                "KNOWN_DEALER_NET mode requires explicit dealer_net_contracts on every contract; "
                "use UNOBSERVED_ASSUMPTION_ENVELOPE when counterparty is unobserved."
            )
        nets = [float(c.dealer_net_contracts) for c in contracts]  # type: ignore[arg-type]
        known_est = _compute_scenario_exposure(
            scenario_name="exchange_verified_dealer_net",
            contracts=contracts,
            dealer_nets=nets,
            spot=spot,
            rate=rate,
            dividend_yield=dividend_yield,
            spot_move_pct=spot_move_pct,
            vol_shock_abs=vol_shock_abs,
            trading_days_per_year=trading_days_per_year,
            underlying_liquidity_dollars=underlying_liquidity_dollars,
        )
        gex_interval = (known_est.gex_dollars, known_est.gex_dollars)
        vex_interval = (known_est.vex_dollars, known_est.vex_dollars)
        charm_interval = (known_est.charm_dollars, known_est.charm_dollars)
        max_hir = known_est.hedging_impact_ratio
        sign_can_flip = False

        if known_est.gex_dollars < 0.0:
            if max_hir is not None and max_hir >= 0.10:
                interp = (
                    "Verified net negative GEX with ELEVATED Hedging Impact Ratio "
                    f"(HIR={max_hir:.4f}): pro-trend hedging pressure is non-trivial, "
                    "but acceleration still requires external price impulse & follow-through "
                    "(never triggered by negative GEX sign alone)."
                )
            else:
                interp = (
                    "Verified net negative GEX, but Hedging Impact Ratio is low/unknown "
                    f"(HIR={max_hir}): underlying book likely absorbs hedging flow "
                    "(consistent with Cboe 2023-08-15 15:30 stabilization at -0.13% of futures vol)."
                )
        else:
            interp = (
                "Verified net non-negative GEX: dealer dynamic hedging is counter-trend "
                "(dampening/stabilizing) within the declared scope."
            )

        return DealerExposureReport(
            underlying_symbol=underlying_symbol,
            spot=spot,
            spot_move_pct=spot_move_pct,
            vol_shock_abs=vol_shock_abs,
            trading_days_per_year=trading_days_per_year,
            expiry_scope=expiry_scope,
            covered_expiries=covered_expiries,
            uncovered_scope_note=uncovered_scope_note,
            counterparty_mode=counterparty_mode,
            point_estimate_valid=True,
            known_dealer_estimate=known_est,
            assumption_envelope={"exchange_verified_dealer_net": known_est},
            gex_interval=gex_interval,
            vex_interval=vex_interval,
            charm_interval=charm_interval,
            gex_sign_can_flip=sign_can_flip,
            underlying_liquidity_dollars=underlying_liquidity_dollars,
            max_hedging_impact_ratio=max_hir,
            acceleration_trigger_allowed=False,
            regime_interpretation=interp,
        )

    # UNOBSERVED_ASSUMPTION_ENVELOPE mode: refuse fake single-point estimate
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

    envelope: Dict[str, ExposurePointEstimate] = {}
    for name, nets in scenarios.items():
        envelope[name] = _compute_scenario_exposure(
            scenario_name=name,
            contracts=contracts,
            dealer_nets=nets,
            spot=spot,
            rate=rate,
            dividend_yield=dividend_yield,
            spot_move_pct=spot_move_pct,
            vol_shock_abs=vol_shock_abs,
            trading_days_per_year=trading_days_per_year,
            underlying_liquidity_dollars=underlying_liquidity_dollars,
        )

    gex_vals = [e.gex_dollars for e in envelope.values()]
    vex_vals = [e.vex_dollars for e in envelope.values()]
    charm_vals = [e.charm_dollars for e in envelope.values()]
    hir_vals = [e.hedging_impact_ratio for e in envelope.values() if e.hedging_impact_ratio is not None]

    gex_interval = (min(gex_vals), max(gex_vals))
    vex_interval = (min(vex_vals), max(vex_vals))
    charm_interval = (min(charm_vals), max(charm_vals))
    sign_can_flip = (gex_interval[0] < 0.0 < gex_interval[1])
    max_hir = max(hir_vals) if hir_vals else None

    interp = (
        "Counterparty attribution UNOBSERVED: single-point GEX is INVALID. "
        f"Assumption envelope spans [{gex_interval[0]:,.2f}, {gex_interval[1]:,.2f}] USD "
        f"(sign_can_flip={sign_can_flip}). Do NOT use negative GEX sign as an acceleration trigger."
    )

    return DealerExposureReport(
        underlying_symbol=underlying_symbol,
        spot=spot,
        spot_move_pct=spot_move_pct,
        vol_shock_abs=vol_shock_abs,
        trading_days_per_year=trading_days_per_year,
        expiry_scope=expiry_scope,
        covered_expiries=covered_expiries,
        uncovered_scope_note=uncovered_scope_note,
        counterparty_mode=counterparty_mode,
        point_estimate_valid=False,
        known_dealer_estimate=None,
        assumption_envelope=envelope,
        gex_interval=gex_interval,
        vex_interval=vex_interval,
        charm_interval=charm_interval,
        gex_sign_can_flip=sign_can_flip,
        underlying_liquidity_dollars=underlying_liquidity_dollars,
        max_hedging_impact_ratio=max_hir,
        acceleration_trigger_allowed=False,
        regime_interpretation=interp,
    )
