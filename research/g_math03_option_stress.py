"""SQRC V3.1 G-MATH03 V0.2.1: 期权组合压力测试数学模型（Option-Portfolio Stress Testing）。

所属框架：SQRC V3.0 统一框架（shared/设计/SQRC-V3.0-统一框架.md — SQRC-OIE O11 情景压力测试 / O14 尾部风险）
研究纪律：PRODUCTION_WEIGHT = 0.0, CALIBRATION_STATUS = "UNCALIBRATED", RESEARCH_ONLY = True

核心数学组件：
  1. 精确 Black-Scholes-Merton（BSM）全量重定价 vs 一阶（Delta）及二阶泰勒展开（Delta-Gamma-Vega-Vanna-Theta）：
     - 支持任意多腿组合（Call / Put / Stock 现货，含 Wheel 卖 Put、Covered Call、垂直价差、宽跨式、铁鹰等）。
     - 精确解析高阶 Greeks：Delta、Gamma、Vega、Vanna、Volga、Theta，并显式量化极端冲击下的泰勒近似失效误差。
  2. IV 曲面联合冲击：
     - 支持平行波动率跳升（iv_shift）叠加左尾偏斜陡峭化（skew_shift_per_10pct_otm）与短期限放大（short_term_vol_multiplier）。
  3. 风格化 Reg-T / 卖 Put 保证金压力（显式标注 STYLIZED_REG_T_MARGIN_NOT_BROKER_EXACT）：
     - 计算冲击前后保证金（initial_margin / stressed_margin）、冲击后权益、追保缺口（margin_call_shortfall）与强平穿仓标记。
  4. 流动性与买卖价差滑点压力（Liquidity / Bid-Ask Slippage Stress）：
     - 在极端行情下按 spread_widening_multiplier 放大期权买卖半价差与股票滑点，计算平仓流动性成本及扣滑点后净损益与强平风险。
  5. EVT / Copula 驱动联合极端情景网格（build_evt_copula_stress_scenarios）：
     - 将标的 GPD VaR/ES 左尾暴跌与 IV 暴涨、Clayton/Student-t 跨资产同步崩盘相依系数联动生成压力测试矩阵。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from research.g_math03_extreme_risk import (
    CALIBRATION_STATUS,
    MODULE_ID,
    MODULE_VERSION,
    PRODUCTION_WEIGHT,
    RESEARCH_ONLY,
    WHEEL_UNDERLYING_PROXY_LIMITATION,
    evt_var_es,
)

STYLIZED_REG_T_MARGIN_NOT_BROKER_EXACT: str = (
    "STYLIZED_REG_T_MARGIN_NOT_BROKER_EXACT: Stylized Reg-T margin formulas "
    "(20% underlying - OTM + premium, floor 10% strike + premium, or cash-secured cap) "
    "are approximations; actual broker house/portfolio margin varies by broker, "
    "concentration rules, and intraday volatility surcharges."
)


# ---------------------------------------------------------------------------
# 数据结构定义
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PortfolioLeg:
    """期权/股票组合单腿定义。"""

    leg_type: str  # "call" | "put" | "stock"
    quantity: float  # 正数=多头，负数=空头（期权为合约张数，股票为股数）
    strike: Optional[float] = None  # 股票腿为 None
    expiry_years: float = 0.0  # 剩余到期时间（年），股票腿忽略
    implied_vol: float = 0.0  # 隐含波动率（如 0.35 表示 35%），股票腿忽略
    multiplier: float = 100.0  # 期权默认 100 股/张，股票腿自动按 1 处理
    bid_ask_half_spread_pct: float = 0.02  # 常态期权买卖半价差占理论价比例（如 2%）
    stock_slippage_bps: float = 5.0  # 常态股票平仓滑点（基点 bps）
    label: str = ""


@dataclass(frozen=True)
class BSMGreeks:
    """单份期权/股票的精确 BSM 理论价与一/二阶 Greeks（每股口径）。"""

    price: float
    delta: float
    gamma: float
    vega: float
    vanna: float
    volga: float
    theta: float


@dataclass(frozen=True)
class StressScenario:
    """联合极端压力情景定义（标的暴跌 + IV 曲面冲击 + 时间推移 + 流动性价差放大）。"""

    name: str
    spot_shock_pct: float  # 如 -0.25 表示标的暴跌 25%
    iv_parallel_shift: float = 0.0  # 如 +0.25 表示平行 IV 跳升 +25 vol pts
    dt_years: float = 0.0  # 经过时间（年），如 1/252 表示 1 个交易日
    skew_shift_per_10pct_otm: float = 0.0  # OTM Put 偏斜陡峭化：每 10% 虚值额外增加的 IV
    short_term_vol_multiplier: float = 1.0  # 短期限（T < 30 天）IV 冲击放大倍数
    spread_widening_multiplier: float = 3.0  # 极端行情下买卖价差放大倍数（默认 3x）
    source_note: str = "USER_SCENARIO"


@dataclass(frozen=True)
class OptionStressScenarioResult:
    """单个压力情景下的精确重定价、泰勒近似误差、保证金与流动性压力结果。"""

    scenario_name: str
    spot_initial: float
    spot_stressed: float
    spot_shock_pct: float
    iv_parallel_shift: float
    dt_years: float
    initial_portfolio_value: float
    stressed_portfolio_value: float
    exact_pnl: float
    delta_only_pnl: float
    taylor_2nd_order_pnl: float
    taylor_with_volga_pnl: float
    taylor_vs_exact_error: float
    relative_taylor_error: float
    delta_only_vs_exact_error: float
    liquidity_exit_cost: float
    net_pnl_after_liquidity: float
    initial_margin: float
    stressed_margin: float
    initial_equity: float
    equity_after_shock: float
    equity_after_shock_and_liquidity: float
    margin_call_shortfall: float
    margin_call_shortfall_after_liquidity: float
    liquidation_breach: bool
    liquidation_breach_after_liquidity: bool
    margin_disclaimer: str = STYLIZED_REG_T_MARGIN_NOT_BROKER_EXACT
    wheel_proxy_limitation: str = WHEEL_UNDERLYING_PROXY_LIMITATION
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS


@dataclass(frozen=True)
class OptionPortfolioStressReport:
    """期权组合多情景压力测试汇总报告。"""

    spot_initial: float
    risk_free_rate: float
    dividend_yield: float
    initial_equity: float
    cash_secured_put_cap: bool
    portfolio_value: float
    portfolio_delta_dollars: float
    portfolio_gamma_dollars: float
    portfolio_vega: float
    portfolio_vanna: float
    portfolio_theta_daily: float
    scenarios: Tuple[OptionStressScenarioResult, ...]
    worst_exact_pnl: float
    worst_net_pnl_after_liquidity: float
    any_liquidation_breach: bool
    any_liquidation_breach_after_liquidity: bool
    margin_disclaimer: str = STYLIZED_REG_T_MARGIN_NOT_BROKER_EXACT
    wheel_proxy_limitation: str = WHEEL_UNDERLYING_PROXY_LIMITATION
    production_weight: float = PRODUCTION_WEIGHT
    calibration_status: str = CALIBRATION_STATUS
    module_id: str = MODULE_ID
    module_version: str = MODULE_VERSION
    research_only: bool = RESEARCH_ONLY


# ---------------------------------------------------------------------------
# 一、精确 BSM 定价与解析高阶 Greeks
# ---------------------------------------------------------------------------
def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bsm_price_and_greeks(
    option_type: str,
    spot: float,
    strike: float,
    expiry_years: float,
    implied_vol: float,
    risk_free_rate: float = 0.04,
    dividend_yield: float = 0.0,
) -> BSMGreeks:
    """精确欧式 BSM 期权定价与解析 Greeks（Delta/Gamma/Vega/Vanna/Volga/Theta）。"""
    opt = option_type.lower()
    if opt not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    for val, name in (
        (spot, "spot"),
        (strike, "strike"),
        (expiry_years, "expiry_years"),
        (implied_vol, "implied_vol"),
        (risk_free_rate, "risk_free_rate"),
        (dividend_yield, "dividend_yield"),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val}")
    if spot <= 0.0 or strike <= 0.0:
        raise ValueError("spot and strike must be positive")
    if expiry_years < 0.0:
        raise ValueError("expiry_years must be >= 0")
    if implied_vol <= 0.0 and expiry_years > 0.0:
        raise ValueError("implied_vol must be positive for expiry_years > 0")

    if expiry_years == 0.0:
        if opt == "call":
            intrinsic = max(spot - strike, 0.0)
            delta = 1.0 if spot > strike else (0.5 if spot == strike else 0.0)
        else:
            intrinsic = max(strike - spot, 0.0)
            delta = -1.0 if spot < strike else (-0.5 if spot == strike else 0.0)
        return BSMGreeks(
            price=intrinsic, delta=delta, gamma=0.0, vega=0.0, vanna=0.0, volga=0.0, theta=0.0
        )

    sqrt_t = math.sqrt(expiry_years)
    vol_sqrt_t = implied_vol * sqrt_t
    disc_q = math.exp(-dividend_yield * expiry_years)
    disc_r = math.exp(-risk_free_rate * expiry_years)

    d1 = (
        math.log(spot / strike)
        + (risk_free_rate - dividend_yield + 0.5 * implied_vol * implied_vol) * expiry_years
    ) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    pdf_d1 = _norm_pdf(d1)
    cdf_d1 = _norm_cdf(d1)
    cdf_d2 = _norm_cdf(d2)

    if opt == "call":
        price = spot * disc_q * cdf_d1 - strike * disc_r * cdf_d2
        delta = disc_q * cdf_d1
        theta = (
            -(spot * disc_q * pdf_d1 * implied_vol) / (2.0 * sqrt_t)
            - risk_free_rate * strike * disc_r * cdf_d2
            + dividend_yield * spot * disc_q * cdf_d1
        )
    else:
        cdf_md1 = _norm_cdf(-d1)
        cdf_md2 = _norm_cdf(-d2)
        price = strike * disc_r * cdf_md2 - spot * disc_q * cdf_md1
        delta = disc_q * (cdf_d1 - 1.0)
        theta = (
            -(spot * disc_q * pdf_d1 * implied_vol) / (2.0 * sqrt_t)
            + risk_free_rate * strike * disc_r * cdf_md2
            - dividend_yield * spot * disc_q * cdf_md1
        )

    gamma = (disc_q * pdf_d1) / (spot * vol_sqrt_t)
    vega = spot * disc_q * pdf_d1 * sqrt_t
    vanna = -disc_q * pdf_d1 * (d2 / implied_vol)
    volga = vega * (d1 * d2 / implied_vol)

    return BSMGreeks(
        price=float(price),
        delta=float(delta),
        gamma=float(gamma),
        vega=float(vega),
        vanna=float(vanna),
        volga=float(volga),
        theta=float(theta),
    )


def _validate_leg(leg: PortfolioLeg) -> None:
    lt = leg.leg_type.lower()
    if lt not in ("call", "put", "stock"):
        raise ValueError(f"Unsupported leg_type: {leg.leg_type!r}")
    if not math.isfinite(leg.quantity):
        raise ValueError("leg.quantity must be finite")
    if lt in ("call", "put"):
        if leg.strike is None or not math.isfinite(leg.strike) or leg.strike <= 0.0:
            raise ValueError("Option leg requires positive finite strike")
        if not math.isfinite(leg.expiry_years) or leg.expiry_years < 0.0:
            raise ValueError("Option leg requires expiry_years >= 0")
        if not math.isfinite(leg.implied_vol) or leg.implied_vol <= 0.0:
            raise ValueError("Option leg requires positive finite implied_vol")
        if not math.isfinite(leg.multiplier) or leg.multiplier <= 0.0:
            raise ValueError("Option leg requires positive multiplier")
    if not math.isfinite(leg.bid_ask_half_spread_pct) or leg.bid_ask_half_spread_pct < 0.0:
        raise ValueError("bid_ask_half_spread_pct must be >= 0")
    if not math.isfinite(leg.stock_slippage_bps) or leg.stock_slippage_bps < 0.0:
        raise ValueError("stock_slippage_bps must be >= 0")


def _leg_iv_shock(leg: PortfolioLeg, spot_initial: float, scenario: StressScenario) -> float:
    """计算单腿在 IV 曲面冲击下的实际波动率变化（平行 + OTM Put 偏斜陡峭化 + 短期限放大）。"""
    shift = scenario.iv_parallel_shift
    if leg.leg_type.lower() == "put" and leg.strike is not None and leg.strike < spot_initial:
        otm_pct = (spot_initial - leg.strike) / spot_initial
        shift += scenario.skew_shift_per_10pct_otm * (otm_pct / 0.10)
    if leg.expiry_years < (30.0 / 365.0) and shift > 0.0:
        shift *= scenario.short_term_vol_multiplier
    return float(shift)


def compute_stylized_reg_t_margin(
    legs: Sequence[PortfolioLeg],
    spot: float,
    leg_prices: Sequence[float],
    cash_secured_put_cap: bool = False,
    stock_margin_rate: float = 0.30,
) -> float:
    """计算组合风格化 Reg-T 维持保证金（非精确券商组合保证金，附显式免责声明）。"""
    total_margin = 0.0
    for leg, price in zip(legs, leg_prices):
        lt = leg.leg_type.lower()
        if lt == "stock":
            total_margin += abs(leg.quantity) * spot * stock_margin_rate
            continue
        # 多头期权已全额支付权利金，无额外维持保证金
        if leg.quantity >= 0.0:
            continue
        qty_abs = abs(leg.quantity)
        mult = leg.multiplier
        strike = float(leg.strike)
        if lt == "put":
            otm = max(spot - strike, 0.0)
            per_share = price + max(0.20 * spot - otm, 0.10 * strike)
            if cash_secured_put_cap:
                per_share = min(per_share, strike)
            total_margin += qty_abs * mult * per_share
        else:  # short call
            otm = max(strike - spot, 0.0)
            per_share = price + max(0.20 * spot - otm, 0.10 * spot)
            total_margin += qty_abs * mult * per_share
    return float(total_margin)


# ---------------------------------------------------------------------------
# 二、多腿期权组合压力测试主引擎
# ---------------------------------------------------------------------------
def option_portfolio_stress_test(
    legs: Sequence[PortfolioLeg],
    spot_initial: float,
    scenarios: Sequence[StressScenario],
    initial_equity: float,
    risk_free_rate: float = 0.04,
    dividend_yield: float = 0.0,
    cash_secured_put_cap: bool = False,
    stock_margin_rate: float = 0.30,
) -> OptionPortfolioStressReport:
    """对多腿期权/股票组合执行精确 BSM 重定价、二阶泰勒误差、保证金与流动性压力测试。"""
    if not legs:
        raise ValueError("legs must not be empty")
    if not scenarios:
        raise ValueError("scenarios must not be empty")
    if not math.isfinite(spot_initial) or spot_initial <= 0.0:
        raise ValueError("spot_initial must be positive and finite")
    if not math.isfinite(initial_equity) or initial_equity <= 0.0:
        raise ValueError("initial_equity must be positive and finite")
    if not (math.isfinite(risk_free_rate) and math.isfinite(dividend_yield)):
        raise ValueError("risk_free_rate and dividend_yield must be finite")

    for leg in legs:
        _validate_leg(leg)

    # 1) 初始定价与组合 Greeks
    init_prices: List[float] = []
    init_greeks: List[BSMGreeks] = []
    port_val = 0.0
    port_delta = 0.0
    port_gamma = 0.0
    port_vega = 0.0
    port_vanna = 0.0
    port_theta = 0.0

    for leg in legs:
        lt = leg.leg_type.lower()
        if lt == "stock":
            g = BSMGreeks(
                price=spot_initial, delta=1.0, gamma=0.0, vega=0.0, vanna=0.0, volga=0.0, theta=0.0
            )
            scale = leg.quantity
        else:
            g = bsm_price_and_greeks(
                option_type=lt,
                spot=spot_initial,
                strike=float(leg.strike),
                expiry_years=leg.expiry_years,
                implied_vol=leg.implied_vol,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
            )
            scale = leg.quantity * leg.multiplier
        init_prices.append(g.price)
        init_greeks.append(g)
        port_val += scale * g.price
        port_delta += scale * g.delta
        port_gamma += scale * g.gamma
        port_vega += scale * g.vega
        port_vanna += scale * g.vanna
        port_theta += scale * g.theta

    init_margin = compute_stylized_reg_t_margin(
        legs=legs,
        spot=spot_initial,
        leg_prices=init_prices,
        cash_secured_put_cap=cash_secured_put_cap,
        stock_margin_rate=stock_margin_rate,
    )

    # 2) 逐情景全量重定价 + 泰勒对比 + 保证金 + 流动性滑点
    results: List[OptionStressScenarioResult] = []
    for sc in scenarios:
        if not math.isfinite(sc.spot_shock_pct) or sc.spot_shock_pct <= -1.0:
            raise ValueError(f"spot_shock_pct must be > -1.0 and finite, got {sc.spot_shock_pct}")
        if not math.isfinite(sc.iv_parallel_shift) or not math.isfinite(sc.dt_years) or sc.dt_years < 0.0:
            raise ValueError("Invalid scenario iv_parallel_shift or dt_years")
        if not math.isfinite(sc.spread_widening_multiplier) or sc.spread_widening_multiplier < 0.0:
            raise ValueError("spread_widening_multiplier must be >= 0 and finite")

        spot_stressed = spot_initial * (1.0 + sc.spot_shock_pct)
        ds = spot_stressed - spot_initial

        stressed_prices: List[float] = []
        stressed_val = 0.0
        delta_pnl = 0.0
        taylor_2nd = 0.0
        taylor_volga = 0.0
        liq_cost = 0.0

        for leg, g0 in zip(legs, init_greeks):
            lt = leg.leg_type.lower()
            if lt == "stock":
                p1 = spot_stressed
                scale = leg.quantity
                stressed_prices.append(p1)
                stressed_val += scale * p1
                delta_pnl += scale * ds
                taylor_2nd += scale * ds
                taylor_volga += scale * ds
                liq_cost += (
                    abs(leg.quantity)
                    * p1
                    * (leg.stock_slippage_bps * 1e-4)
                    * sc.spread_widening_multiplier
                )
            else:
                d_iv = _leg_iv_shock(leg, spot_initial, sc)
                vol1 = leg.implied_vol + d_iv
                if vol1 <= 1e-6:
                    raise ValueError(
                        f"Stressed implied_vol <= 0 for leg {leg.label or lt}: {vol1}"
                    )
                t1 = max(leg.expiry_years - sc.dt_years, 0.0)
                dt_eff = leg.expiry_years - t1
                g1 = bsm_price_and_greeks(
                    option_type=lt,
                    spot=spot_stressed,
                    strike=float(leg.strike),
                    expiry_years=t1,
                    implied_vol=vol1,
                    risk_free_rate=risk_free_rate,
                    dividend_yield=dividend_yield,
                )
                scale = leg.quantity * leg.multiplier
                stressed_prices.append(g1.price)
                stressed_val += scale * g1.price
                delta_pnl += scale * (g0.delta * ds)
                t2_leg = scale * (
                    g0.delta * ds
                    + 0.5 * g0.gamma * ds * ds
                    + g0.vega * d_iv
                    + g0.vanna * ds * d_iv
                    + g0.theta * dt_eff
                )
                taylor_2nd += t2_leg
                taylor_volga += t2_leg + scale * (0.5 * g0.volga * d_iv * d_iv)
                # 极端平仓流动性成本：按放大后的半价差比例 * 压力下期权价值（设置最小每份 $0.01 保护）
                eff_half_spread = min(0.50, leg.bid_ask_half_spread_pct * sc.spread_widening_multiplier)
                liq_cost += abs(scale) * max(g1.price * eff_half_spread, 0.01)

        exact_pnl = stressed_val - port_val
        net_pnl_liq = exact_pnl - liq_cost
        taylor_err = taylor_2nd - exact_pnl
        rel_taylor_err = abs(taylor_err) / max(abs(exact_pnl), 1e-12)
        delta_err = delta_pnl - exact_pnl

        stressed_margin = compute_stylized_reg_t_margin(
            legs=legs,
            spot=spot_stressed,
            leg_prices=stressed_prices,
            cash_secured_put_cap=cash_secured_put_cap,
            stock_margin_rate=stock_margin_rate,
        )
        eq_after = initial_equity + exact_pnl
        eq_after_liq = initial_equity + net_pnl_liq
        shortfall = max(0.0, stressed_margin - eq_after)
        shortfall_liq = max(0.0, stressed_margin - eq_after_liq)
        breach = (eq_after < stressed_margin) or (eq_after <= 0.0)
        breach_liq = (eq_after_liq < stressed_margin) or (eq_after_liq <= 0.0)

        results.append(
            OptionStressScenarioResult(
                scenario_name=sc.name,
                spot_initial=spot_initial,
                spot_stressed=spot_stressed,
                spot_shock_pct=sc.spot_shock_pct,
                iv_parallel_shift=sc.iv_parallel_shift,
                dt_years=sc.dt_years,
                initial_portfolio_value=float(port_val),
                stressed_portfolio_value=float(stressed_val),
                exact_pnl=float(exact_pnl),
                delta_only_pnl=float(delta_pnl),
                taylor_2nd_order_pnl=float(taylor_2nd),
                taylor_with_volga_pnl=float(taylor_volga),
                taylor_vs_exact_error=float(taylor_err),
                relative_taylor_error=float(rel_taylor_err),
                delta_only_vs_exact_error=float(delta_err),
                liquidity_exit_cost=float(liq_cost),
                net_pnl_after_liquidity=float(net_pnl_liq),
                initial_margin=float(init_margin),
                stressed_margin=float(stressed_margin),
                initial_equity=float(initial_equity),
                equity_after_shock=float(eq_after),
                equity_after_shock_and_liquidity=float(eq_after_liq),
                margin_call_shortfall=float(shortfall),
                margin_call_shortfall_after_liquidity=float(shortfall_liq),
                liquidation_breach=bool(breach),
                liquidation_breach_after_liquidity=bool(breach_liq),
            )
        )

    return OptionPortfolioStressReport(
        spot_initial=float(spot_initial),
        risk_free_rate=float(risk_free_rate),
        dividend_yield=float(dividend_yield),
        initial_equity=float(initial_equity),
        cash_secured_put_cap=bool(cash_secured_put_cap),
        portfolio_value=float(port_val),
        portfolio_delta_dollars=float(port_delta * spot_initial),
        portfolio_gamma_dollars=float(port_gamma * spot_initial * spot_initial * 0.01),
        portfolio_vega=float(port_vega),
        portfolio_vanna=float(port_vanna),
        portfolio_theta_daily=float(port_theta / 252.0),
        scenarios=tuple(results),
        worst_exact_pnl=min(r.exact_pnl for r in results),
        worst_net_pnl_after_liquidity=min(r.net_pnl_after_liquidity for r in results),
        any_liquidation_breach=any(r.liquidation_breach for r in results),
        any_liquidation_breach_after_liquidity=any(
            r.liquidation_breach_after_liquidity for r in results
        ),
    )


# ---------------------------------------------------------------------------
# 三、EVT / Copula 联动极端压力情景网格构造器
# ---------------------------------------------------------------------------
def build_evt_copula_stress_scenarios(
    historical_losses: Sequence[float],
    alphas: Sequence[float] = (0.95, 0.99, 0.995),
    iv_shifts: Sequence[float] = (0.05, 0.15, 0.30),
    copula_lambda_l: float = 0.0,
    threshold_quantile: float = 0.90,
    skew_shift_per_10pct_otm: float = 0.04,
    spread_widening_multiplier: float = 3.5,
) -> List[StressScenario]:
    """根据标的 EVT-GPD VaR/ES 与跨资产 Copula 左尾相依系数构造联合压力情景网格。

    注：当 EVT 返回 INFINITE_MEAN_TAIL 或拟合无效时，显式回退至经验分位并在 source_note 标注告警。
    """
    if len(alphas) != len(iv_shifts):
        raise ValueError("alphas and iv_shifts must have the same length")
    if not (0.0 <= copula_lambda_l <= 1.0):
        raise ValueError("copula_lambda_l must be in [0, 1]")

    # 跨资产同步崩盘放大系数：当左尾相依 lambda_L > 0 时，模拟同步抛售流动性挤兑冲击
    copula_amp = 1.0 + 0.25 * copula_lambda_l
    scenarios: List[StressScenario] = []

    for alpha, iv_sh in zip(alphas, iv_shifts):
        evt = evt_var_es(historical_losses, alpha=float(alpha), threshold_quantile=threshold_quantile)
        if evt.fit_valid and evt.var is not None and math.isfinite(evt.var):
            var_shock = -min(0.90, max(0.01, evt.var * copula_amp))
            scenarios.append(
                StressScenario(
                    name=f"EVT_VaR_{alpha:.3f}_IV+{int(round(iv_sh * 100))}v",
                    spot_shock_pct=var_shock,
                    iv_parallel_shift=float(iv_sh),
                    dt_years=1.0 / 252.0,
                    skew_shift_per_10pct_otm=skew_shift_per_10pct_otm,
                    spread_widening_multiplier=spread_widening_multiplier,
                    source_note=f"GPD_VAR(xi={evt.xi:.3f},copula_lambda_l={copula_lambda_l:.2f})",
                )
            )
            if evt.es_finite and evt.es is not None and math.isfinite(evt.es):
                es_shock = -min(0.95, max(0.01, evt.es * copula_amp))
                scenarios.append(
                    StressScenario(
                        name=f"EVT_ES_{alpha:.3f}_IV+{int(round(iv_sh * 100))}v",
                        spot_shock_pct=es_shock,
                        iv_parallel_shift=float(iv_sh * 1.25),
                        dt_years=1.0 / 252.0,
                        skew_shift_per_10pct_otm=skew_shift_per_10pct_otm * 1.5,
                        spread_widening_multiplier=spread_widening_multiplier * 1.3,
                        source_note=f"GPD_ES(xi={evt.xi:.3f},copula_lambda_l={copula_lambda_l:.2f})",
                    )
                )
        else:
            emp_q = float(np.quantile(np.asarray(historical_losses, dtype=np.float64), alpha))
            shock = -min(0.90, max(0.01, emp_q * copula_amp))
            scenarios.append(
                StressScenario(
                    name=f"EMP_Fallback_{alpha:.3f}_IV+{int(round(iv_sh * 100))}v",
                    spot_shock_pct=shock,
                    iv_parallel_shift=float(iv_sh),
                    dt_years=1.0 / 252.0,
                    skew_shift_per_10pct_otm=skew_shift_per_10pct_otm,
                    spread_widening_multiplier=spread_widening_multiplier,
                    source_note=f"EMPIRICAL_FALLBACK(evt_status={evt.status})",
                )
            )

    return scenarios
