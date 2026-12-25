"""GB04：Hawkes 平稳性 + 贝叶斯机构后验 + 调用方给出的期权不平衡。

推导（观察用，系数没有拟合）：
  设 I 为买入累积、卖出派发、对冲三个状态，p_I 是 G-MATH01 最后一步后验质量。
  基准概率就是 p_I，不看期权。
  期权不平衡 q 由调用方传入，范围 [-1, 1]。本模块不计算 BSM、Heston 或希腊值。
  G-MATH02 未合并，这里不复制它的代码。
  未校准组合：pi = sigmoid(logit(p_I) + artanh(q_clip))。
  q=0 时 pi 退回 p_I。
  若 Hawkes 谱半径 >= 1，上游强度不是平稳的，pi 作废。
  若 q 与逐笔净方向反号，且两边都离开 0，pi 作废，只保留基准。这是反例，不是交易信号。

适用范围：调用方已经准备好的逐笔和一条期权不平衡。不能据此确认对手身份。
失效：时间倒流、谱半径 >= 1、期权与逐笔方向冲突、q 缺失、时点晚于允许日期。
权重 0。不做历史回测。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

PRODUCTION_WEIGHT = 0.0
CALIBRATION_STATUS = "UNCALIBRATED"
NEUTRAL = 0.05
SCOPE = "只读调用方给出的逐笔和一条期权不平衡。不确认对手身份，不计算期权价格，不做历史回测。"


@dataclass(frozen=True)
class InstitutionalProbability:
    status: str
    baseline: float | None
    probability: float | None
    spectral_radius: float | None
    option_imbalance: float | None
    net_side: int | None
    production_weight: float
    calibration_status: str
    failure_conditions: tuple[str, ...]
    scope: str
    detail: str


def _logit(probability: float) -> float:
    p = min(max(probability, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _result(status, **kwargs) -> InstitutionalProbability:
    base = dict(
        baseline=None, probability=None, spectral_radius=None, option_imbalance=None, net_side=None,
        failure_conditions=(), detail="",
    )
    base.update(kwargs)
    return InstitutionalProbability(
        status=status, production_weight=PRODUCTION_WEIGHT, calibration_status=CALIBRATION_STATUS,
        scope=SCOPE, **base,
    )


def _default_params():
    from research.g_math01_institutional_flow import BivariateHawkesParams
    return BivariateHawkesParams(
        mu=(0.2, 0.2),
        alpha=((0.05, 0.01), (0.01, 0.05)),
        beta=((1.0, 1.0), (1.0, 1.0)),
    )


def evaluate(events, *, option_imbalance, as_of: str | None, today: date | None = None, hawkes_params=None):
    if as_of and today is not None and date.fromisoformat(as_of) > today:
        raise ValueError("数据时点晚于允许日期")
    if option_imbalance is None:
        return _result("missing_input", detail="没有期权资金流不平衡")
    try:
        imbalance = float(option_imbalance)
    except (TypeError, ValueError):
        return _result("failed", detail="期权不平衡不是数字")
    if not math.isfinite(imbalance) or not -1.0 <= imbalance <= 1.0:
        return _result("non_finite", option_imbalance=None, detail="期权不平衡不是 [-1, 1] 里的有限数")
    if not events:
        return _result("missing_input", option_imbalance=imbalance, detail="没有逐笔")
    from research.g_math01_institutional_flow import (
        InstitutionalState, analyze_institutional_flow,
    )
    params = hawkes_params or _default_params()
    try:
        flow = analyze_institutional_flow(events, params)
    except ValueError as exc:
        return _result("failed", option_imbalance=imbalance, detail=str(exc))
    radius = float(flow.bivariate_hawkes.spectral_radius)
    if not flow.bivariate_hawkes.is_stationary:
        return _result(
            "degenerate", spectral_radius=radius, option_imbalance=imbalance,
            failure_conditions=("supercritical_branching_ratio_ge_1",),
            detail="Hawkes 谱半径不小于 1，概率作废",
        )
    posterior = flow.bayesian_posteriors[-1].posterior
    institutional = (
        posterior[InstitutionalState.ACCUMULATION_BUY]
        + posterior[InstitutionalState.DISTRIBUTION_SELL]
        + posterior[InstitutionalState.HEDGE_OR_SPREAD]
    )
    net_side = int(sum(event.side for event in events))
    conflict = abs(imbalance) > NEUTRAL and net_side != 0 and imbalance * net_side < 0
    if conflict:
        return _result(
            "degenerate", baseline=float(institutional), spectral_radius=radius,
            option_imbalance=imbalance, net_side=net_side,
            failure_conditions=("option_flow_disagrees_with_tape",),
            detail="期权不平衡和逐笔净方向相反，不合成概率",
        )
    clipped = min(max(imbalance, -0.999), 0.999)
    probability = _sigmoid(_logit(float(institutional)) + math.atanh(clipped))
    return _result(
        "ok", baseline=float(institutional), probability=float(probability),
        spectral_radius=radius, option_imbalance=imbalance, net_side=net_side,
    )
