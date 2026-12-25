"""GB06：EVT 尾部 + Copula 尾部相依 + 样本内后半段变重。

推导：
  损失越过阈值后用已合并的 POT-GPD，极大似然。概率权矩在同一段 Pareto 样本上会把 xi 估到 1 以下，所以这里不用它。xi>=1 时 ES 不是有限数，留空，并标风险。
  基准是同一段损失的正态分位：均值 + 2.326347874 * 标准差（标准正态 0.99）。它不是尾部模型。
  Copula 部分比较经验上尾相依和 Gaussian copula。Gaussian copula 在相关小于 1 时上尾相依是 0。
  结构变化只比较样本前半段和后半段的均值。站在最后一个点上，不用这段样本之后的价格。
  这不是对未来收益的预测，也不是历史回测。

适用范围：调用方给出的损失，以及可选的一对同期收益。权重 0。
失效：样本太短、非有限数、常数序列、ES 不是有限数、时点晚于允许日期。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np

PRODUCTION_WEIGHT = 0.0
CALIBRATION_STATUS = "UNCALIBRATED"
GAUSSIAN_Z_99 = 2.3263478740408408
SCOPE = "只诊断调用方给出的这段损失。后半段相对前半段，不使用样本之后的价格，不做历史回测。"


@dataclass(frozen=True)
class ExtremeRegime:
    status: str
    early_warning: bool
    evt_var: float | None
    evt_es: float | None
    gaussian_var: float | None
    xi: float | None
    empirical_lambda_u: float | None
    gaussian_lambda_u: float | None
    level_shift: bool
    production_weight: float
    calibration_status: str
    failure_conditions: tuple[str, ...]
    scope: str
    detail: str


def _result(status, **kwargs) -> ExtremeRegime:
    base = dict(
        early_warning=False, evt_var=None, evt_es=None, gaussian_var=None, xi=None,
        empirical_lambda_u=None, gaussian_lambda_u=None, level_shift=False,
        failure_conditions=(), detail="",
    )
    base.update(kwargs)
    return ExtremeRegime(
        status=status, production_weight=PRODUCTION_WEIGHT, calibration_status=CALIBRATION_STATUS,
        scope=SCOPE, **base,
    )


def _finite(values) -> np.ndarray | None:
    if values is None or len(values) == 0:
        return None
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        return None
    return array


def _gaussian_var(losses: np.ndarray) -> float | None:
    if losses.size < 2 or float(losses.std(ddof=1)) == 0.0:
        return None
    return float(losses.mean() + GAUSSIAN_Z_99 * losses.std(ddof=1))


def _level_shift(losses: np.ndarray) -> bool:
    if losses.size < 40:
        return False
    cut = losses.size // 2
    early, late = losses[:cut], losses[cut:]
    scale = float(early.std(ddof=1))
    if scale == 0.0:
        return bool(float(late.mean()) > float(early.mean()))
    return bool(float(late.mean()) > float(early.mean()) + 2.0 * scale)


def evaluate(losses, paired=None, *, as_of: str | None, today: date | None = None, alpha: float = 0.99):
    if as_of and today is not None and date.fromisoformat(as_of) > today:
        raise ValueError("数据时点晚于允许日期")
    if losses is None or len(losses) == 0:
        return _result("missing_input", detail="没有损失样本")
    if _finite(losses) is None:
        return _result("non_finite", detail="损失里有非有限数")
    array = _finite(losses)
    if len(array) < 20:
        return _result("degenerate", failure_conditions=("insufficient_sample",), detail="样本少于 20，不估计尾部")
    from research.g_math03_extreme_risk import compare_copula_tail_dependence, evt_var_es
    try:
        tail = evt_var_es(array, alpha=alpha, method="mle")
    except ValueError as exc:
        return _result("failed", detail=str(exc))
    es = tail.es if tail.es is not None and math.isfinite(tail.es) else None
    warning = tail.tail_flag == "INFINITE_MEAN_TAIL"
    failures = ("xi_ge_1_es_not_finite",) if warning else ()
    empirical = gaussian_tail = None
    if paired is not None:
        left, right = paired
        if _finite(left) is None or _finite(right) is None:
            return _result("non_finite", detail="配对收益里有非有限数")
        try:
            copula = compare_copula_tail_dependence(left, right)
        except ValueError as exc:
            return _result("failed", gaussian_var=_gaussian_var(array), detail=str(exc))
        empirical = copula.empirical_lambda_u
        gaussian_tail = copula.gaussian_lambda_u
        if empirical is not None and gaussian_tail is not None and empirical > gaussian_tail + 0.25:
            warning = True
            failures = failures + ("empirical_tail_exceeds_gaussian_copula",)
    shifted = _level_shift(array)
    if shifted:
        warning = True
        failures = failures + ("second_half_mean_exceeds_first_half",)
    status = "degenerate" if tail.tail_flag in ("UNAVAILABLE", "INFINITE_MEAN_TAIL") else "ok"
    if tail.status not in ("OK",) and tail.tail_flag == "UNAVAILABLE":
        status = "degenerate"
    return _result(
        status, early_warning=warning, evt_var=tail.var, evt_es=es, gaussian_var=_gaussian_var(array),
        xi=tail.xi, empirical_lambda_u=empirical, gaussian_lambda_u=gaussian_tail, level_shift=shifted,
        failure_conditions=failures,
    )
