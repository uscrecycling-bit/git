"""五个 G-MATH 模块的统一调用口。

只调用本分支已经有的代码。G-MATH02、G-MATH05 不在 main，这里不复制它们的实现，调用结果是 not_merged。
输入缺失、非有限数、模块抛出的 ValueError，都改写成信封里的状态，不补造数字。
"""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path

from research.math_contract import envelope

ROOT = Path(__file__).resolve().parents[1]
ABSENT = {
    "G-MATH02": ("research/g_math02_options_math.py", "749997e3cf6b210cac44bd55ed70b89dc58c3da2"),
    "G-MATH05": ("research/g_math05_optimal_transport.py", "1d066dca073009f58892890a30778e421c42a3cb"),
}


def _missing(module_id: str, algorithm_id: str, version: str, as_of, detail: str, today):
    return envelope(
        module_id=module_id, algorithm_id=algorithm_id, module_version=version,
        as_of=as_of, status="missing_input", detail=detail, today=today,
    )


def _failed(module_id: str, algorithm_id: str, version: str, as_of, detail: str, today):
    return envelope(
        module_id=module_id, algorithm_id=algorithm_id, module_version=version,
        as_of=as_of, status="failed", detail=detail, today=today,
    )


def call_absent(module_id: str, *, as_of: str | None, today: date | None = None):
    """未合并模块。文件不在本分支就返回 not_merged，不去别的提交里把代码抄过来。"""
    if module_id not in ABSENT:
        raise KeyError(module_id)
    path, commit = ABSENT[module_id]
    if (ROOT / path).is_file():
        raise RuntimeError(f"{module_id} 已在本分支，不应再标未合并")
    return envelope(
        module_id=module_id, algorithm_id=module_id, module_version="absent",
        as_of=as_of, status="not_merged", today=today,
        detail=f"不在 main（观察提交 {commit}）。本分支不复制其代码。",
        failure_conditions=("module_not_on_main",),
    )


def call_univariate_hawkes(timestamps, sizes, mu: float, alpha: float, beta: float, *, as_of: str | None, today: date | None = None):
    from research.g_math01_institutional_flow import (
        MODULE_VERSION, UnivariateHawkesParams, evaluate_univariate_hawkes,
    )
    version = MODULE_VERSION
    if not timestamps or not sizes:
        return _missing("G-MATH01", "univariate_hawkes", version, as_of, "没有逐笔时间或数量", today)
    try:
        report = evaluate_univariate_hawkes(
            list(timestamps), list(sizes), UnivariateHawkesParams(mu=mu, alpha=alpha, beta=beta),
        )
    except ValueError as exc:
        return _failed("G-MATH01", "univariate_hawkes", version, as_of, str(exc), today)
    status = "ok" if report.is_stationary else "degenerate"
    failures = () if report.is_stationary else ("supercritical_branching_ratio_ge_1",)
    return envelope(
        module_id="G-MATH01", algorithm_id="univariate_hawkes", module_version=version,
        as_of=as_of, status=status, today=today, failure_conditions=failures,
        payload={
            "branching_ratio": report.branching_ratio,
            "is_stationary": report.is_stationary,
            "log_likelihood": report.log_likelihood,
            "regime": report.regime.value,
        },
    )


def call_evt(losses, *, as_of: str | None, alpha: float = 0.99, today: date | None = None):
    from research.g_math03_extreme_risk import MODULE_VERSION, evt_var_es
    version = MODULE_VERSION
    if losses is None or len(losses) == 0:
        return _missing("G-MATH03", "evt_var_es", version, as_of, "没有损失样本", today)
    try:
        result = evt_var_es(losses, alpha=alpha, method="pwm")
    except ValueError as exc:
        return _failed("G-MATH03", "evt_var_es", version, as_of, str(exc), today)
    es = result.es
    if es is not None and not math.isfinite(es):
        es = None
    if result.tail_flag == "UNAVAILABLE":
        status, failures = "degenerate", ("insufficient_exceedances",)
    elif result.tail_flag == "INFINITE_MEAN_TAIL":
        status, failures = "degenerate", ("xi_ge_1_es_not_finite",)
    elif result.status != "OK":
        status, failures = "failed", (result.status,)
    else:
        status, failures = "ok", ()
    return envelope(
        module_id="G-MATH03", algorithm_id="evt_var_es", module_version=version,
        as_of=as_of, status=status, today=today, failure_conditions=failures,
        payload={
            "var": result.var, "es": es, "xi": result.xi, "beta": result.beta,
            "tail_flag": result.tail_flag, "es_finite": result.es_finite,
        },
    )


def call_cmi(x, y, z=None, *, as_of: str | None, today: date | None = None):
    from research.g_math04_information_theory import MODULE_VERSION, cmi_ksg
    version = MODULE_VERSION
    if x is None or y is None or len(x) == 0 or len(y) == 0:
        return _missing("G-MATH04", "cmi_ksg", version, as_of, "没有成对样本", today)
    try:
        result = cmi_ksg(x, y, z)
    except ValueError as exc:
        return _failed("G-MATH04", "cmi_ksg", version, as_of, str(exc), today)
    status = "degenerate" if result.status == "INSUFFICIENT_SAMPLES" else "ok"
    failures = (result.status,) if status != "ok" else ()
    return envelope(
        module_id="G-MATH04", algorithm_id="cmi_ksg", module_version=version,
        as_of=as_of, status=status, today=today, failure_conditions=failures,
        payload={
            "cmi": result.cmi, "cmi_raw": result.cmi_raw, "n_samples": result.n_samples,
            "estimator": result.estimator, "module_status": result.status,
        },
    )
