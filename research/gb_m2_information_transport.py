"""GB05：条件互信息给出非线性增量，最优传输只在 G-MATH05 已合并时计算。

推导：
  候选因子 X 对标签 Y、在已有因子 Z 条件下的增量信息是 I(X; Y | Z)，用已合并的 KSG 估计。
  基准是不控制 Z 的 I(X; Y)。控制之后明显变小，视为被 Z 冗余掉。
  去冗余还要看 X 与 Y 的分布差。1D Wasserstein 已在未合并的 G-MATH05 里实现。
  本模块不重写 Sinkhorn，也不复制那份代码。导入失败时距离留空，状态是 not_merged。

适用范围：调用方给出的等长数值样本。不是收益，不是交易信号。
失效：样本不够、常数序列、非有限数、时点晚于允许日期、G-MATH05 不在本分支。
权重 0。不做历史回测。
"""
from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from datetime import date

PRODUCTION_WEIGHT = 0.0
CALIBRATION_STATUS = "UNCALIBRATED"
SCOPE = "只比较调用方给出的样本。G-MATH05 未合并时不计算传输距离，也不复制其实现。"


@dataclass(frozen=True)
class InformationTransport:
    status: str
    cmi: float | None
    mutual_information: float | None
    wasserstein_1: float | None
    redundant: bool | None
    production_weight: float
    calibration_status: str
    failure_conditions: tuple[str, ...]
    scope: str
    detail: str


def _result(status, **kwargs) -> InformationTransport:
    base = dict(
        cmi=None, mutual_information=None, wasserstein_1=None, redundant=None,
        failure_conditions=(), detail="",
    )
    base.update(kwargs)
    return InformationTransport(
        status=status, production_weight=PRODUCTION_WEIGHT, calibration_status=CALIBRATION_STATUS,
        scope=SCOPE, **base,
    )


def _distance(x, y):
    try:
        module = importlib.import_module("research.g_math05_optimal_transport")
    except ImportError:
        return None
    return float(module.wasserstein_1d_exact(x, y).w1)


def _finite_rows(rows) -> bool:
    return rows is not None and len(rows) > 0 and all(isinstance(value, (int, float)) and math.isfinite(value) for value in rows)


def evaluate(x, y, z=None, *, as_of: str | None, today: date | None = None):
    if as_of and today is not None and date.fromisoformat(as_of) > today:
        raise ValueError("数据时点晚于允许日期")
    if not _finite_rows(x) or not _finite_rows(y) or (z is not None and not _finite_rows(z)):
        return _result("non_finite" if x is not None else "missing_input", detail="样本缺失或含非有限数")
    from research.g_math04_information_theory import cmi_ksg
    try:
        incremental = cmi_ksg(x, y, z)
        raw = cmi_ksg(x, y)
    except ValueError as exc:
        return _result("failed", detail=str(exc))
    if incremental.status == "INSUFFICIENT_SAMPLES" or raw.status == "INSUFFICIENT_SAMPLES":
        return _result(
            "degenerate", cmi=incremental.cmi, mutual_information=raw.cmi,
            failure_conditions=("insufficient_samples",), detail=incremental.status,
        )
    redundant = bool(z is not None and raw.cmi > 0.05 and incremental.cmi * 5 < raw.cmi)
    distance = _distance(x, y)
    if distance is None:
        return _result(
            "not_merged", cmi=float(incremental.cmi), mutual_information=float(raw.cmi),
            redundant=redundant, failure_conditions=("g_math05_not_merged",),
            detail="G-MATH05 未合并，不计算传输距离，不复制其代码",
        )
    if not math.isfinite(distance):
        return _result("non_finite", cmi=float(incremental.cmi), mutual_information=float(raw.cmi), redundant=redundant)
    return _result(
        "ok", cmi=float(incremental.cmi), mutual_information=float(raw.cmi),
        wasserstein_1=distance, redundant=redundant,
    )
