"""GB07：候选登记、合成样本自检、质量检查、空白前瞻成绩单。

只把假设放进待检验队列。成绩单的前瞻成绩一律留空。调用回测会拒绝。
不改正式权重，不读行情，不做历史回测。
"""
from __future__ import annotations

import csv
import math
from datetime import date
from pathlib import Path

from quant_lab import research_protocol as rp

PRODUCTION_WEIGHT = 0.0
STATUSES = ("ok", "missing_input", "non_finite", "degenerate", "not_merged", "failed")
SCORE_FIELDS = ["日期", "候选", "状态", "质量", "前瞻成绩", "说明"]


def _floats(value):
    if isinstance(value, float):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _floats(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _floats(item)


def quality(result) -> dict:
    problems = []
    if getattr(result, "production_weight", None) != 0.0:
        problems.append("权重不是 0")
    if getattr(result, "status", None) not in STATUSES:
        problems.append("状态非法")
    payload = getattr(result, "payload", None)
    if payload is not None and any(not math.isfinite(item) for item in _floats(payload)):
        problems.append("结果里还有非有限数")
    return {"通过": not problems, "问题": problems}


def register(family: str, claim: str, root: Path, result, *, as_of: str) -> dict:
    if "收益" in claim:
        raise ValueError("登记文字不能写收益")
    report = quality(result)
    queued = False
    if report["通过"]:
        queued = rp.propose_hypothesis(
            source="G-MATH", family=family, claim=claim, budget=1, detail="观察，未做历史回测",
            path=root / "hypotheses.csv", budgets=root / "budgets.csv",
        )
    _append(root, as_of, family, result.status, "通过" if report["通过"] else "不通过")
    return {"登记": queued, "质量": report}


def _append(root: Path, as_of: str, family: str, status: str, grade: str) -> None:
    path = root / "scorecard.csv"
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORE_FIELDS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow({
            "日期": as_of, "候选": family, "状态": status, "质量": grade, "前瞻成绩": "",
            "说明": "前瞻未开始，未做历史回测",
        })


def scorecard(root: Path) -> list[dict]:
    path = root / "scorecard.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def run_backtest(*_args, **_kwargs):
    raise PermissionError("未经批准，不做历史回测")


def auto_test(*, as_of: str, today: date) -> dict:
    """用合成样本调用已合并的三个数学模块。不读行情。"""
    if date.fromisoformat(as_of) > today:
        raise ValueError("数据时点晚于允许日期")
    from research.g_math01_institutional_flow import UnivariateHawkesParams, evaluate_univariate_hawkes
    from research.g_math03_extreme_risk import evt_var_es
    from research.g_math04_information_theory import cmi_ksg
    checks = []
    hawkes = evaluate_univariate_hawkes([0, 1, 2, 3, 4], [100, 100, 100, 100, 100], UnivariateHawkesParams(0.5, 0.2, 1.0))
    checks.append(hawkes.production_weight == 0.0 and hawkes.is_stationary)
    tail = evt_var_es([0.01, 0.02, 0.01, 0.03], alpha=0.99, method="pwm")
    checks.append(tail.production_weight == 0.0 and tail.var is None)
    info = cmi_ksg([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    checks.append(info.cmi >= 0.0)
    return {"通过": sum(checks), "检查": len(checks), "历史回测": False, "production_weight": PRODUCTION_WEIGHT}
