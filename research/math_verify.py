"""数学公式的数值核对，以及前视、缺失、极端值和多重检验记录。

核对的是已合并代码和一条独立写出来的对照式是否一致。
通过这些检查不等于交易有效，正式权重保持 0。不做历史回测。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

PRODUCTION_WEIGHT = 0.0

def _result(name, status, *, detail, failure_reason="", observed=None):
    return {
        "check": name,
        "status": status,
        "detail": detail,
        "failure_reason": failure_reason,
        "observed": observed,
        "production_weight": PRODUCTION_WEIGHT,
        "trading_valid": False,
        "unit_pass_is_trading_validity": False,
    }


def branching_ratio():
    from research.g_math01_institutional_flow import UnivariateHawkesParams

    params = UnivariateHawkesParams(mu=0.2, alpha=0.4, beta=2.0, expected_mark=1.5)
    reference = (0.4 * 1.5) / 2.0
    if abs(params.branching_ratio - reference) > 1e-12 or not params.is_stationary:
        return _result("hawkes-branching-ratio", "failed", detail="分支比和独立算式不一致", failure_reason="rho != alpha * E[g]/beta")
    hot = UnivariateHawkesParams(mu=0.2, alpha=2.0, beta=1.0, expected_mark=1.0)
    if hot.is_stationary or hot.branching_ratio < 1:
        return _result("hawkes-branching-ratio", "failed", detail="rho>=1 仍被当成平稳", failure_reason="supercritical")
    return _result("hawkes-branching-ratio", "ok", detail="rho = alpha * E[g(V)] / beta，rho>=1 时不平稳", observed=params.branching_ratio)


def log_mark():
    from research.g_math01_institutional_flow import MarkSpec

    spec = MarkSpec(mode="log", scale=100.0, kappa=0.5, max_mark=50.0)
    reference = 1.0 + 0.5 * math.log1p(100.0 / 100.0)
    got = spec.evaluate(100.0)
    if abs(got - reference) > 1e-12:
        return _result("hawkes-log-mark", "failed", detail="对数标记和独立算式不一致", failure_reason=f"{got} != {reference}")
    return _result("hawkes-log-mark", "ok", detail="g(v) = 1 + kappa * ln(1 + v/scale)", observed=got)


def _var_es(u, xi, beta, total_n, n_exceedances, alpha):
    ratio = (total_n / n_exceedances) * (1.0 - alpha)
    if abs(xi) < 1e-8:
        var_value = u - beta * math.log(ratio)
    else:
        var_value = u + (beta / xi) * (ratio ** (-xi) - 1.0)
    es_value = None if xi >= 1.0 else (var_value + beta - xi * u) / (1.0 - xi)
    return var_value, es_value


def evt_identities():
    from research.g_math03_extreme_risk import evt_var_es_from_params

    args = dict(u=0.02, xi=0.25, beta=0.01, total_n=1000, n_exceedances=100, alpha=0.99)
    var_ref, es_ref = _var_es(**args)
    got = evt_var_es_from_params(**args)
    if abs(got.var - var_ref) > 1e-12 or abs(got.es - es_ref) > 1e-12 or not got.es_finite:
        return _result("evt-var-es", "failed", detail="VaR 或 ES 和独立算式不一致", failure_reason="closed form")
    below = evt_var_es_from_params(0.02, 0.25, 0.01, 1000, 50, 0.90)
    if not any("below threshold" in item for item in below.warnings):
        return _result("evt-var-es", "failed", detail="(1-alpha) 大于超额比例时没有警告", failure_reason="support")
    return _result(
        "evt-var-es", "ok",
        detail="闭式 VaR/ES 一致。1-alpha 大于 N_u/N 时数值落在阈值下，只作警告，不是深尾 VaR。",
        observed={"var": got.var, "es": got.es},
    )


def infinite_mean_es():
    from research.g_math03_extreme_risk import evt_var_es_from_params

    got = evt_var_es_from_params(0.02, 1.2, 0.01, 1000, 100, 0.99)
    _, es_ref = _var_es(0.02, 1.2, 0.01, 1000, 100, 0.99)
    if es_ref is not None or got.es_finite or not math.isinf(got.es):
        return _result("evt-infinite-es", "failed", detail="xi>=1 时 ES 被写成了有限数", failure_reason="infinite mean")
    return _result("evt-infinite-es", "ok", detail="xi>=1 时 ES 不是有限数，记录里不填数字", observed=None)


def shannon_coin():
    from research.g_math04_information_theory import shannon_entropy_discrete

    got = shannon_entropy_discrete([0, 1] * 40, base="nat", miller_madow=False)
    if abs(got.mle_entropy - math.log(2)) > 1e-12:
        return _result("shannon-fair-coin", "failed", detail="公平硬币熵不是 ln 2", failure_reason=str(got.mle_entropy))
    return _result("shannon-fair-coin", "ok", detail="等概率两点的 MLE 熵是 ln 2。这不是收益预测。", observed=got.mle_entropy)


def lookahead(feature_dates, as_of):
    late = [item for item in feature_dates if item > as_of]
    if late:
        return _result("lookahead", "failed", detail="特征日期晚于允许日期", failure_reason="lookahead", observed=late)
    return _result("lookahead", "ok", detail="没有用到允许日期之后的特征", observed=[])


def missing_or_extreme(values):
    if values is None or len(values) == 0:
        return _result("missing", "missing_input", detail="没有样本", failure_reason="empty")
    if any(not isinstance(item, (int, float)) or not math.isfinite(item) for item in values):
        return _result("missing-or-extreme", "non_finite", detail="缺失或非有限数，不补造", failure_reason="non-finite", observed=None)
    return _result("missing-or-extreme", "ok", detail="样本全是有限数", observed=len(values))


def multiple_tests(p_values, alpha=0.05):
    from research.g_math04_information_theory import benjamini_yekutieli_fdr

    values = [float(item) for item in p_values]
    if any(not math.isfinite(item) or item < 0.0 or item > 1.0 for item in values):
        return _result("multiple-tests", "failed", detail="p 值不在 [0, 1]", failure_reason="bad p")
    count = len(values)
    if count == 0:
        return _result("multiple-tests", "missing_input", detail="没有 p 值", failure_reason="empty")
    threshold = alpha / count
    bonferroni = [item <= threshold for item in values]
    harmonic = sum(1.0 / rank for rank in range(1, count + 1))
    order = sorted(range(count), key=values.__getitem__)
    raw = [0.0] * count
    for rank, index in enumerate(order, start=1):
        raw[index] = values[index] * count * harmonic / rank
    adjusted = [0.0] * count
    running = 1.0
    for index in reversed(order):
        running = min(running, raw[index])
        adjusted[index] = min(1.0, running)
    rejected, library = benjamini_yekutieli_fdr(values, alpha)
    if any(abs(float(library[i]) - adjusted[i]) > 1e-10 for i in range(count)):
        return _result("multiple-tests", "failed", detail="BY 调整和独立算式不一致", failure_reason="fdr")
    return _result(
        "multiple-tests", "ok",
        detail="Bonferroni 与 Benjamini-Yekutieli。显著不等于可以交易。",
        observed={"bonferroni_threshold": threshold, "bonferroni_reject": bonferroni, "by_reject": [bool(item) for item in rejected]},
    )


def run_numeric() -> list[dict]:
    return [branching_ratio(), log_mark(), evt_identities(), infinite_mean_es(), shannon_coin()]


def append_evidence(path: Path, rows: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.add(json.loads(line)["content_hash"])
    inserted = 0
    skipped = 0
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            body = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            digest = hashlib.sha256(body.encode()).hexdigest()
            if digest in seen:
                skipped += 1
                continue
            handle.write(json.dumps({**row, "content_hash": digest}, ensure_ascii=False, sort_keys=True) + "\n")
            seen.add(digest)
            inserted += 1
    return {"inserted": inserted, "skipped": skipped}
