"""Fail-closed monthly Champion/Challenger gates for SEE.

This module evaluates an explicitly paired, reproducible competition record. It
never trains from a metric summary, edits production weights, or merges a PR.
The monthly IC artifact is a research input only; absent paired OOS outcomes
produce a blocked report instead of an inferred upgrade.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import date
from pathlib import Path
from typing import Any


class UpgradeEvaluationError(ValueError):
    """The competition record is malformed or violates the locked policy."""


def load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise UpgradeEvaluationError(f"Expected a JSON object: {path}")
    return value


def _weights(value: Any, label: str) -> dict[str, float]:
    if not isinstance(value, dict) or not value:
        raise UpgradeEvaluationError(f"{label} weights must be a nonempty object")
    result: dict[str, float] = {}
    for name, weight in value.items():
        if not isinstance(name, str) or not name:
            raise UpgradeEvaluationError(f"{label} has an invalid factor name")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise UpgradeEvaluationError(f"{label} weight for {name} is not numeric")
        if not 0 <= weight <= 1:
            raise UpgradeEvaluationError(f"{label} weight for {name} must be in [0, 1]")
        result[name] = float(weight)
    if abs(sum(result.values()) - 1.0) > 1e-8:
        raise UpgradeEvaluationError(f"{label} weights must sum to 1")
    return result


def _metrics(record: dict[str, Any], label: str) -> dict[str, Any]:
    required = {"observations", "rank_ic", "excess_return", "newey_west_t", "p_value",
                "deflated_sharpe_probability", "max_drawdown", "turnover", "regimes"}
    missing = required - record.keys()
    if missing:
        raise UpgradeEvaluationError(f"{label} metrics missing: {sorted(missing)}")
    if not isinstance(record["observations"], int) or record["observations"] < 0:
        raise UpgradeEvaluationError(f"{label} observations must be a nonnegative integer")
    numeric = required - {"observations", "regimes"}
    for key in numeric:
        value = record[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise UpgradeEvaluationError(f"{label} metric {key} must be numeric")
    if not -1 <= record["max_drawdown"] <= 0:
        raise UpgradeEvaluationError(f"{label} max_drawdown must be in [-1, 0]")
    if not 0 <= record["deflated_sharpe_probability"] <= 1 or not 0 <= record["p_value"] <= 1 or record["turnover"] < 0:
        raise UpgradeEvaluationError(f"{label} has an out-of-range DSR probability or turnover")
    if not isinstance(record["regimes"], dict) or not record["regimes"]:
        raise UpgradeEvaluationError(f"{label} must contain market-regime results")
    for regime, values in record["regimes"].items():
        if not isinstance(values, dict) or not {"excess_return", "max_drawdown"} <= values.keys():
            raise UpgradeEvaluationError(f"{label} regime {regime} is missing required metrics")
        for key in ("excess_return", "max_drawdown"):
            value = values[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise UpgradeEvaluationError(f"{label} regime {regime} {key} must be numeric")
    return record


ALPACA_FIRST_SESSION = "2016-01-04"


def cleared_factors(registry: Path | None = None) -> set[str]:
    """AQMRE 验证线走完的因子名（research_protocol.cleared_for_promotion）。"""
    from quant_lab import research_protocol as rp
    frame = rp.cleared_for_promotion(registry or rp.REGISTRY)
    return set() if frame.empty else set(frame["因子"].astype(str))


def evaluate_competition(
    policy: dict[str, Any], research: dict[str, Any], competition: dict[str, Any] | None,
    *, cleared: set[str] | None = None,
) -> dict[str, Any]:
    """Return a reviewable status; no status here authorizes an automatic merge.

    AQMRE 闸门（2026-12-07）：挑战者里有正权重、又不在“历史已验证因子”里的新因子，必须已经走完
    AQMRE 验证线（测试登记表晋级资格 + 封存段复核），否则 blocked_registry_gate。"""
    if policy.get("enabled") is not True:
        return {"status": "disabled", "eligible": False, "reasons": ["auto_upgrade.json enabled is not true"]}

    roster = research.get("股票池", {})
    pit = roster.get("PIT 标普 500", {}) if isinstance(roster, dict) else {}
    latest = pit.get("最新", {}) if isinstance(pit, dict) else {}
    trained_weights = latest.get("scored_weights", {}) if isinstance(latest, dict) else {}
    if not isinstance(trained_weights, dict) or not trained_weights:
        return {
            "status": "blocked_no_trained_candidate", "eligible": False,
            "reasons": ["Alpaca PIT monthly IC did not produce nonempty scored_weights; no challenger can be compared."],
            "research_date": latest.get("date") if isinstance(latest, dict) else None,
            "snapshot": research.get("价格清单"),
        }

    if not isinstance(competition, dict):
        return {
            "status": "blocked_missing_paired_oos", "eligible": False,
            "reasons": ["Need a paired Champion/Challenger out-of-sample record on the same snapshot, dates, and execution costs."],
            "candidate_weights": trained_weights,
            "snapshot": research.get("价格清单"),
        }
    required = {"candidate_id", "snapshot_sha256", "discovery_start", "discovery_end",
                "validation_start", "validation_end", "signal_timing", "execution",
                "overlapping_labels", "cost_bps_one_way",
                "random_seed", "parameters_sha256", "independent_review",
                "champion", "challenger", "champion_weights", "challenger_weights"}
    missing = required - competition.keys()
    if missing:
        raise UpgradeEvaluationError(f"Competition record missing: {sorted(missing)}")
    provenance = competition.get("provenance", {})
    snapshot = research.get("价格清单", {})
    if not isinstance(snapshot, dict) or not snapshot.get("sha256_unzipped"):
        return {"status": "blocked_missing_snapshot", "eligible": False,
                "reasons": ["Research artifact has no Alpaca data snapshot hash."]}
    if snapshot.get("source") != "alpaca_spliced" or not snapshot.get("sha256_unzipped"):
        return {"status": "blocked_data_source", "eligible": False,
                "reasons": ["Automatic model competitions require the versioned Alpaca SIP data-center snapshot."]}
    if competition["snapshot_sha256"] != snapshot["sha256_unzipped"]:
        return {"status": "blocked_snapshot_mismatch", "eligible": False,
                "reasons": ["Champion/Challenger snapshot does not match the monthly Alpaca research snapshot."]}
    cost_bps = policy.get("验证成本单边基点", 10)
    if competition["cost_bps_one_way"] != cost_bps:
        return {"status": "blocked_cost_mismatch", "eligible": False,
                "reasons": [f"Unified validation requires {cost_bps} bps one-way transaction cost."]}
    if (competition["signal_timing"] != "close_t" or competition["execution"] != "next_session_open"
            or competition["overlapping_labels"] is not False):
        return {"status": "blocked_execution_standard", "eligible": False,
                "reasons": ["Competition must use close-of-day signals, next-session-open execution, and nonoverlapping validation labels."]}
    if competition["independent_review"] is not True:
        return {"status": "blocked_independent_review", "eligible": False,
                "reasons": ["An independent review has not passed."]}
    if not isinstance(provenance, dict) or not all(provenance.get(k) for k in ("code_commit", "parameters_sha256", "random_seed")):
        return {"status": "blocked_incomplete_provenance", "eligible": False,
                "reasons": ["Candidate requires code commit, parameter hash, and random seed."]}
    if provenance["parameters_sha256"] != competition["parameters_sha256"] or provenance["random_seed"] != competition["random_seed"]:
        return {"status": "blocked_provenance_mismatch", "eligible": False,
                "reasons": ["Competition parameters or random seed differ from the research run."]}
    try:
        discovery_start = date.fromisoformat(competition["discovery_start"])
        discovery_end = date.fromisoformat(competition["discovery_end"])
        start = date.fromisoformat(competition["validation_start"])
        end = date.fromisoformat(competition["validation_end"])
    except (TypeError, ValueError) as exc:
        raise UpgradeEvaluationError("validation dates must use YYYY-MM-DD") from exc
    if not discovery_start <= discovery_end < start <= end:
        raise UpgradeEvaluationError("Discovery and validation dates must be ordered and non-overlapping")
    # 数据单源（CLAUDE.md）：2016 前是雅虎衔接，只能用于发现期；决定升级的验证期必须是纯 Alpaca 区间
    alpaca_start = date.fromisoformat(str(policy.get("验证期最早日期", ALPACA_FIRST_SESSION)))
    if start < alpaca_start:
        return {"status": "blocked_validation_not_alpaca", "eligible": False,
                "reasons": [f"Validation must start on or after {alpaca_start} (Alpaca-only data); spliced Yahoo history is discovery-only."]}

    champion = _metrics(competition["champion"], "Champion")
    challenger = _metrics(competition["challenger"], "Challenger")
    champion_weights = _weights(competition["champion_weights"], "Champion")
    challenger_weights = _weights(competition["challenger_weights"], "Challenger")
    approved_factors = policy.get("当前可晋级因子", policy.get("validated_factors", []))
    if not isinstance(approved_factors, list) or any(not isinstance(name, str) for name in approved_factors):
        raise UpgradeEvaluationError("当前可晋级因子 must be a list of factor names")
    if set(challenger_weights) - set(approved_factors):
        return {"status": "blocked_unvalidated_factor", "eligible": False,
                "reasons": ["Challenger uses a factor not listed in the approved validation registry."]}
    grandfathered = set(policy.get("历史已验证因子", ["价值因子"]))
    new_factors = {name for name, w in challenger_weights.items() if w > 0} - grandfathered
    if new_factors:
        passed = cleared_factors() if cleared is None else set(cleared)
        missing = sorted(new_factors - passed)
        if missing:
            return {"status": "blocked_registry_gate", "eligible": False,
                    "reasons": ["New factor(s) have not cleared the AQMRE registry + sealed-segment review: " + ", ".join(missing)]}
    if (set(trained_weights) != set(challenger_weights)
            or any(abs(float(weight) - challenger_weights[name]) > 1e-8
                   for name, weight in trained_weights.items())):
        return {"status": "blocked_candidate_mismatch", "eligible": False,
                "reasons": ["Challenger weights do not match the frozen PIT walk-forward training output."]}
    max_change = float(policy["单次权重最大变化"])
    deltas = {name: challenger_weights.get(name, 0.0) - champion_weights.get(name, 0.0)
              for name in set(challenger_weights) | set(champion_weights)}
    if any(abs(delta) > max_change + 1e-12 for delta in deltas.values()):
        return {"status": "blocked_weight_change_limit", "eligible": False,
                "reasons": [f"A factor weight changes by more than {max_change} in one upgrade."], "weight_deltas": deltas}

    regimes_c, regimes_n = champion["regimes"], challenger["regimes"]
    if set(regimes_c) != set(regimes_n) or not {"上升", "承压", "调整"} <= set(regimes_n):
        return {"status": "blocked_regime_coverage", "eligible": False,
                "reasons": ["Champion and Challenger must report the same rising, stressed, and correction regimes."]}
    reasons = []
    if challenger["observations"] < int(policy.get("最少样本外观测", 30)): reasons.append("Challenger has fewer than the required OOS observations.")
    if challenger["rank_ic"] <= champion["rank_ic"]: reasons.append("OOS Rank IC does not beat Champion.")
    if challenger["excess_return"] <= champion["excess_return"]: reasons.append("OOS excess return does not beat Champion.")
    if challenger["newey_west_t"] < float(policy.get("最少Newey-West t", 2.0)): reasons.append("Newey-West t is below the required threshold.")
    if challenger["p_value"] >= .01: reasons.append("Validation p-value is not below 0.01.")
    if challenger["deflated_sharpe_probability"] < float(policy.get("最少打折夏普概率", .95)): reasons.append("Deflated Sharpe probability is below the required threshold.")
    # 用户 2026-12-05“你安排”：主门槛（跑赢 + DSR + NW t + p<0.01）不放松；回撤 / 换手 / 分行情改为“不明显变差”
    dd_tol = float(policy.get("回撤容忍", 0.02))
    reg_tol = float(policy.get("分行情超额容忍", 0.01))
    to_mult = float(policy.get("换手上限倍数", 1.5))
    if challenger["max_drawdown"] < champion["max_drawdown"] - dd_tol: reasons.append("Maximum drawdown is materially worse than Champion.")
    if challenger["turnover"] > champion["turnover"] * to_mult: reasons.append("Turnover exceeds the allowed multiple of Champion.")
    for regime in regimes_c:
        if regimes_n[regime]["excess_return"] < regimes_c[regime]["excess_return"] - reg_tol:
            reasons.append(f"Challenger is materially worse in the {regime} regime.")
        if regimes_n[regime]["max_drawdown"] < regimes_c[regime]["max_drawdown"] - dd_tol:
            reasons.append(f"Challenger drawdown is materially worse in the {regime} regime.")
    return {
        "status": "eligible_for_trial_pr" if not reasons else "not_eligible",
        "eligible": not reasons,
        "reasons": reasons,
        "candidate_id": competition["candidate_id"],
        "snapshot_sha256": competition["snapshot_sha256"],
        "validation_period": [competition["validation_start"], competition["validation_end"]],
        "weight_deltas": deltas,
        "champion": champion,
        "challenger": challenger,
        "proposed_weights": challenger_weights,
        "next_action": "start the preregistered paper trial; promotion requires three consecutive successful months.",
    }


def build_report(policy_path: Path, research_path: Path, competition_path: Path | None) -> dict[str, Any]:
    policy = load_json(policy_path)
    research = load_json(research_path)
    competition = load_json(competition_path) if competition_path and competition_path.is_file() else None
    result = evaluate_competition(policy, research, competition)
    return {"schema_version": "1.0", "report_date": date.today().isoformat(), **result}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--research", type=Path, required=True)
    parser.add_argument("--competition", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.policy, args.research, args.competition)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "eligible": report["eligible"], "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
