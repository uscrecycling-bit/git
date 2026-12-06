import pytest
from datetime import datetime
from zoneinfo import ZoneInfo

from simons_evolution.auto_upgrade import UpgradeEvaluationError, evaluate_competition
from scripts.see_monthly_upgrade import is_first_saturday, load_switch


def research(weights=None):
    return {
        "价格清单": {"source": "alpaca_spliced", "sha256_unzipped": "snapshot-1"},
        "股票池": {"PIT 标普 500": {"最新": {
            "date": "2026-12-04", "scored_weights": weights if weights is not None else {}
        }}},
    }


def metrics(*, rank_ic, excess, t=2.5, dsr=.97, drawdown=-.2, turnover=.5,
            rising=.02, stressed=.01, correction=.01):
    return {
        "observations": 60,
        "rank_ic": rank_ic,
        "excess_return": excess,
        "newey_west_t": t,
        "p_value": .005,
        "deflated_sharpe_probability": dsr,
        "max_drawdown": drawdown,
        "turnover": turnover,
        "regimes": {
            "上升": {"excess_return": rising, "max_drawdown": -.1},
            "承压": {"excess_return": stressed, "max_drawdown": -.1},
            "调整": {"excess_return": correction, "max_drawdown": -.1},
        },
    }


def competition():
    return {
        "candidate_id": "candidate-1",
        "snapshot_sha256": "snapshot-1",
        "validation_start": "2024-01-01",
        "validation_end": "2025-12-31",
        "discovery_start": "2020-01-01",
        "discovery_end": "2023-12-31",
        "signal_timing": "close_t",
        "execution": "next_session_open",
        "overlapping_labels": False,
        "cost_bps_one_way": 10,
        "random_seed": 7,
        "parameters_sha256": "parameters-1",
        "independent_review": True,
        "provenance": {"code_commit": "abc123", "parameters_sha256": "parameters-1", "random_seed": 7},
        "champion": metrics(rank_ic=.01, excess=.02),
        "challenger": metrics(rank_ic=.03, excess=.04),
        "champion_weights": {"价值因子": 1.0},
        "challenger_weights": {"价值因子": 1.0},
    }


def policy(**overrides):
    return {"enabled": True, "单次权重最大变化": .5, "当前可晋级因子": ["价值因子"], **overrides}


def test_missing_trained_candidate_fails_closed():
    result = evaluate_competition(policy(), research(), competition())
    assert result["status"] == "blocked_no_trained_candidate"
    assert result["eligible"] is False


def test_disabled_switch_stops_upgrade():
    result = evaluate_competition(policy(enabled=False), research({"价值因子": 1}), competition())
    assert result["status"] == "disabled"


def test_missing_paired_oos_record_cannot_upgrade():
    result = evaluate_competition(policy(), research({"价值因子": 1}), None)
    assert result["status"] == "blocked_missing_paired_oos"


def test_all_locked_gates_pass_only_to_trial_pr():
    result = evaluate_competition(policy(), research({"价值因子": 1}), competition())
    assert result["status"] == "eligible_for_trial_pr"
    assert result["eligible"] is True
    assert "three consecutive successful months" in result["next_action"]


@pytest.mark.parametrize("mutation, expected", [
    (lambda c: c.update(snapshot_sha256="wrong"), "blocked_snapshot_mismatch"),
    (lambda c: c.update(cost_bps_one_way=5), "blocked_cost_mismatch"),
    (lambda c: c.update(execution="close_t"), "blocked_execution_standard"),
    (lambda c: c.update(independent_review=False), "blocked_independent_review"),
    (lambda c: c["challenger"].update(newey_west_t=1.9), "not_eligible"),
    (lambda c: c["challenger"].update(deflated_sharpe_probability=.94), "not_eligible"),
    (lambda c: c["challenger"].update(p_value=.02), "not_eligible"),
    (lambda c: c["challenger"].update(turnover=.8), "not_eligible"),
    (lambda c: c.update(discovery_start="2005-01-03", discovery_end="2014-12-31", validation_start="2015-01-02"), "blocked_validation_not_alpaca"),
    (lambda c: c["challenger"]["regimes"]["调整"].update(excess_return=-.1), "not_eligible"),
    (lambda c: c.update(challenger_weights={"价值因子": .4, "新因子": .6}), "blocked_unvalidated_factor"),
])
def test_rejects_failed_or_unsafe_upgrade_gates(mutation, expected):
    candidate = competition()
    mutation(candidate)
    result = evaluate_competition(policy(), research({"价值因子": 1}), candidate)
    assert result["status"] == expected
    assert result["eligible"] is False


def test_rejects_weight_change_over_policy_limit():
    candidate = competition()
    candidate["champion_weights"] = {"价值因子": .4, "新因子": .6}
    candidate["challenger_weights"] = {"价值因子": 1.0}
    result = evaluate_competition(policy(**{"当前可晋级因子": ["价值因子", "新因子"]}),
                                  research({"价值因子": 1}), candidate)
    assert result["status"] == "blocked_weight_change_limit"


def test_malformed_weights_rejected():
    candidate = competition()
    candidate["challenger_weights"] = {"价值因子": .8}
    with pytest.raises(UpgradeEvaluationError, match="sum to 1"):
        evaluate_competition(policy(), research({"价值因子": 1}), candidate)


def test_monthly_schedule_is_first_saturday_in_new_york():
    assert is_first_saturday(datetime(2026, 12, 5, 12, tzinfo=ZoneInfo("America/New_York")))
    assert not is_first_saturday(datetime(2026, 12, 12, 12, tzinfo=ZoneInfo("America/New_York")))


def test_global_switch_requires_explicit_boolean_true(tmp_path):
    policy_file = tmp_path / "switch.json"
    policy_file.write_text('{"enabled":true}', encoding="utf-8")
    assert load_switch(policy_file)
    policy_file.write_text('{"enabled":"true"}', encoding="utf-8")
    assert not load_switch(policy_file)


def test_small_turnover_or_regime_slack_does_not_block():
    candidate = competition()
    candidate["challenger"].update(turnover=.6)
    candidate["challenger"]["regimes"]["调整"].update(excess_return=.005)
    result = evaluate_competition(policy(), research({"价值因子": 1.0}), candidate)
    assert result["status"] == "eligible_for_trial_pr", result["reasons"]
