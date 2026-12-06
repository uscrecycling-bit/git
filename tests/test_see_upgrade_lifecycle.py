import copy

import pytest

from simons_evolution.upgrade_lifecycle import (advance, apply_promotion, apply_rollback, initial_state, load_month_result)

POLICY = {"enabled": True, "试用转正需要月数": 3, "回滚触发连续差月数": 2}
REPORT = {"eligible": True, "status": "eligible_for_trial_pr", "candidate_id": "cand-1",
          "proposed_weights": {"价值因子": 0.7, "质量因子": 0.3}, "report_date": "2026-12-05"}
HASH = "a" * 64


def month(n, result="pass", candidate_id="cand-1"):
    return {"candidate_id": candidate_id, "month": f"2026-{n:02d}", "result": result,
            "evidence_sha256": HASH}


def test_eligible_report_starts_trial_without_applying_weights():
    state, action = advance(initial_state(), POLICY, report=REPORT)
    assert action == "trial_started"
    assert state["phase"] == "trial"
    assert state["champion"]["weights"] == {"价值因子": 1.0}
    assert state["trial"]["candidate_id"] == "cand-1"


def test_three_consecutive_good_months_create_promotion_ready_then_apply():
    state, _ = advance(initial_state(), POLICY, report=REPORT)
    for n in (1, 2, 3):
        state, action = advance(state, POLICY, month_result=month(n))
    assert action == "promotion_ready"
    assert state["phase"] == "promotion_ready"
    promoted = apply_promotion(state, version="weights-v2")
    assert promoted["phase"] == "promoted"
    assert promoted["champion"]["candidate_id"] == "cand-1"
    assert promoted["champion"]["version"] == "weights-v2"


def test_two_consecutive_bad_months_prepare_rollback_to_champion():
    state, _ = advance(initial_state(), POLICY, report=REPORT)
    state, _ = advance(state, POLICY, month_result=month(1, "bad"))
    state, action = advance(state, POLICY, month_result=month(2, "bad"))
    assert action == "rollback_ready"
    assert state["phase"] == "rollback_ready"
    assert state["rollback_weights"] == {"价值因子": 1.0}
    restored = apply_rollback(state, version="weights-v1")
    assert restored["phase"] == "champion"
    assert restored["last_action"] == "rolled_back"


def test_disabled_switch_is_noop_and_bad_evidence_or_replay_is_rejected():
    state, _ = advance(initial_state(), POLICY, report=REPORT)
    unchanged = copy.deepcopy(state)
    result, action = advance(state, {"enabled": False}, month_result=month(1))
    assert action == "disabled"
    assert result == unchanged
    with pytest.raises(ValueError):
        advance(state, POLICY, month_result=month(1, candidate_id="other"))
    bad_hash = {**month(1), "evidence_sha256": "not-a-hash"}
    with pytest.raises(ValueError):
        advance(state, POLICY, month_result=bad_hash)
    state, _ = advance(state, POLICY, month_result=month(1))
    with pytest.raises(ValueError):
        advance(state, POLICY, month_result=month(1))


def test_noneligible_report_never_starts_trial():
    state, action = advance(initial_state(), POLICY, report={"status": "not_eligible", "eligible": False})
    assert action == "no_transition"
    assert state["phase"] == "champion"

def test_month_result_requires_real_in_repo_evidence_hash(tmp_path):
    import hashlib
    import json

    evidence = tmp_path / "reports" / "trial.json"
    evidence.parent.mkdir()
    evidence.write_text('{"metric": 1}', encoding="utf-8")
    digest = hashlib.sha256(evidence.read_bytes()).hexdigest()
    result_path = tmp_path / "data" / "trial.json"
    result_path.parent.mkdir()
    result_path.write_text(json.dumps({"evidence_path": "reports/trial.json", "evidence_sha256": digest}),
                           encoding="utf-8")
    assert load_month_result(result_path, repository_root=tmp_path)["evidence_sha256"] == digest
    result_path.write_text(json.dumps({"evidence_path": "../outside.json", "evidence_sha256": digest}),
                           encoding="utf-8")
    with pytest.raises(ValueError):
        load_month_result(result_path, repository_root=tmp_path)

def test_identical_candidate_weights_do_not_start_a_useless_trial():
    report = {**REPORT, "proposed_weights": {"价值因子": 1.0}}
    state, action = advance(initial_state(), POLICY, report=report)
    assert action == "blocked_identical_candidate"
    assert state["phase"] == "champion"
