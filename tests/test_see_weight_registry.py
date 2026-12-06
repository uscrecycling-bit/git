import json

import pytest

import simons_evolution.weight_registry as wr


def setup(tmp_path):
    state = {
        "phase": "promotion_ready", "champion": {"candidate_id": "production", "weights": {"价值因子": 1.0}},
        "trial": {"candidate_id": "candidate-1"}, "promotion": {"candidate_id": "candidate-1", "weights": {"价值因子": 1.0}},
        "history": []
    }
    policy = {"enabled": True, "当前可晋级因子": ["价值因子"], "单次权重最大变化": 0.5}
    registry = {"schema_version": 1, "current_version": "v0001",
                "versions": [{"version": "v0001", "weights": {"价值因子": 1.0}, "action": "baseline"}]}
    state_path, policy_path = tmp_path / "state.json", tmp_path / "policy.json"
    weights_path, registry_path, history_dir = tmp_path / "weights.json", tmp_path / "registry.json", tmp_path / "history"
    for path, data in ((state_path, state), (policy_path, policy), (weights_path, {"价值因子": 1.0}), (registry_path, registry)):
        path.write_text(json.dumps(data), encoding="utf-8")
    return state_path, policy_path, weights_path, registry_path, history_dir


def test_promotion_applies_weights_and_saves_immutable_version(tmp_path, monkeypatch):
    state, policy, weights, registry, history = setup(tmp_path)
    monkeypatch.setattr(wr, "IMPLEMENTED_FACTORS", {"价值因子", "质量因子"})
    p = json.loads(policy.read_text())
    p["当前可晋级因子"] = ["价值因子", "质量因子"]
    policy.write_text(json.dumps(p), encoding="utf-8")
    data = json.loads(state.read_text())
    data["promotion"]["weights"] = {"价值因子": 0.7, "质量因子": 0.3}
    state.write_text(json.dumps(data), encoding="utf-8")
    assert wr.apply_pending_transition(state_path=state, policy_path=policy, weights_path=weights,
                                       registry_path=registry, history_dir=history) == "promoted"
    assert json.loads(weights.read_text()) == {"价值因子": 0.7, "质量因子": 0.3}
    assert json.loads(state.read_text())["phase"] == "promoted"
    assert json.loads(registry.read_text())["current_version"] == "v0002"
    assert (history / "v0002.json").is_file()


def test_rollback_restores_champion_weights(tmp_path, monkeypatch):
    state, policy, weights, registry, history = setup(tmp_path)
    monkeypatch.setattr(wr, "IMPLEMENTED_FACTORS", {"价值因子", "质量因子"})
    p = json.loads(policy.read_text())
    p["当前可晋级因子"] = ["价值因子", "质量因子"]
    policy.write_text(json.dumps(p), encoding="utf-8")
    data = json.loads(state.read_text())
    data["phase"] = "rollback_ready"
    data.pop("promotion")
    data["trial"] = {"candidate_id": "candidate-1"}
    data["rollback_weights"] = {"价值因子": 1.0}
    state.write_text(json.dumps(data), encoding="utf-8")
    weights.write_text(json.dumps({"价值因子": 0.7, "质量因子": 0.3}), encoding="utf-8")
    reg = json.loads(registry.read_text())
    reg["current_version"] = "v0002"
    reg["versions"].append({"version": "v0002", "weights": {"价值因子": 0.7, "质量因子": 0.3}})
    registry.write_text(json.dumps(reg), encoding="utf-8")
    assert wr.apply_pending_transition(state_path=state, policy_path=policy, weights_path=weights,
                                       registry_path=registry, history_dir=history) == "rolled_back"
    assert json.loads(weights.read_text()) == {"价值因子": 1.0}
    assert json.loads(state.read_text())["phase"] == "champion"
    assert json.loads(registry.read_text())["current_version"] == "v0003"


def test_switch_no_state_or_unapproved_weights_fail_closed(tmp_path):
    state, policy, weights, registry, history = setup(tmp_path)
    assert wr.apply_pending_transition(state_path=tmp_path / "missing.json", policy_path=policy, weights_path=weights,
                                       registry_path=registry, history_dir=history) == "no_state"
    p = json.loads(policy.read_text()); p["enabled"] = False
    policy.write_text(json.dumps(p), encoding="utf-8")
    assert wr.apply_pending_transition(state_path=state, policy_path=policy, weights_path=weights,
                                       registry_path=registry, history_dir=history) == "disabled"
    p["enabled"] = True; policy.write_text(json.dumps(p), encoding="utf-8")
    data = json.loads(state.read_text())
    data["promotion"]["weights"] = {"动量": 1.0}
    state.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        wr.apply_pending_transition(state_path=state, policy_path=policy, weights_path=weights,
                                    registry_path=registry, history_dir=history)


def test_promotion_cannot_create_a_noop_version(tmp_path):
    state, policy, weights, registry, history = setup(tmp_path)
    with pytest.raises(ValueError):
        wr.apply_pending_transition(state_path=state, policy_path=policy, weights_path=weights,
                                    registry_path=registry, history_dir=history)
