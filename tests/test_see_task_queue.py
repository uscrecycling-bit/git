from aoe.router import route_task
from simons_evolution.task_queue import queue_alert


REGISTRY = {"agents": [
    {"agent_id": "claude", "enabled": True, "role": "maintainer_reviewer", "adapter": "repository_pr", "external_api_enabled": False},
    {"agent_id": "codex", "enabled": True, "role": "independent_researcher", "adapter": "repository_pr", "external_api_enabled": False},
    {"agent_id": "muse", "enabled": True, "role": "independent_researcher", "adapter": "repository_pr", "external_api_enabled": False},
    {"agent_id": "chatgpt", "enabled": True, "role": "independent_researcher", "adapter": "repository_pr", "external_api_enabled": False},
    {"agent_id": "gemini", "enabled": True, "role": "independent_researcher", "adapter": "repository_pr", "external_api_enabled": False},
]}
CAPABILITIES = {"agents": {
    "claude": {"adapter": "repository_pr", "external_api_enabled": False, "capabilities": ["quant_research", "independent_review", "system_review"]},
    "codex": {"adapter": "repository_pr", "external_api_enabled": False, "capabilities": ["quant_research", "code", "testing"]},
    "muse": {"adapter": "repository_pr", "external_api_enabled": False, "capabilities": ["quant_research", "strategy_research", "independent_review"]},
    "chatgpt": {"adapter": "repository_pr", "external_api_enabled": False, "capabilities": ["quant_research", "architecture", "independent_review"]},
    "gemini": {"adapter": "repository_pr", "external_api_enabled": False, "capabilities": ["quant_research", "independent_review"]},
}}
ALERT = {"kind": "forecast_skill_nonpositive", "window_n": 80, "brier_skill": -0.03}


class FakeQueue:
    def __init__(self, response=None):
        self.calls = []
        self.response = response or {"status": "queued_waiting_for_agent", "issue_number": 12}

    def enqueue(self, task, registry, capability_map):
        self.calls.append((task, registry, capability_map))
        return self.response


def test_missing_alert_does_not_read_registry_or_create_queue():
    def fail(_):
        raise AssertionError("no alert must not touch the task system")

    assert queue_alert(None, agent_loader=fail) == {"status": "no_task"}


def test_forecast_alert_becomes_routed_aoe_task_waiting_for_claim():
    fake = FakeQueue()
    loaded = []

    def load(root):
        loaded.append(root)
        return REGISTRY, CAPABILITIES

    result = queue_alert(ALERT, repository="owner/repo", token="token", root="repo-root",
                         issue_queue=fake, agent_loader=load)

    assert result == {"status": "queued_waiting_for_agent", "issue_number": 12}
    assert loaded == ["repo-root"]
    task, registry, capability_map = fake.calls[0]
    assert task["created_by"] == "see"
    assert task["kind"] == "forecast_error_review"
    assert task["budget"]["external_api_usd"] == 0
    assert task["independent_review_required"] is True
    assert registry is REGISTRY
    assert capability_map is CAPABILITIES
    assert len(route_task(task, registry, capability_map)) == 2


def test_invalid_forecast_alert_fails_closed_before_queueing():
    fake = FakeQueue()
    try:
        queue_alert({"kind": "forecast_skill_nonpositive", "window_n": 59, "brier_skill": -0.03},
                    issue_queue=fake, agent_loader=lambda _: (REGISTRY, CAPABILITIES))
    except ValueError as exc:
        assert "trigger" in str(exc)
    else:
        raise AssertionError("below-threshold sample must not be queued")
    assert fake.calls == []
