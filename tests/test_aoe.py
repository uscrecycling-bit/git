import json
import sys
import types
import urllib.error

import pytest

from aoe.budget import BudgetManager
from aoe.issue_queue import GitHubIssues
from aoe.router import route_task
from aoe.task_schema import from_forecast_alert, from_see_issue, stable_task_id, validate_task
from aoe.results import has_passing_independent_review, save_review, save_result


REGISTRY = {"agents": [
    {"agent_id": "claude", "enabled": True, "role": "maintainer_reviewer", "adapter": "repository_pr", "external_api_enabled": False},
    {"agent_id": "codex", "enabled": True, "role": "independent_researcher", "adapter": "repository_pr", "external_api_enabled": False},
    {"agent_id": "muse", "enabled": True, "role": "independent_researcher", "adapter": "repository_pr", "external_api_enabled": False},
    {"agent_id": "chatgpt", "enabled": True, "role": "independent_researcher", "adapter": "repository_pr", "external_api_enabled": False},
    {"agent_id": "gemini", "enabled": True, "role": "independent_researcher", "adapter": "repository_pr", "external_api_enabled": False},
]}
CAPS = {"agents": {
    "claude": {"capabilities": ["independent_review", "system_review"], "adapter": "repository_pr", "external_api_enabled": False},
    "codex": {"capabilities": ["quant_research", "code"], "adapter": "repository_pr", "external_api_enabled": False},
    "muse": {"capabilities": ["quant_research", "strategy_research", "independent_review"], "adapter": "repository_pr", "external_api_enabled": False},
    "chatgpt": {"capabilities": ["quant_research", "architecture", "independent_review"], "adapter": "repository_pr", "external_api_enabled": False},
    "gemini": {"capabilities": ["quant_research", "independent_review"], "adapter": "repository_pr", "external_api_enabled": False},
}}
TASK = {"schema_version": "1.0", "task_id": "0123456789abcdef", "title": "Review OOS calibration",
        "kind": "research", "priority": 2, "required_capabilities": ["quant_research", "independent_review"],
        "created_by": "see", "exclude_agents": ["codex"], "independent_review_required": True,
        "depends_on": [], "preregistration_ref": "shared/待检验.md#test", "expected_artifacts": ["report"],
        "budget": {"external_api_usd": 0, "max_attempts": 3}}


def test_router_selects_two_capable_distinct_agents_and_excludes_owner():
    routed = route_task(TASK, REGISTRY, CAPS)
    assert len(routed) == 2
    assert "codex" not in routed
    assert len(set(routed)) == 2


def test_router_fails_closed_when_capability_or_reviewer_missing():
    task = {**TASK, "required_capabilities": ["nonexistent"]}
    with pytest.raises(ValueError):
        route_task(task, REGISTRY, CAPS)


def test_budget_zeroes_external_ai_and_limits_github_requests():
    budget = BudgetManager(max_github_requests=1)
    budget.consume_github_request()
    with pytest.raises(RuntimeError):
        budget.consume_github_request()
    with pytest.raises(PermissionError):
        budget.authorize_external_call(0.01)
    assert budget.snapshot()["external_calls_enabled"] is False


def test_task_schema_and_stable_id():
    assert validate_task(TASK) is TASK
    assert stable_task_id({"title": "x"}) == stable_task_id({"title": "x"})
    with pytest.raises(ValueError):
        validate_task({**TASK, "budget": {"external_api_usd": 1, "max_attempts": 3}})
    with pytest.raises(ValueError):
        validate_task({**TASK, "budget": {"external_api_usd": 0, "max_attempts": True}})


def test_see_alert_becomes_diagnostic_task_with_zero_provider_budget():
    task = from_forecast_alert({"kind": "forecast_skill_nonpositive", "window_n": 80, "brier_skill": -0.01})
    assert task["created_by"] == "see"
    assert task["preregistration_ref"] == "not_required"
    assert task["budget"]["external_api_usd"] == 0
    with pytest.raises(ValueError):
        from_forecast_alert({"kind": "forecast_skill_nonpositive", "window_n": 59, "brier_skill": -0.1})


def test_aoe_converts_only_structured_see_alerts():
    issue = {"number": 10, "title": "[SEE] review SPY 20-session forecast skill",
             "body": "- 样本数：90\n- 技能分：-0.02", "html_url": "url"}
    task = from_see_issue(issue)
    assert task["issue_source"]["issue_number"] == 10
    assert task["exclude_agents"] == ["codex"]
    assert from_see_issue({"title": "unrelated"}) is None
    with pytest.raises(ValueError):
        from_see_issue({"title": issue["title"], "body": "no metrics"})


def test_see_issue_route_posts_idempotent_claim_notice_without_execution():
    queue = GitHubIssues("owner/repo", "token")
    calls = []
    issue = {"number": 10, "title": "[SEE] review SPY 20-session forecast skill",
             "body": "- 样本数：90\n- 技能分：-0.02"}
    comments = []

    def request(method, endpoint, payload=None):
        calls.append((method, endpoint, payload))
        if method == "GET":
            return comments
        comment = {"html_url": "comment-url", "body": payload["body"]}
        comments.append(comment)
        return comment

    queue._request = request
    first = queue.route_see_issue(issue, REGISTRY, CAPS)
    second = queue.route_see_issue(issue, REGISTRY, CAPS)
    assert first["status"] == "routed_waiting_for_claim"
    assert "不表示 Agent 已运行" in comments[0]["body"]
    assert second["status"] == "already_routed"
    assert [x[0] for x in calls] == ["GET", "POST", "GET"]


def test_issue_queue_creates_one_routed_issue_then_dedupes():
    budget = BudgetManager()
    client = GitHubIssues("owner/repo", "token", budget=budget)
    state = {"issues": []}
    calls = []

    def request(method, endpoint, payload=None):
        calls.append(method)
        if method == "GET":
            return state["issues"]
        created = {"number": 4, "html_url": "https://github.com/owner/repo/issues/4", "state": "open", "body": payload["body"]}
        state["issues"].append(created)
        return created

    client._request = request
    first = client.enqueue(TASK, REGISTRY, CAPS)
    second = client.enqueue(TASK, REGISTRY, CAPS)
    assert first["status"] == "queued_waiting_for_agent"
    assert second["status"] == "already_queued"
    assert calls == ["GET", "POST", "GET"]
    assert first["api_budget"]["external_calls_enabled"] is False


def test_dependency_blocks_issue_then_unblocks_after_verified_parent_close():
    queue = GitHubIssues("owner/repo", "token")
    state = {"issues": []}
    calls = []
    task = {**TASK, "task_id": "abcdef0123456789", "depends_on": ["1111111111111111"]}

    def request(method, endpoint, payload=None):
        calls.append((method, endpoint, payload))
        if method == "GET":
            return state["issues"]
        if method == "POST":
            issue = {"number": 9, "html_url": "url", "state": "open", "title": payload["title"],
                     "body": payload["body"], "labels": [{"name": x} for x in payload["labels"]]}
            state["issues"].append(issue)
            return issue
        issue = state["issues"][0]
        issue.update(payload)
        issue["labels"] = [{"name": x} for x in payload["labels"]]
        return issue

    queue._request = request
    first = queue.enqueue(task, REGISTRY, CAPS)
    assert first["status"] == "blocked_on_dependencies"
    assert "[AOE][BLOCKED]" in state["issues"][0]["title"]
    state["issues"].append({"number": 8, "state": "closed", "labels": [{"name": "enhancement"}],
                            "body": "<!-- aoe-task-id:1111111111111111 -->\n<!-- aoe-status:complete -->"})
    second = queue.enqueue(task, REGISTRY, CAPS)
    assert second["status"] == "dependencies_satisfied_waiting_for_agent"
    assert any(c[0] == "PATCH" and c[2]["labels"] == ["enhancement"] for c in calls)


def test_issue_queue_retry_exhaustion_is_explicit():
    responses = {"n": 0}
    def opener(req, timeout):
        responses["n"] += 1
        raise urllib.error.URLError("temporary")
    budget = BudgetManager(max_github_requests=5)
    client = GitHubIssues("owner/repo", "token", budget=budget, opener=opener, sleep=lambda _: None)
    with pytest.raises(RuntimeError, match="exhausted retries"):
        client._request("GET", "/issues")
    assert responses["n"] == 3
    assert budget.github_requests == 3


def test_result_collection_and_independent_review_are_gated_by_shared_contract(tmp_path, monkeypatch):
    module = types.ModuleType("quant_lab.research_lab")
    def validate(record, benchmark_by_id):
        assert record["benchmark_id"] in benchmark_by_id
        assert record["independent_review"] in {"pending", "passed", "failed"}
    parent = types.ModuleType("quant_lab")
    parent.__path__ = []
    parent.research_lab = module
    monkeypatch.setitem(sys.modules, "quant_lab", parent)
    monkeypatch.setitem(sys.modules, "quant_lab.research_lab", module)
    module.validate_experiment = validate
    base = tmp_path / "shared/research_lab"
    (base / "experiments").mkdir(parents=True)
    (base / "agents.json").write_text(json.dumps(REGISTRY), encoding="utf-8")
    (base / "benchmarks.json").write_text(json.dumps({"benchmarks": [{"benchmark_id": "b1"}]}), encoding="utf-8")
    record = {"experiment_id": "exp-01", "agent_id": "codex", "benchmark_id": "b1", "status": "complete",
              "independent_review": "pending", "validation": {"value": 0.2}}
    path = save_result(record, root=tmp_path)
    with pytest.raises(ValueError, match="differ"):
        save_review("exp-01", reviewer_agent="codex", status="passed", note="same agent", root=tmp_path)
    updated, review = save_review("exp-01", reviewer_agent="muse", status="passed", note="checked PIT inputs", root=tmp_path)
    assert updated == path
    assert review.is_file()
    assert json.loads(path.read_text(encoding="utf-8"))["independent_review"] == "passed"
    assert has_passing_independent_review(json.loads(path.read_text(encoding="utf-8")), root=tmp_path)
    with pytest.raises(FileExistsError):
        save_result(record, root=tmp_path)



def test_router_splits_executor_and_reviewer_when_no_single_agent_has_all():
    caps = {"agents": {**CAPS["agents"], "codex": {"capabilities": ["quant_research", "data_engineering", "code"],
                                                    "adapter": "repository_pr", "external_api_enabled": False}}}
    task = {**TASK, "required_capabilities": ["data_engineering", "independent_review", "quant_research"],
            "exclude_agents": []}
    routed = route_task(task, REGISTRY, caps)
    assert routed[0] == "codex" and routed[1] != "codex"
    assert "independent_review" in caps["agents"][routed[1]]["capabilities"]
