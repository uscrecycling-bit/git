import json

from simons_evolution.task_queue import GitHubTaskQueue


def test_enqueue_once_reuses_existing_issue(monkeypatch):
    queue = GitHubTaskQueue("owner/repo", "token")
    calls = []

    def request(method, endpoint, payload=None):
        calls.append((method, endpoint, payload))
        if method == "GET":
            return [{"number": 13, "title": "[SEE] review SPY 20-session forecast skill", "html_url": "url"}]
        raise AssertionError("should not create a duplicate")

    monkeypatch.setattr(queue, "_request", request)
    result = queue.enqueue_once(title="[SEE] review SPY 20-session forecast skill", body="body")
    assert result == {"created": False, "number": 13, "html_url": "url"}
    assert len(calls) == 1


def test_enqueue_once_posts_new_issue_with_label(monkeypatch):
    queue = GitHubTaskQueue("owner/repo", "token")
    calls = []

    def request(method, endpoint, payload=None):
        calls.append((method, endpoint, payload))
        if method == "GET":
            return []
        return {"number": 14, "html_url": "url"}

    monkeypatch.setattr(queue, "_request", request)
    result = queue.enqueue_once(title="T", body="B", labels=["forecast"])
    assert result["created"] is True
    assert calls[-1][2]["labels"] == ["enhancement", "forecast"]

