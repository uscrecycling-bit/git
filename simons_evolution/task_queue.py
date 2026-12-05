"""GitHub Issues task outbox for SEE; unconfigured agents are never faked as run."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


class GitHubTaskQueue:
    def __init__(self, repository: str, token: str):
        if not repository or "/" not in repository or not token:
            raise ValueError("repository and GitHub token are required")
        self.repository = repository
        self.token = token
        self.api = f"https://api.github.com/repos/{repository}"

    def _request(self, method: str, endpoint: str, payload=None):
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.api + endpoint, data=body, method=method,
                                    headers={"Authorization": f"Bearer {self.token}",
                                             "Accept": "application/vnd.github+json",
                                             "X-GitHub-Api-Version": "2022-11-28",
                                             "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"GitHub API {method} {endpoint} failed ({exc.code}): {detail}") from exc

    def enqueue_once(self, *, title: str, body: str, labels: list[str] | None = None) -> dict:
        """Deduplicate against open research issues with the repository's enhancement label."""
        issues = self._request("GET", "/issues?state=open&labels=enhancement&per_page=100")
        for issue in issues:
            if issue.get("title") == title and "pull_request" not in issue:
                return {"created": False, "number": issue["number"], "html_url": issue.get("html_url")}
        issue = self._request("POST", "/issues", {"title": title, "body": body,
                                                    "labels": sorted(set(["enhancement", *(labels or [])]))})
        return {"created": True, "number": issue["number"], "html_url": issue.get("html_url")}


def queue_alert(alert: dict, *, repository: str | None = None, token: str | None = None) -> dict:
    if not alert:
        return {"status": "no_task"}
    repository = repository or os.getenv("GITHUB_REPOSITORY", "")
    token = token or os.getenv("GITHUB_TOKEN", "")
    queue = GitHubTaskQueue(repository, token)
    title = "[SEE] review SPY 20-session forecast skill"
    body = ("SEE 自动诊断发现近期成熟 OOS 预测的 Brier 技能分未超过仓库保存的基准。\n\n"
            f"- 样本数：{alert['window_n']}\n- 技能分：{alert['brier_skill']:.4f}\n"
            f"- 触发：{alert['kind']}\n\n"
            "请先核对数据时间戳、预测成熟窗口、概率校准和稳定性，再按 `shared/统一训练方案.md` 预注册假设。"
            "此 Issue 仅是研究任务，不代表模型失效、投资信号或自动晋级。")
    return queue.enqueue_once(title=title, body=body)

