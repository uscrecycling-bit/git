"""Durable GitHub Issues queue with deduplication, request budgets and retry."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from .budget import BudgetManager
from .router import route_task
from .task_schema import from_see_issue, validate_task
from .results import has_passing_independent_review, validate_result


class GitHubIssues:
    def __init__(self, repository: str | None = None, token: str | None = None,
                 budget: BudgetManager | None = None, opener=None, sleep=time.sleep):
        self.repository = repository or os.getenv("GITHUB_REPOSITORY", "")
        self.token = token or os.getenv("GITHUB_TOKEN", "")
        if not self.repository or "/" not in self.repository or not self.token:
            raise ValueError("GITHUB_REPOSITORY and GITHUB_TOKEN are required")
        self.base = f"https://api.github.com/repos/{self.repository}"
        self.budget = budget or BudgetManager()
        self.opener = opener or urllib.request.urlopen
        self.sleep = sleep

    def _request(self, method: str, endpoint: str, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.base + endpoint, data=data, method=method,
                                     headers={"Authorization": f"Bearer {self.token}",
                                              "Accept": "application/vnd.github+json",
                                              "X-GitHub-Api-Version": "2022-11-28",
                                              "Content-Type": "application/json"})
        last_error = None
        for attempt in range(3):
            self.budget.consume_github_request()
            try:
                with self.opener(req, timeout=20) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                if exc.code not in {429, 500, 502, 503, 504}:
                    raise RuntimeError(f"GitHub API {method} {endpoint} failed ({exc.code}): {detail}") from exc
                last_error = exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
            if attempt < 2:
                self.sleep(min(2 ** attempt, 4))
        raise RuntimeError(f"GitHub API request exhausted retries: {method} {endpoint}") from last_error

    def _find_task(self, task_id: str) -> dict | None:
        marker = f"<!-- aoe-task-id:{task_id} -->"
        for issue in self._list_issues():
            if "pull_request" not in issue and marker in (issue.get("body") or ""):
                return issue
        return None

    def _list_issues(self) -> list[dict]:
        all_issues = []
        for page in range(1, 6):
            issues = self._request("GET", f"/issues?state=all&labels=enhancement&per_page=100&page={page}")
            all_issues.extend(issues)
            if len(issues) < 100:
                return all_issues
        raise RuntimeError("AOE queue scan reached 500 issues; refusing to create a possibly duplicate task")

    @staticmethod
    def _is_complete(issue: dict | None) -> bool:
        return bool(issue and issue.get("state") == "closed" and "<!-- aoe-status:complete -->" in (issue.get("body") or ""))

    def _update_issue(self, issue: dict, payload: dict) -> dict:
        return self._request("PATCH", f"/issues/{issue['number']}", payload)

    def enqueue(self, task: dict, registry: dict, capability_map: dict) -> dict:
        validate_task(task)
        targets = route_task(task, registry, capability_map)
        issues = self._list_issues()
        marker = f"<!-- aoe-task-id:{task['task_id']} -->"
        existing = next((i for i in issues if "pull_request" not in i and marker in (i.get("body") or "")), None)
        dependencies = []
        for dependency_id in task["depends_on"]:
            dep_marker = f"<!-- aoe-task-id:{dependency_id} -->"
            dependency = next((i for i in issues if "pull_request" not in i and dep_marker in (i.get("body") or "")), None)
            if not self._is_complete(dependency):
                dependencies.append(dependency_id)
        if existing:
            if existing.get("state") == "open" and not dependencies and "[AOE][BLOCKED]" in existing.get("title", ""):
                body = (existing.get("body") or "").replace("- **Execution state:** blocked on dependencies", "- **Execution state:** awaiting Agent claim")
                existing = self._update_issue(existing, {"title": existing["title"].replace("[BLOCKED]", "").replace("  ", " "),
                                                         "body": body, "labels": ["enhancement"]})
                return {"status": "dependencies_satisfied_waiting_for_agent", "issue_number": existing["number"],
                        "url": existing.get("html_url"), "target_agents": targets, "api_budget": self.budget.snapshot()}
            if existing.get("state") == "open" and dependencies:
                return {"status": "blocked_on_dependencies", "issue_number": existing["number"],
                        "url": existing.get("html_url"), "waiting_for": dependencies,
                        "target_agents": targets, "api_budget": self.budget.snapshot()}
            return {"status": "already_queued" if existing.get("state") == "open" else "closed",
                    "issue_number": existing["number"], "url": existing.get("html_url"),
                    "target_agents": targets, "api_budget": self.budget.snapshot()}
        prereg = task["preregistration_ref"]
        execution_state = "blocked on dependencies" if dependencies else "awaiting Agent claim"
        body = "\n".join([
            marker, "## AOE research task", "",
            f"- **Task ID:** `{task['task_id']}`", f"- **Created by:** {task['created_by']}",
            f"- **Priority:** {task['priority']} (1 is highest)", f"- **Kind:** {task['kind']}",
            f"- **Routed research targets:** {', '.join(targets)}", f"- **Execution state:** {execution_state}",
            f"- **Preregistration:** `{prereg}`", f"- **Dependencies:** {', '.join(task['depends_on']) or 'none'}",
            f"- **Expected artifacts:** {', '.join(task['expected_artifacts'])}",
            f"- **Capability requirements:** {', '.join(task['required_capabilities'])}",
            "- **External AI/API budget:** $0; no provider call is configured.", "",
            "### Task", "", task["title"], "",
            *( ["### Trigger details", "", json.dumps(task["description"], ensure_ascii=False, indent=2), ""] if task.get("description") else [] ),
            "### Completion rule", "",
            "The target Agent must post a reproducible report/PR. AOE does not mark work complete from assignment alone. "
            "Independent review and the unified training scheme are required before any model change.",
        ])
        prefix = "[AOE][BLOCKED]" if dependencies else "[AOE]"
        title = f"{prefix}[P{task['priority']}][{','.join(targets)}] {task['title']}"
        created = self._request("POST", "/issues", {"title": title, "body": body, "labels": ["enhancement"]})
        return {"status": "blocked_on_dependencies" if dependencies else "queued_waiting_for_agent", "issue_number": created["number"],
                "url": created.get("html_url"), "target_agents": targets,
                "waiting_for": dependencies,
                "api_budget": self.budget.snapshot()}

    def complete(self, task_id: str, record: dict, *, root=".") -> dict:
        """Close a queue item only after a complete, independently reviewed record validates."""
        validate_result(record, root=root)
        if record.get("task_id") != task_id or record.get("status") != "complete" or record.get("independent_review") != "passed":
            raise ValueError("task completion requires a matching complete experiment and passed independent review")
        if not has_passing_independent_review(record, root=root):
            raise ValueError("task completion requires a matching persisted independent review record")
        issue = self._find_task(task_id)
        if issue is None:
            raise KeyError(task_id)
        if issue.get("state") == "closed" and self._is_complete(issue):
            return {"status": "already_complete", "issue_number": issue["number"]}
        body = issue.get("body") or ""
        if "<!-- aoe-status:complete -->" not in body:
            body += "\n\n<!-- aoe-status:complete -->\nCompleted with independently reviewed experiment `" + record["experiment_id"] + "`.\n"
        closed = self._update_issue(issue, {"state": "closed", "body": body})
        return {"status": "completed_with_review", "issue_number": closed["number"], "url": closed.get("html_url")}

    def route_see_issue(self, issue: dict, registry: dict, capability_map: dict) -> dict:
        """Annotate a SEE diagnostic issue with a claim-ready Agent route, not a fake execution."""
        task = from_see_issue(issue)
        if task is None:
            return {"status": "not_eligible"}
        targets = route_task(task, registry, capability_map)
        marker = f"<!-- aoe-route-issue:{issue['number']} -->"
        for page in range(1, 6):
            comments = self._request("GET", f"/issues/{issue['number']}/comments?per_page=100&page={page}")
            for comment in comments:
                if marker in (comment.get("body") or ""):
                    return {"status": "already_routed", "issue_number": issue["number"],
                            "target_agents": targets}
            if len(comments) < 100:
                break
        message = (f"{marker}\nAOE 已将此复查任务路由给具备能力的 Agent：**{', '.join(targets)}**。"
                   " 当前连接方式是 GitHub 等待领取；这不表示 Agent 已运行。请领取后提交复现报告，保留独立审查及统一训练规程。")
        comment = self._request("POST", f"/issues/{issue['number']}/comments", {"body": message})
        return {"status": "routed_waiting_for_claim", "issue_number": issue["number"],
                "target_agents": targets, "comment_url": comment.get("html_url")}

