"""Bridge SEE diagnostics into the shared AOE research queue."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from aoe.issue_queue import GitHubIssues
from aoe.registry import load_agents
from aoe.task_schema import from_forecast_alert


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def queue_alert(
    alert: dict | None,
    *,
    repository: str | None = None,
    token: str | None = None,
    root: str | Path = PROJECT_ROOT,
    issue_queue=None,
    agent_loader: Callable | None = None,
) -> dict:
    """Route a validated forecast-drift alert through AOE; never invoke an Agent.

    No alert is a no-op. A qualifying alert becomes an idempotent AOE task using
    the shared registry and capability map. The returned status describes queue
    publication only; actual work must be claimed and completed by an Agent.
    """
    if not alert:
        return {"status": "no_task"}
    task = from_forecast_alert(alert)
    loader = agent_loader or load_agents
    registry, capabilities = loader(root)
    client = issue_queue or GitHubIssues(
        repository or os.getenv("GITHUB_REPOSITORY", ""),
        token or os.getenv("GITHUB_TOKEN", ""),
    )
    return client.enqueue(task, registry, capabilities)


def queue_error_tasks(
    analysis: dict,
    *,
    repository: str | None = None,
    token: str | None = None,
    root: str | Path = PROJECT_ROOT,
    issue_queue=None,
    agent_loader: Callable | None = None,
) -> list[dict]:
    """Publish stable SEE error hypotheses/data gaps through AOE; never call an Agent."""
    from .error_learning import build_error_tasks

    tasks = build_error_tasks(analysis)
    if not tasks:
        return []
    loader = agent_loader or load_agents
    registry, capabilities = loader(root)
    client = issue_queue or GitHubIssues(
        repository or os.getenv("GITHUB_REPOSITORY", ""),
        token or os.getenv("GITHUB_TOKEN", ""),
    )
    return [client.enqueue(task, registry, capabilities) for task in tasks]
