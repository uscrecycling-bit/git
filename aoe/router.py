"""Capability-based routing to a repository queue; never calls an AI directly."""
from __future__ import annotations


def route_task(task: dict, registry: dict, capability_map: dict) -> list[str]:
    required = set(task.get("required_capabilities", []))
    if not required:
        raise ValueError("task must declare required_capabilities")
    excluded = set(task.get("exclude_agents", []))
    eligible = []
    for agent in registry["agents"]:
        aid = agent["agent_id"]
        caps = set(capability_map["agents"][aid]["capabilities"])
        if agent.get("enabled") is True and agent.get("adapter") == "repository_pr" and required <= caps and aid not in excluded:
            eligible.append((aid, agent.get("role", "")))
    eligible.sort(key=lambda item: (item[1] == "maintainer_reviewer", item[0]))
    count = 2 if task.get("independent_review_required") is True else 1
    if len(eligible) < count:
        raise ValueError(f"no eligible Agent set for capabilities {sorted(required)}; need {count}, found {len(eligible)}")
    return [aid for aid, _ in eligible[:count]]

