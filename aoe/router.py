"""Capability-based routing to a repository queue; never calls an AI directly."""
from __future__ import annotations


REVIEW = "independent_review"
WORK_ONLY = {"data_engineering", "code", "testing"}   # 执行者需要、复核者不需要的能力


def route_task(task: dict, registry: dict, capability_map: dict) -> list[str]:
    """返回 [执行者] 或 [执行者, 复核者]（两人不同）。

    需要独立复核时（2026-12-07 修正）：执行者要有除 independent_review 以外的全部能力；复核者是另一个
    Agent，要有 independent_review 以及除纯执行能力（data_engineering / code / testing）以外的能力。
    以前要求两人都具备全部能力，像“数据工程 + 独立复核”这种任务没有任何人能接，SEE 每日任务因此失败。"""
    required = set(task.get("required_capabilities", []))
    if not required:
        raise ValueError("task must declare required_capabilities")
    excluded = set(task.get("exclude_agents", []))
    pool = []
    for agent in registry["agents"]:
        aid = agent["agent_id"]
        if agent.get("enabled") is True and agent.get("adapter") == "repository_pr" and aid not in excluded:
            pool.append((aid, agent.get("role", ""), set(capability_map["agents"][aid]["capabilities"])))
    pool.sort(key=lambda item: (item[1] == "maintainer_reviewer", item[0]))
    review = task.get("independent_review_required") is True
    work = required - {REVIEW} if review else required
    executors = [aid for aid, _, caps in pool if work <= caps]
    if not review:
        if not executors:
            raise ValueError(f"no eligible Agent set for capabilities {sorted(required)}; need 1, found 0")
        return executors[:1]
    need_review = (required - WORK_ONLY) | {REVIEW}
    reviewers = [aid for aid, _, caps in pool if need_review <= caps]
    for ex in executors:
        for rv in reviewers:
            if rv != ex:
                return [ex, rv]
    raise ValueError(f"no eligible Agent set for capabilities {sorted(required)}; need 2 distinct "
                     f"(executor {len(executors)}, reviewer {len(reviewers)})")
