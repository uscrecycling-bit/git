"""AOE CLI: route research tasks to the GitHub queue and validate results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aoe.issue_queue import GitHubIssues  # noqa: E402
from aoe.registry import load_agents  # noqa: E402
from aoe.results import save_result, save_review  # noqa: E402
from aoe.router import route_task  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    route = sub.add_parser("route")
    route.add_argument("task", type=Path)
    queue = sub.add_parser("queue")
    queue.add_argument("task", type=Path)
    queue_dir = sub.add_parser("queue-dir")
    queue_dir.add_argument("tasks", type=Path, nargs="?", default=ROOT / "shared/aoe/pending_tasks")
    complete = sub.add_parser("complete")
    complete.add_argument("task_id")
    complete.add_argument("record", type=Path)
    route_issue = sub.add_parser("route-issue")
    route_issue.add_argument("event", type=Path)
    result = sub.add_parser("collect")
    result.add_argument("record", type=Path)
    review = sub.add_parser("review")
    review.add_argument("experiment_id")
    review.add_argument("--reviewer-agent", required=True)
    review.add_argument("--status", choices=["passed", "failed"], required=True)
    review.add_argument("--note", required=True)
    args = parser.parse_args()
    if args.command in {"route", "queue"}:
        task = json.loads(args.task.read_text(encoding="utf-8"))
        registry, caps = load_agents(ROOT)
        if args.command == "route":
            print(json.dumps({"task_id": task.get("task_id"), "routed_agents": route_task(task, registry, caps),
                              "execution": "manual_repository_claim_required"}, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(GitHubIssues().enqueue(task, registry, caps), ensure_ascii=False, indent=2))
    elif args.command == "queue-dir":
        registry, caps = load_agents(ROOT)
        tasks = [(json.loads(path.read_text(encoding="utf-8")), path) for path in sorted(args.tasks.glob("*.json"))]
        tasks.sort(key=lambda item: (item[0].get("priority", 5), item[0].get("task_id", "")))
        queue_client = GitHubIssues()
        for task, path in tasks:
            result = queue_client.enqueue(task, registry, caps)
            print(json.dumps({"file": str(path), **result}, ensure_ascii=False))
    elif args.command == "complete":
        record = json.loads(args.record.read_text(encoding="utf-8"))
        print(json.dumps(GitHubIssues().complete(args.task_id, record, root=ROOT), ensure_ascii=False))
    elif args.command == "route-issue":
        event = json.loads(args.event.read_text(encoding="utf-8"))
        registry, caps = load_agents(ROOT)
        result = GitHubIssues().route_see_issue(event.get("issue", {}), registry, caps)
        print(json.dumps(result, ensure_ascii=False))
    elif args.command == "collect":
        record = json.loads(args.record.read_text(encoding="utf-8"))
        print(save_result(record, root=ROOT))
    else:
        print(json.dumps([str(p) for p in save_review(args.experiment_id, reviewer_agent=args.reviewer_agent,
                                                       status=args.status, note=args.note, root=ROOT)], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

