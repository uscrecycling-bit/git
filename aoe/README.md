# Agent Orchestration Engine (AOE)

AOE extends PR #47's Agent identity registry with capability routing and queues reviewed research tasks as GitHub Issues. The current `repository_pr` adapter is a durable assignment queue, not a direct Claude/Codex/Muse API. AOE reports `queued_waiting_for_agent`; it never reports task completion merely because an issue was created.

## Queue a task

```bash
python scripts/aoe.py route shared/aoe/task.example.json
python scripts/aoe.py queue shared/aoe/task.example.json
```

For durable, reviewed tasks, add JSON files under `shared/aoe/pending_tasks/` and merge their PR. The `aoe_queue.yml` workflow processes tasks in priority order. It uses the repository's existing `enhancement` label; blocked tasks receive an `[AOE][BLOCKED]` title marker. Task IDs in issue bodies prevent duplicates. A dependency is considered complete only after a complete experiment with passed independent review is recorded and AOE closes the parent issue with its completion marker. Rerunning the queue then unblocks dependent tasks.

## Collect and review results

`scripts/aoe.py collect <record.json>` validates an experiment using the #47 experiment contract and writes it once. `scripts/aoe.py review <experiment_id> --reviewer-agent muse --status passed --note "..."` writes a separate review record and advances only the `independent_review` field. `scripts/aoe.py complete <task_id> <record.json>` closes a queued issue only when the experiment matches the task and passes independent review.

## Budgets and access

Each process allows at most 20 GitHub API requests; transient network/429/5xx errors retry up to three times. Provider API budget is hard-coded at $0 until the user explicitly authorizes a provider and limit. No secrets other than GitHub's repository-scoped `GITHUB_TOKEN` are required by the workflow.

