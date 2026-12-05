"""Command line for authorized local knowledge ingestion and research task generation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from knowledge_learning.engine import DEFAULT_LIBRARY, DEFAULT_OUTBOX, DEFAULT_STORE, generate_tasks, learning_report, scan_library, shared_index
from knowledge_learning.store import KnowledgeStore


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("scan", help="scan new PDF/EPUB/TXT files with rights sidecars")
    scan.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    scan.add_argument("--store", type=Path, default=DEFAULT_STORE)
    report = sub.add_parser("report", help="write a source-safe progress report")
    report.add_argument("--store", type=Path, default=DEFAULT_STORE)
    report.add_argument("--output", type=Path)
    search = sub.add_parser("search", help="search the private local index; prints citation locations only")
    search.add_argument("query")
    search.add_argument("--store", type=Path, default=DEFAULT_STORE)
    tasks = sub.add_parser("tasks", help="generate SEE task proposals from approved complete hypotheses")
    tasks.add_argument("--store", type=Path, default=DEFAULT_STORE)
    tasks.add_argument("--outbox", type=Path, default=DEFAULT_OUTBOX)
    export = sub.add_parser("export-index", help="write a source-safe citation and experiment index for human review")
    export.add_argument("--store", type=Path, default=DEFAULT_STORE)
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "scan":
        print(json.dumps(scan_library(args.library, args.store), ensure_ascii=False, indent=2))
    elif args.command == "report":
        text = learning_report(args.store)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
    elif args.command == "search":
        with KnowledgeStore(args.store) as store:
            rows = store.search(args.query)
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    elif args.command == "tasks":
        print(json.dumps(generate_tasks(args.store, args.outbox), ensure_ascii=False, indent=2))
    elif args.command == "export-index":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(shared_index(args.store), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote citation-only SKB index for review: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

