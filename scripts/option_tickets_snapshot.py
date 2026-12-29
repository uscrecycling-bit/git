"""Validate and record the raw snapshot consumed by option tickets."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab.ocim_v3.ticket_snapshot import option_tickets_input_snapshot

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--day", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--raw-archive-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = option_tickets_input_snapshot(args.folder, args.day, args.manifest_sha256, args.raw_archive_commit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"ticket input pinned: day={args.day} raw_manifest={args.manifest_sha256} input_snapshot={result['input_snapshot_sha256']}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
