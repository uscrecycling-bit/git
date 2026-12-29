"""Create a private provenance record for the OI input snapshot."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab.ocim_v3.oi_snapshot import option_oi_input_snapshot


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--day", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-archive-commit", default="")
    args = parser.parse_args()
    out = option_oi_input_snapshot(args.folder, args.day, args.manifest_sha256, raw_archive_commit=args.raw_archive_commit or None)
    out["private_input_commit"] = subprocess.check_output(["git", "-C", str(args.folder), "rev-parse", "HEAD"], text=True).strip()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"OI input validated: archive day={args.day}, coverage dates={len(out['coverage_dates'])}, snapshot={out['input_snapshot_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
