"""Inspect the shared SSD catalog and run a read-only integrity audit."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# A script run by path normally puts ``scripts/`` rather than the repository
# root on sys.path. Keep the CLI usable without requiring package installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ssd.data_access import catalog_dict
from ssd.quality import audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("catalog", "audit"))
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", help="Write report JSON to a path under data/ or to stdout when omitted")
    parser.add_argument("--max-files", type=int, help="Limit local OHLCV files for smoke checks")
    args = parser.parse_args()
    root = Path(args.root)
    result = catalog_dict(root) if args.command == "catalog" else audit(root, max_files=args.max_files)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        target = (root / args.output).resolve()
        try:
            target.relative_to((root / "data").resolve())
        except ValueError:
            parser.error("output path must remain under the canonical data/ directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    if args.command == "audit" and result["status"] != "ok":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

