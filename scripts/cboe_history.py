"""Compatibility CLI: Cboe P/C persistence is delegated to options_free (the sole writer)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import options_free  # noqa: E402


def parse_archive(text: str):
    """Keep the historical parser API while using options_free as its implementation."""
    return options_free.parse_pc_archive(text)


def parse_daily(text: str):
    """Keep the daily parser API while using options_free as its implementation."""
    return options_free.parse_pc_day(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2019-10-07")
    parser.add_argument("--end")
    parser.add_argument("--archive", action="store_true", help="补齐 Cboe 官方 2006–2019 存档缺失日期")
    args = parser.parse_args(argv)
    if args.archive:
        options_free.pc_archive()
    options_free.pc_backfill(args.start, args.end)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

