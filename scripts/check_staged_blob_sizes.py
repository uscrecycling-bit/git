"""Fail before commit when a staged private archive object is too large."""
from __future__ import annotations

import subprocess
import sys

MAX_STAGED_BLOB_BYTES = 50 * 1024 * 1024


def staged_blob_sizes() -> list[tuple[str, int]]:
    names = subprocess.check_output(["git", "diff", "--cached", "--name-only", "-z"]).decode().split("\0")
    out = []
    for name in filter(None, names):
        size = int(subprocess.check_output(["git", "cat-file", "-s", f":{name}"]).decode().strip())
        out.append((name, size))
    return out


def validate_sizes(items: list[tuple[str, int]], maximum: int = MAX_STAGED_BLOB_BYTES) -> None:
    too_large = [(name, size) for name, size in items if size > maximum]
    if too_large:
        raise ValueError(f"{len(too_large)} staged object(s) exceed {maximum} bytes")


if __name__ == "__main__":
    try:
        validate_sizes(staged_blob_sizes())
    except Exception as exc:
        print(f"::error::{exc}", file=sys.stderr)
        raise SystemExit(1)
    print("staged object size guard passed")
