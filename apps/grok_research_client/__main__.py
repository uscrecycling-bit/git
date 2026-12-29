"""Offline entry point. Defaults to a disconnected read-only report."""

from __future__ import annotations

import sys

from .orchestrator import ResearchCommander
from .session import ResearchSession


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    text = " ".join(args).strip() or "状态"
    result = ResearchCommander().handle(text, ResearchSession(session_id="local"))
    print(result.reply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
