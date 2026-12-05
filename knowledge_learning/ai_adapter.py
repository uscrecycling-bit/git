"""Optional, vendor-neutral interface for authorized AI-assisted interpretation.

No provider is configured by default. Agents may read reviewed, non-copyrighted
research records through repository files; no document text is sent to a service.
"""
from __future__ import annotations

from typing import Protocol


class KnowledgeReviewer(Protocol):
    agent_id: str

    def review_candidate(self, candidate: dict, *, max_input_chars: int) -> dict:
        """Return a review proposal with citations; callers must independently validate it."""


def configured_reviewers() -> list[str]:
    """External AI services are deliberately absent until an authorized adapter is installed."""
    return []

