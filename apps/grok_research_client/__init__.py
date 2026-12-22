"""Grok research client for SQRC. Read-only orchestration only.

This package does not compute indicators, probabilities, or orders.
Live MCP stays unavailable until issues #145 and #152 are accepted
and a person authorizes an endpoint.
"""

from .feedback import FeedbackLedger
from .orchestrator import ResearchCommander, TurnResult
from .session import ResearchSession
from .transport import ReadOnlyMcpClient

__all__ = [
    "FeedbackLedger",
    "ReadOnlyMcpClient",
    "ResearchCommander",
    "ResearchSession",
    "TurnResult",
]

__version__ = "0.1.0"
