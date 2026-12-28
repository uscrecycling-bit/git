"""Independent read-only option data quality audit and direction re-evaluation (G01-G05).

Observation and QA tooling only:
- PRODUCTION_WEIGHT = 0.0 (never modifies formal model weights or live trading).
- Reuses quant_lab.ocim_v3 without duplicating formal classification logic.
- Never fabricates missing quotes, Greeks, OI, or native complex IDs.
- Raw trades and trade-by-trade outputs belong strictly in authorized private repos.
"""
from __future__ import annotations

from quant_lab.ocim_v3.constants import CLASSIFIER_VERSION, PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

AUDIT_VERSION = "SQRC-OPT-AUDIT-1.2"

__all__ = [
    "AUDIT_VERSION",
    "CLASSIFIER_VERSION",
    "PRODUCTION_WEIGHT",
]
