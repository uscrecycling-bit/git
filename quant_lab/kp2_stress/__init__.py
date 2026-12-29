"""KP2: High-throughput synthetic data-stream stress test suite for SQRC new live window.

Governance & scope (Issue #408):
- Module: SQRC-OIE O01
- PRODUCTION_WEIGHT = 0.0 (read-only QA & stress benchmarking; never modifies formal weights)
- Strictly synthetic trades + quotes (5% large / 95% small mix; never touches real recording files)
- Hourly JSONL contract: `<root>/ocim01/<YYYY-MM-DD>/<HH>.jsonl` deduplicated by `event_key`
- Cross-platform (Linux / macOS / Windows) pure Python stdlib; zero new databases or subscriptions.
"""
from __future__ import annotations

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

KP2_VERSION = "SQRC-KP2-1.1"
MODULE_ID = "SQRC-OIE O01"

# Issue #408 official target criteria
SPEC_STEADY_RPS = 1_000
SPEC_STEADY_DURATION_S = 30 * 60  # 30 minutes
SPEC_STEADY_MIN_RATE_RATIO = 0.99  # >= 99% of 1,000/s (tightened per review)
SPEC_STEADY_MAX_LAG_S = 1.0  # fixed constant lag cap, never relaxed with duration

SPEC_PEAK_RPS = 3_000
SPEC_PEAK_DURATION_S = 15 * 60  # 15 minutes
SPEC_PEAK_P99_WRITE_MS = 20.0

SPEC_BURST_RPS = 10_000
SPEC_BURST_DURATION_S = 60  # 60 seconds
SPEC_BURST_CATCHUP_S = 120.0  # 2 minutes

SPEC_FULL_DAY_PRELOAD = 50_000  # 50k existing large orders
SPEC_FULL_DAY_SPEED_RATIO_MAX = 1.50  # latency/throughput stays within 1.5x of fresh open

SPEC_UI_KILL_MIN_SPEED_RATIO = 0.70  # recording rate after UI kill must remain steady

SPEC_RECOVERY_MAX_S = 60.0  # restart recovery <= 60s
SPEC_SOAK_HOURS = 6.5
SPEC_SOAK_DURATION_S = SPEC_SOAK_HOURS * 3600.0

SPEC_DEFAULT_LARGE_ORDER_RATE = 0.05  # ~5% large orders, ~95% small orders

# Memory caps (bytes)
MEM_LIMIT_RECORDER_BYTES = int(0.7 * 1024 * 1024 * 1024)  # 0.7 GB
MEM_LIMIT_UI_BYTES = int(0.8 * 1024 * 1024 * 1024)  # 0.8 GB
MEM_LIMIT_GATEWAY_BYTES = int(0.1 * 1024 * 1024 * 1024)  # 0.1 GB
MEM_MAX_SLOPE_MB_PER_HOUR = 30.0

__all__ = [
    "KP2_VERSION",
    "MODULE_ID",
    "PRODUCTION_WEIGHT",
    "SPEC_STEADY_RPS",
    "SPEC_STEADY_DURATION_S",
    "SPEC_STEADY_MIN_RATE_RATIO",
    "SPEC_STEADY_MAX_LAG_S",
    "SPEC_PEAK_RPS",
    "SPEC_PEAK_DURATION_S",
    "SPEC_PEAK_P99_WRITE_MS",
    "SPEC_BURST_RPS",
    "SPEC_BURST_DURATION_S",
    "SPEC_BURST_CATCHUP_S",
    "SPEC_FULL_DAY_PRELOAD",
    "SPEC_FULL_DAY_SPEED_RATIO_MAX",
    "SPEC_UI_KILL_MIN_SPEED_RATIO",
    "SPEC_RECOVERY_MAX_S",
    "SPEC_SOAK_HOURS",
    "SPEC_SOAK_DURATION_S",
    "SPEC_DEFAULT_LARGE_ORDER_RATE",
    "MEM_LIMIT_RECORDER_BYTES",
    "MEM_LIMIT_UI_BYTES",
    "MEM_LIMIT_GATEWAY_BYTES",
    "MEM_MAX_SLOPE_MB_PER_HOUR",
]
