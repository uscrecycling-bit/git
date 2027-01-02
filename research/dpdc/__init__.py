"""DPDC V1.0 — dark-pool trade-direction classification research.

Observation only. PRODUCTION_WEIGHT stays 0.0. Not a live rule and not
investment advice. Reuses DPIM quote matching and condition filters.
"""

PRODUCTION_WEIGHT = 0.0
ALGORITHM_VERSION = "DPDC-V1.0"
OUTPUT_CLASSES = ("BUY", "SELL", "MID", "SPECIAL", "UNKNOWN")
