"""SQRC-OCIM V3.0 independent research classifier (O02/O03/O04).

Observation only. PRODUCTION_WEIGHT stays 0.0. Does not replace frozen
V2.3.1 / O03 / O04 modules and does not change live recording.
"""
from quant_lab.ocim_v3.classifier import classify_print, classify_tape
from quant_lab.ocim_v3.live import apply_classification, classify_rows, fallback_fields, row_to_print
from quant_lab.ocim_v3.constants import (
    CALIBRATION_STATUS,
    CLASSIFIER_VERSION,
    EPSILON,
    PRODUCTION_WEIGHT,
    QUOTE_AGE_MS,
    RESEARCH_MODE,
)
from quant_lab.ocim_v3.greeks import bs_delta, year_fraction_to_settlement
from quant_lab.ocim_v3.net_quote import complex_net_quote, lambda_clue
from quant_lab.ocim_v3.pairing import pair_prints
from quant_lab.ocim_v3.quotes import causal_quote, gate_quote
from quant_lab.ocim_v3.risk import decide_direction, worst_case_envelope
from quant_lab.ocim_v3.sidecar import SIDECAR_FIELDS, write_sidecar
from quant_lab.ocim_v3.templates import match_structure

__all__ = [
    "CALIBRATION_STATUS",
    "CLASSIFIER_VERSION",
    "EPSILON",
    "PRODUCTION_WEIGHT",
    "QUOTE_AGE_MS",
    "RESEARCH_MODE",
    "SIDECAR_FIELDS",
    "apply_classification",
    "bs_delta",
    "causal_quote",
    "classify_print",
    "classify_rows",
    "classify_tape",
    "fallback_fields",
    "row_to_print",
    "complex_net_quote",
    "decide_direction",
    "gate_quote",
    "lambda_clue",
    "match_structure",
    "pair_prints",
    "worst_case_envelope",
    "write_sidecar",
    "year_fraction_to_settlement",
]
