"""M04 worst-case delta envelope and pre-registered direction rule."""
from __future__ import annotations

from collections.abc import Sequence

from quant_lab.ocim_v3.constants import EPSILON
from quant_lab.ocim_v3.types import Envelope


def worst_case_envelope(
    signed_deltas: Sequence[float | None],
    abs_weights: Sequence[float],
    *,
    unknown_mask: Sequence[bool] | None = None,
    greek_uncertain: bool = False,
    widen: float = 0.0,
) -> Envelope:
    """L = D - U, H = D + U when known sides and deltas are reliable.

    Unknown legs contribute their absolute weight to U. Missing Greeks widen
    the envelope instead of being treated as zero or neutral.
    """
    if len(signed_deltas) != len(abs_weights):
        raise ValueError("delta/weight lengths must match")
    mask = list(unknown_mask) if unknown_mask is not None else [d is None for d in signed_deltas]
    known = 0.0
    unknown = 0.0
    gross = 0.0
    missing = False
    for delta, weight, unk in zip(signed_deltas, abs_weights, mask, strict=True):
        w = abs(float(weight))
        gross += w
        if unk or delta is None:
            unknown += w
            missing = missing or delta is None
        else:
            known += float(delta)
    if greek_uncertain:
        unknown += abs(widen) if widen else 0.25 * gross
    if gross <= 0:
        return Envelope(None, None, None, 0.0, None, "GROSS_ZERO_OR_MISSING")
    lower = known - unknown
    upper = known + unknown
    known_ratio = (gross - unknown) / gross
    reason = "MISSING_DELTA" if missing else "OK"
    return Envelope(known, lower, upper, gross, known_ratio, reason)


def decide_direction(
    lower: float | None,
    upper: float | None,
    gross: float | None,
    *,
    epsilon: float = EPSILON,
) -> str:
    if gross is None or gross == 0 or lower is None or upper is None:
        return "UNKNOWN"
    lo, hi = lower / gross, upper / gross
    if lo > epsilon:
        return "BULL"
    if hi < -epsilon:
        return "BEAR"
    if lo >= -epsilon and hi <= epsilon:
        return "NEUT"
    return "UNKNOWN"


def structure_risk_conflict(structure_bias: str | None, risk_label: str) -> bool:
    if not structure_bias or structure_bias in {"UNKNOWN", "NONE"}:
        return False
    if risk_label == "UNKNOWN":
        return False
    return structure_bias != risk_label


def signed_share_delta(quantity: float, multiplier: float, delta: float) -> float:
    return float(quantity) * float(multiplier) * float(delta)
