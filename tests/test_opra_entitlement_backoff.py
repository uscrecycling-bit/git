"""OPRA 409 insufficient subscription must back off instead of hot-looping."""
from __future__ import annotations

from quant_lab.opra_live_stream import is_entitlement_error
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT


def test_entitlement_error_detects_409_and_subscription_text():
    assert is_entitlement_error("opra_error_409 insufficient subscription")
    assert is_entitlement_error("HTTP 409")
    assert not is_entitlement_error("opra_error_406")
    assert PRODUCTION_WEIGHT == 0.0
