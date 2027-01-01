"""Keep Alpaca tier detection from leaking between tests."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _reset_alpaca_tier():
    from quant_lab.alpaca_tier import reset_for_tests

    reset_for_tests()
    yield
    reset_for_tests()
