"""Pluggable market-data adapter selection. ThetaData remains a stub."""
from __future__ import annotations

import pytest

from quant_lab.market_data import get_adapter, selected_source
from quant_lab.market_data_alpaca import AlpacaMarketDataAdapter
from quant_lab.market_data_thetadata import ThetaDataMarketDataAdapter
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT


def test_default_adapter_is_alpaca(monkeypatch):
    monkeypatch.delenv("SQRC_MARKET_DATA", raising=False)
    assert selected_source() == "alpaca"
    adapter = get_adapter()
    assert isinstance(adapter, AlpacaMarketDataAdapter)
    assert adapter.name == "alpaca"
    assert PRODUCTION_WEIGHT == 0.0
    handle = adapter.stream_trades(["SPY"], lambda row: None)
    handle.stop()


def test_thetadata_stub_does_not_call_vendor(monkeypatch):
    monkeypatch.setenv("SQRC_MARKET_DATA", "thetadata")
    adapter = get_adapter()
    assert isinstance(adapter, ThetaDataMarketDataAdapter)
    with pytest.raises(NotImplementedError, match="stub"):
        adapter.historical_trades(["SPY"], None, None)
    readme = (__import__("pathlib").Path(__file__).resolve().parents[1] / "quant_lab" / "market_data_README.md").read_text()
    assert "Theta Terminal" in readme
    assert "SQRC_MARKET_DATA" in readme
