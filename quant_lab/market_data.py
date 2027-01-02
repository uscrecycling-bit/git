"""Pluggable market-data adapter for SQRC看盘.

The UI and analysis layer talk to this interface. The live implementation is
selected by SQRC_MARKET_DATA (default: alpaca). ThetaData / Schwab / Tradier
adapters can be added later without changing page or scoring code.

Observation only. PRODUCTION_WEIGHT stays 0.0. No paid-vendor calls here.
"""
from __future__ import annotations

import os
from typing import Any, Iterable, Protocol

PRODUCTION_WEIGHT = 0.0
ENV_NAME = "SQRC_MARKET_DATA"
DEFAULT_SOURCE = "alpaca"


class MarketDataAdapter(Protocol):
    """Trades stream, quotes stream, and historical trades/quotes."""

    name: str

    def stream_trades(self, symbols: Iterable[str], on_trade) -> Any:
        """Start a trades stream. Returns a handle with stop()."""

    def stream_quotes(self, symbols: Iterable[str], on_quote) -> Any:
        """Start a quotes stream. Returns a handle with stop()."""

    def historical_trades(self, symbols: Iterable[str], start, end, *, kind: str = "option") -> list[dict]:
        """Historical trades. kind is option or stock."""

    def historical_quotes(self, symbols: Iterable[str], start, end, *, kind: str = "option") -> list[dict]:
        """Historical quotes. Missing vendor history returns an empty list."""


def selected_source() -> str:
    raw = os.environ.get(ENV_NAME, DEFAULT_SOURCE).strip().lower()
    return raw or DEFAULT_SOURCE


def get_adapter(name: str | None = None) -> MarketDataAdapter:
    source = (name or selected_source()).strip().lower()
    if source in {"", "alpaca"}:
        from quant_lab.market_data_alpaca import AlpacaMarketDataAdapter

        return AlpacaMarketDataAdapter()
    if source in {"thetadata", "theta"}:
        from quant_lab.market_data_thetadata import ThetaDataMarketDataAdapter

        return ThetaDataMarketDataAdapter()
    raise ValueError(f"unknown {ENV_NAME}={source!r}; supported: alpaca, thetadata (stub)")
