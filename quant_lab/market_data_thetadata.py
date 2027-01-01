"""ThetaData (Theta Terminal) adapter stub.

This module does not call Theta Terminal or any paid endpoint. Select it with
SQRC_MARKET_DATA=thetadata only after a real adapter is implemented.
See quant_lab/market_data_README.md.
Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

from typing import Any, Iterable

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

_HELP = (
    "ThetaData adapter is a stub. Start Theta Terminal locally and implement "
    "quant_lab.market_data_thetadata using the notes in quant_lab/market_data_README.md. "
    "No paid-vendor calls are made from this stub."
)


class ThetaDataMarketDataAdapter:
    name = "thetadata"

    def stream_trades(self, symbols: Iterable[str], on_trade) -> Any:
        raise NotImplementedError(_HELP)

    def stream_quotes(self, symbols: Iterable[str], on_quote) -> Any:
        raise NotImplementedError(_HELP)

    def historical_trades(self, symbols: Iterable[str], start, end, *, kind: str = "option") -> list[dict]:
        raise NotImplementedError(_HELP)

    def historical_quotes(self, symbols: Iterable[str], start, end, *, kind: str = "option") -> list[dict]:
        raise NotImplementedError(_HELP)
