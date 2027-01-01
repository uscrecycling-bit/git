"""Alpaca implementation of the SQRC看盘 market-data adapter.

Wraps the existing REST helpers. Websocket streaming stays on the current
OPRA / SIP paths; this adapter is the historical and future plug-in seam.
Observation only. PRODUCTION_WEIGHT stays 0.0. Keys come from the environment.
"""
from __future__ import annotations

from typing import Any, Iterable

import pandas as pd

from quant_lab.alpaca_rate_budget import KIND_RECONCILE, acquire
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

OPTION_TRADES = "https://data.alpaca.markets/v1beta1/options/trades"
OPTION_QUOTES = "https://data.alpaca.markets/v1beta1/options/quotes"
STOCK_TRADES = "https://data.alpaca.markets/v2/stocks/trades"
STOCK_QUOTES = "https://data.alpaca.markets/v2/stocks/quotes"


class _NullStream:
    def stop(self) -> None:
        return None


class AlpacaMarketDataAdapter:
    name = "alpaca"

    def stream_trades(self, symbols: Iterable[str], on_trade) -> Any:
        # Live OPRA/SIP streaming remains on LiveQuoteEngine / Tape loops.
        return _NullStream()

    def stream_quotes(self, symbols: Iterable[str], on_quote) -> Any:
        return _NullStream()

    def historical_trades(self, symbols: Iterable[str], start, end, *, kind: str = "option") -> list[dict]:
        names = [str(s).strip() for s in symbols if str(s).strip()]
        if not names:
            return []
        from quant_lab import alpaca_data as ad
        from quant_lab import live_monitor as lm

        acquire(KIND_RECONCILE)
        session = lm.session()
        out: list[dict] = []
        if kind == "stock":
            for i in range(0, len(names), 100):
                params = {
                    "symbols": ",".join(names[i:i + 100]),
                    "start": ad._iso(start),
                    "end": ad._iso(end),
                    "limit": 10000,
                    "feed": "sip",
                }
                for page in ad._paged(STOCK_TRADES, params, "trades", session):
                    for symbol, rows in (page or {}).items():
                        for row in rows or []:
                            item = dict(row)
                            item["symbol"] = symbol
                            item["kind"] = "stock"
                            out.append(item)
            return out
        for i in range(0, len(names), 100):
            params = {
                "symbols": ",".join(names[i:i + 100]),
                "start": ad._iso(start),
                "end": ad._iso(end),
                "limit": 10000,
            }
            for page in ad._paged(OPTION_TRADES, params, "trades", session):
                for symbol, rows in (page or {}).items():
                    for row in rows or []:
                        item = dict(row)
                        item["symbol"] = symbol
                        item["kind"] = "option"
                        out.append(item)
        return out

    def historical_quotes(self, symbols: Iterable[str], start, end, *, kind: str = "option") -> list[dict]:
        names = [str(s).strip() for s in symbols if str(s).strip()]
        if not names:
            return []
        from quant_lab import alpaca_data as ad
        from quant_lab import live_monitor as lm

        acquire(KIND_RECONCILE)
        session = lm.session()
        out: list[dict] = []
        url = STOCK_QUOTES if kind == "stock" else OPTION_QUOTES
        extra = {"feed": "sip"} if kind == "stock" else {}
        try:
            for i in range(0, len(names), 100):
                params = {
                    "symbols": ",".join(names[i:i + 100]),
                    "start": ad._iso(start),
                    "end": ad._iso(end),
                    "limit": 10000,
                    **extra,
                }
                for page in ad._paged(url, params, "quotes", session):
                    for symbol, rows in (page or {}).items():
                        for row in rows or []:
                            item = dict(row)
                            item["symbol"] = symbol
                            item["kind"] = kind
                            out.append(item)
        except Exception:
            # Free-tier OPRA history may be unavailable. Callers must treat
            # missing quotes as direction '?' and never invent a side.
            return out
        return out

    def option_contracts_for_underlyings(self, underlyings: Iterable[str], day: str) -> list[str]:
        """Best-effort contract list from the day's snapshots. Empty on failure."""
        from quant_lab import alpaca_data as ad
        from quant_lab import live_monitor as lm
        from quant_lab import option_flow as of

        acquire(KIND_RECONCILE)
        session = lm.session()
        found: list[str] = []
        start = pd.Timestamp(f"{day} 09:30", tz=ad.NY)
        end = pd.Timestamp(f"{day} 16:15", tz=ad.NY)
        for root in underlyings:
            ticker = str(root).strip().upper()
            if not ticker:
                continue
            try:
                chain = of.chain(ticker, day, session, feed="opra")
            except Exception:
                chain = {}
            if chain:
                found.extend(chain)
                continue
            try:
                params = {"feed": "opra", "limit": 1000}
                page = ad._get(f"{of.BASE}/snapshots/{ticker}", params, session)
                snaps = (page or {}).get("snapshots") or {}
                found.extend(str(sym) for sym in snaps)
            except Exception:
                continue
        return list(dict.fromkeys(found))
