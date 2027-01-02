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

    def iter_historical_trades(self, symbols: Iterable[str], start, end, *, kind: str = "option"):
        """Yield trades without holding the full day in memory."""
        names = [str(s).strip() for s in symbols if str(s).strip()]
        if not names:
            return
        from quant_lab import alpaca_data as ad
        from quant_lab import live_monitor as lm

        session = lm.session()
        if kind == "stock":
            for name in names:
                params = {
                    "symbols": name,
                    "start": ad._iso(start),
                    "end": ad._iso(end),
                    "limit": 10000,
                    "feed": "sip",
                }
                acquire(KIND_RECONCILE)
                for page in ad._paged(STOCK_TRADES, params, "trades", session):
                    for symbol, rows in (page or {}).items():
                        for row in rows or []:
                            item = dict(row)
                            item["symbol"] = symbol
                            item["kind"] = "stock"
                            yield item
            return
        for i in range(0, len(names), 20):
            params = {
                "symbols": ",".join(names[i:i + 20]),
                "start": ad._iso(start),
                "end": ad._iso(end),
                "limit": 10000,
            }
            acquire(KIND_RECONCILE)
            for page in ad._paged(OPTION_TRADES, params, "trades", session):
                for symbol, rows in (page or {}).items():
                    for row in rows or []:
                        item = dict(row)
                        item["symbol"] = symbol
                        item["kind"] = "option"
                        yield item

    def historical_trades(self, symbols: Iterable[str], start, end, *, kind: str = "option") -> list[dict]:
        return list(self.iter_historical_trades(symbols, start, end, kind=kind))

    def historical_quotes(self, symbols: Iterable[str], start, end, *, kind: str = "option") -> list[dict]:
        names = [str(s).strip() for s in symbols if str(s).strip()]
        if not names:
            return []
        from quant_lab import alpaca_data as ad
        from quant_lab import live_monitor as lm

        if kind != "stock":
            try:
                from quant_lab.alpaca_tier import is_free
                if is_free():
                    return []
            except Exception:
                pass
        acquire(KIND_RECONCILE)
        session = lm.session()
        out: list[dict] = []
        url = STOCK_QUOTES if kind == "stock" else OPTION_QUOTES
        extra = {"feed": "sip"} if kind == "stock" else {}
        try:
            for i in range(0, len(names), 100):
                params = {
                    "symbols": ",".join(names[i:i + 100]),
                    "start": ad._iso(start, micros=True),
                    "end": ad._iso(end, micros=True),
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
            # Free-tier option history may be unavailable. Callers must treat
            # missing quotes as direction '?' and never invent a side.
            # Do not keep requesting after the first hard failure.
            return out
        return out

    def option_contracts_for_underlyings(self, underlyings: Iterable[str], day: str) -> list[str]:
        """Best-effort contract list. Free tier falls back from OPRA to indicative."""
        from quant_lab import alpaca_data as ad
        from quant_lab import live_monitor as lm
        from quant_lab import option_flow as of

        acquire(KIND_RECONCILE)
        session = lm.session()
        found: list[str] = []
        for root in underlyings:
            ticker = str(root).strip().upper()
            if not ticker:
                continue
            got: list[str] = []
            from quant_lab.alpaca_tier import is_free, option_feed
            feeds = (option_feed(),) if is_free() else ("opra", "indicative")
            for feed in feeds:
                try:
                    chain = of.chain(ticker, day, session, feed=feed)
                except Exception:
                    chain = {}
                if chain:
                    got.extend(chain)
                    break
                try:
                    params = {"feed": feed, "limit": 1000}
                    for page in ad._paged(f"{of.BASE}/snapshots/{ticker}", params, "snapshots", session):
                        for sym, snap in (page or {}).items():
                            if not of.parse(sym):
                                continue
                            bar = (snap or {}).get("dailyBar") or {}
                            bar_day = ""
                            if bar.get("t"):
                                try:
                                    bar_day = str(pd.Timestamp(bar["t"]).tz_convert(ad.NY).date())
                                except Exception:
                                    bar_day = ""
                            # Keep the contract even when the snapshot daily bar is
                            # not --day; historical trades are filtered by time later.
                            if bar_day and bar_day != day and not bar.get("v"):
                                continue
                            got.append(str(sym))
                    if got:
                        break
                except Exception:
                    continue
            found.extend(got)
        return list(dict.fromkeys(found))
