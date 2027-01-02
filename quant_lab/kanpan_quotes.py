"""Bounded in-memory quote window for the collector.

Quotes are not persisted. Lookup is per symbol, newest causal quote at or
before the trade. The ring drops the oldest quote when it is full, and keeps
the latest quote so a trade can still see the quote that arrived just before it.
Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

from collections import OrderedDict, deque

from quant_lab.kanpan_runtime import QUOTE_RING_PER_SYMBOL, QUOTE_RING_SYMBOLS
from quant_lab.live_nbbo import quote_valid_for_direction
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0


class QuoteWindow:
    def __init__(self, per_symbol: int = QUOTE_RING_PER_SYMBOL, max_symbols: int = QUOTE_RING_SYMBOLS):
        self.per_symbol = int(per_symbol)
        self.max_symbols = int(max_symbols)
        self._rings: OrderedDict[str, deque] = OrderedDict()
        self.dropped = 0

    def __len__(self) -> int:
        return sum(len(ring) for ring in self._rings.values())

    def add(self, symbol: str, bid, ask, quote_ts, bid_size=None, ask_size=None) -> None:
        symbol = str(symbol or "")
        if not symbol:
            return
        try:
            bid_f, ask_f, ts = float(bid), float(ask), int(quote_ts)
        except (TypeError, ValueError):
            return
        if not (bid_f >= 0 and ask_f > bid_f):
            return
        ring = self._rings.get(symbol)
        if ring is None:
            if len(self._rings) >= self.max_symbols:
                self._rings.popitem(last=False)
                self.dropped += 1
            ring = deque(maxlen=self.per_symbol)
            self._rings[symbol] = ring
        else:
            self._rings.move_to_end(symbol)
        if ring.maxlen and len(ring) >= ring.maxlen:
            self.dropped += 1
        ring.append((ts, bid_f, ask_f, bid_size, ask_size))

    def causal(self, symbol: str, trade_ns: int) -> dict | None:
        """Latest quote with quote_ts <= trade_ns and age <= 1.5 s. O(ring)."""
        ring = self._rings.get(str(symbol or ""))
        if not ring:
            return None
        trade_ns = int(trade_ns)
        chosen = None
        for ts, bid, ask, bid_size, ask_size in reversed(ring):
            if ts <= trade_ns:
                chosen = (ts, bid, ask, bid_size, ask_size)
                break
        if chosen is None:
            return None
        ts, bid, ask, bid_size, ask_size = chosen
        if not quote_valid_for_direction(bid, ask, ts, trade_ns):
            return None
        lag_ms = (trade_ns - ts) / 1_000_000.0
        return {
            "bid": bid,
            "ask": ask,
            "bid_size": bid_size,
            "ask_size": ask_size,
            "quote_ts": ts,
            "quote_lag_ms": round(lag_ms, 3),
            "quote_source": "ws",
        }
