"""KP1 in-memory quote cache with a hard cap. Oldest quotes are evicted first.

Observation only. PRODUCTION_WEIGHT stays 0.0. Never waits on the network.
"""
from __future__ import annotations

from collections import OrderedDict, deque

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT, QUOTE_AGE_MS

assert PRODUCTION_WEIGHT == 0.0

DEFAULT_QUOTE_CAP = 80_000
PER_SYMBOL_HISTORY = 16


class QuoteCache:
    """Bounded NBBO cache. Lookup is O(history per symbol), never a day scan."""

    def __init__(self, cap: int = DEFAULT_QUOTE_CAP):
        self.cap = max(1, int(cap))
        self._order: OrderedDict[tuple[str, int], dict] = OrderedDict()
        self._by_symbol: dict[str, deque] = {}
        self.evicted = 0

    def __len__(self) -> int:
        return len(self._order)

    def put(self, quote: dict) -> dict | None:
        symbol = str(quote.get("symbol") or "")
        q_ns = quote.get("quote_ts")
        if not symbol or q_ns is None:
            return None
        try:
            q_ns = int(q_ns)
            bid = float(quote["bid"])
            ask = float(quote["ask"])
        except (TypeError, ValueError, KeyError):
            return None
        packed = {
            "symbol": symbol,
            "bid": bid,
            "ask": ask,
            "quote_ts": q_ns,
            "bid_size": quote.get("bid_size"),
            "ask_size": quote.get("ask_size"),
            "received_at": quote.get("received_at"),
            "quote_source": quote.get("quote_source") or "ws",
        }
        key = (symbol, q_ns)
        if key in self._order:
            self._order.move_to_end(key)
            self._order[key] = packed
        else:
            self._order[key] = packed
            hist = self._by_symbol.get(symbol)
            if hist is None:
                hist = deque(maxlen=PER_SYMBOL_HISTORY)
                self._by_symbol[symbol] = hist
            hist.append(q_ns)
        while len(self._order) > self.cap:
            old_key, _old = self._order.popitem(last=False)
            self.evicted += 1
            hist = self._by_symbol.get(old_key[0])
            if hist:
                try:
                    hist.remove(old_key[1])
                except ValueError:
                    pass
                if not hist:
                    self._by_symbol.pop(old_key[0], None)
        return packed

    def causal(self, symbol: str, trade_ns: int) -> dict | None:
        """Latest quote with quote_ts <= trade_ns. Fixed work: at most PER_SYMBOL_HISTORY."""
        hist = self._by_symbol.get(str(symbol))
        if not hist:
            return None
        chosen = None
        for q_ns in hist:
            if int(q_ns) <= int(trade_ns):
                row = self._order.get((str(symbol), int(q_ns)))
                if row is not None:
                    chosen = row
        return chosen

    def usable_for_direction(self, symbol: str, trade_ns: int, trade_received_at=None) -> dict | None:
        quote = self.causal(symbol, trade_ns)
        if quote is None:
            return None
        age_ms = (int(trade_ns) - int(quote["quote_ts"])) / 1_000_000.0
        if age_ms > float(QUOTE_AGE_MS):
            return None
        bid, ask = quote.get("bid"), quote.get("ask")
        if bid is None or ask is None or float(bid) <= 0 or float(ask) <= 0:
            return None
        if float(bid) >= float(ask):
            return None
        q_recv = quote.get("received_at")
        if (
            q_recv is not None
            and trade_received_at is not None
            and int(q_recv) > int(trade_received_at)
        ):
            return None
        return quote
