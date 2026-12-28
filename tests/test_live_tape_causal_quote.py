"""Causal quote lookup for the local 8765 tape. After-trade fallback is rejected."""
import pandas as pd

from quant_lab import alpaca_data as ad
from quant_lab import live_tape as lt

DAY = "2026-12-23"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))


def _tape():
    t = lt.Tape(["SPY"])
    t.reset_stock(DAY, BOUNDS)
    t.reset_option(DAY, BOUNDS)
    return t


def test_quote_never_uses_after_trade_fallback():
    tape = _tape()
    s, ns = "NVDA270115C00200000", 10_000_000_000
    tape.quotes[s].append(([11.0, 12.0, ns + 5], ns + 9))
    assert tape.quote(s, ns, 10.0, 1) is None


def test_quote_prefers_pretrade_over_later_quote():
    tape = _tape()
    s, ns = "NVDA270115C00200000", 10_000_000_000
    tape.quotes[s].append(([9.0, 10.0, ns - 5], ns - 1))
    tape.quotes[s].append(([11.0, 12.0, ns + 5], ns + 9))
    got = tape.quote(s, ns, 10.0, 1)
    assert got is not None and got[0] == 9.0 and got[2] == ns - 5


def test_recorded_future_quote_is_ignored():
    tape = _tape()
    s, ns, price, size = "NVDA270115C00200000", 10_000_000_000, 10.0, 1
    from quant_lab import option_sides as sides

    tape.recorded[sides.key(s, ns, price, size)] = [11.0, 12.0, ns + 8]
    tape.quotes[s].append(([9.0, 10.0, ns - 5], ns - 1))
    got = tape.quote(s, ns, price, size)
    assert got is not None and got[0] == 9.0
