"""Synthetic SIP-like tape for DPDC tests and the offline report.

These rows are fixtures, not market data. No true aggressor labels are attached.
"""
from __future__ import annotations

import pandas as pd

NY = "America/New_York"
DAY = "2026-12-15"
SYMBOL = "SPY"


def ns_at(clock: str) -> int:
    return int(pd.Timestamp(f"{DAY} {clock}", tz=NY).tz_convert("UTC").value)


def iso_at(clock: str) -> str:
    return pd.Timestamp(ns_at(clock), tz="UTC").isoformat()


def quote(clock, bid, ask, bs=100, az=100):
    return {"t": iso_at(clock), "bp": bid, "ap": ask, "bs": bs, "as": az, "ns": ns_at(clock)}


def _refresh_before(quotes, clock):
    """Copy the latest quote strictly before ``clock`` to 200 ms before the print."""
    trade_ns = ns_at(clock)
    prior = [q for q in quotes if int(q["ns"]) < trade_ns]
    if not prior:
        return
    last = max(prior, key=lambda q: int(q["ns"]))
    q_ns = trade_ns - 200_000_000
    qclock = pd.Timestamp(q_ns, tz="UTC").tz_convert(NY).strftime("%H:%M:%S.%f")[:-3]
    quotes.append(quote(qclock, last["bp"], last["ap"], last["bs"], last["as"]))


def trade(clock, price, size, *, conditions=None, exchange="D", trade_id=None, **extra):
    row = {
        "symbol": SYMBOL,
        "ticker": SYMBOL,
        "t": iso_at(clock),
        "ns": ns_at(clock),
        "execution_ns": ns_at(clock),
        "trade_time_basis": "execution",
        "price": price,
        "size": size,
        "exchange": exchange,
        "x": exchange,
        "conditions": conditions or [],
        "c": conditions or [],
        "trade_id": trade_id,
    }
    row.update(extra)
    return row


def synthetic_session():
    """One regular session with ordinary, midpoint, large, late, and special prints."""
    quotes = [
        quote("09:30:00.000", 99.90, 100.10, 500, 500),
        quote("09:45:00.000", 99.91, 100.09, 400, 400),
        quote("10:00:00.000", 100.00, 100.02, 300, 200),
        quote("10:00:00.400", 100.00, 100.02, 300, 100),  # ask size drops by 100
        quote("10:15:00.000", 100.10, 100.12, 250, 250),
        quote("10:30:00.000", 100.20, 100.22, 250, 250),
        quote("10:45:00.000", 100.00, 100.00, 100, 100),  # locked, later replaced
        quote("10:45:00.200", 100.18, 100.22, 200, 200),
        quote("11:00:00.000", 100.30, 100.34, 200, 200),
        quote("11:20:00.000", 100.40, 100.44, 200, 200),
        quote("11:40:00.000", 100.10, 100.50, 200, 200),  # wide, midpoint 100.30
        quote("13:00:00.000", 100.50, 100.54, 200, 200),
        quote("13:30:00.000", 100.60, 100.64, 200, 200),
        quote("14:00:00.000", 100.40, 100.44, 200, 200),
        quote("14:30:00.000", 100.20, 100.24, 200, 200),
        quote("15:00:00.000", 100.00, 100.04, 200, 200),
        quote("15:30:00.000", 99.80, 99.84, 200, 200),
        # Report-time trap: after 15:40 the quote jumps. A late print executed at
        # 15:40:00.100 must not be matched to the 15:40:05 quote.
        quote("15:40:00.000", 99.70, 99.74, 200, 200),
        quote("15:40:05.000", 101.00, 101.04, 200, 200),
    ]
    prints = []
    # A fresh quote 200 ms before each ordinary print. DPIM rejects quotes older than 1500 ms.
    clocks = [
        ("09:31:00.100", 100.10, 100),
        ("09:32:00.100", 99.90, 100),
        ("09:46:00.100", 100.09, 120),
        ("09:47:00.100", 100.00, 80),  # inside
        ("10:00:00.200", 100.02, 100),  # at ask; next quote drops ask size by 100
        ("10:16:00.100", 100.12, 90),
        ("10:31:00.100", 100.20, 90),
        ("10:46:00.100", 100.22, 70),
        ("11:01:00.100", 100.34, 60),
        ("11:21:00.100", 100.40, 60),
        ("11:41:00.100", 100.30, 50),  # exact midpoint of 100.10/100.50
        ("11:42:00.100", 100.36, 50),  # inside, above mid
        ("13:01:00.100", 100.54, 40),
        ("13:31:00.100", 100.60, 40),
        ("14:01:00.100", 100.44, 40),
        ("14:02:00.100", 100.40, 40),  # at bid → sell
        ("14:31:00.100", 100.20, 40),
        ("14:32:00.100", 100.22, 40),  # midpoint of 100.20/100.24
        ("15:01:00.100", 100.04, 40),
        ("15:02:00.100", 100.00, 40),  # at bid → sell
        ("15:31:00.100", 99.80, 40),
    ]
    for i, (clock, price, size) in enumerate(clocks):
        prints.append(trade(clock, price, size, trade_id=f"n{i}"))
        _refresh_before(quotes, clock)

    extra = [
        trade("13:05:00.100", 100.541, 30, trade_id="bj-sell"),
        trade("13:06:00.100", 100.549, 30, trade_id="bj-buy"),
        trade("13:07:00.100", 100.545, 30, trade_id="bj-mid"),
        trade("14:05:00.100", 100.44, 3000, trade_id="blk1"),
        trade("14:10:00.100", 100.44, 12000, trade_id="blk2"),
        trade("14:35:00.100", 100.20, 60000, trade_id="blk5"),  # at bid, about $6.0M
        trade("15:05:00.100", 100.00, 120000, trade_id="blk10"),  # at bid, about $12.0M
        trade("14:12:00.100", 100.40, 100, conditions=["W"], trade_id="vwap"),
        trade("14:13:00.100", 100.40, 100, trade_id="cx1", update="canceled", u="canceled"),
        trade("14:14:00.100", 100.41, 100, trade_id="dup"),
        trade("14:14:00.200", 100.41, 100, trade_id="dup"),
    ]
    for pr in extra:
        prints.append(pr)
        clock = pd.Timestamp(pr["execution_ns"], tz="UTC").tz_convert(NY).strftime("%H:%M:%S.%f")[:-3]
        _refresh_before(quotes, clock)

    # Late report: execution time known, quote must be the 15:40:00 book, not 15:40:05.
    prints.append(trade(
        "15:40:00.100", 99.74, 100, conditions=["Z"], trade_id="late-known",
        report_ns=ns_at("15:40:05.000"), report_ts=iso_at("15:40:05.000"), delayed=True,
    ))
    # Late report with only the report clock. Must not be labeled from the report-time quote.
    prints.append(trade(
        "15:40:05.000", 101.04, 100, conditions=["Z"], trade_id="late-unknown",
        execution_ns=None, ns=None, trade_time_basis="report", report_only=True,
        report_ns=ns_at("15:40:05.000"), delayed=True,
    ))
    # On-exchange print: excluded from the dark-pool sample.
    prints.append(trade("15:10:00.100", 100.04, 100, exchange="Q", trade_id="lit"))

    trades_for_tick = []
    for pr in prints:
        if pr.get("execution_ns") is None:
            continue
        trades_for_tick.append({
            "t": pr["t"], "p": pr["price"], "price": pr["price"],
            "conditions": pr["conditions"], "c": pr["conditions"],
        })
    return {
        "symbol": SYMBOL,
        "quotes": sorted(quotes, key=lambda q: int(q["ns"])),
        "prints": prints,
        "trades": trades_for_tick,
    }
