"""DPDC V1.0 algorithm formulas. Synthetic inputs only."""
from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from research.dpdc.algorithms import (  # noqa: E402
    bjzz,
    bjzz_fraction,
    clnv,
    emo,
    lee_ready,
    normal_cdf,
    tick_rule,
)
from research.dpdc.bvc import bvc_buy_share, classify_bars  # noqa: E402
from research.dpdc.fi import fi_classify, volume_change  # noqa: E402

BID, ASK = "100.00", "100.10"  # mid 100.05; CLNV sell edge 100.03; buy edge 100.07


def test_tick_rule_uptick_downtick_and_no_random_first_trade():
    assert tick_rule("10.02", "10.01") == ("BUY", "uptick")
    assert tick_rule("10.00", "10.01") == ("SELL", "downtick")
    assert tick_rule("10.01", None)[0] == "UNKNOWN"
    assert tick_rule("10.01", "10.01")[0] == "UNKNOWN"


def test_lee_ready_quote_then_tick_at_mid():
    assert lee_ready("100.06", BID, ASK, "100.00", quote_ok=True)[0] == "BUY"
    assert lee_ready("100.04", BID, ASK, "100.10", quote_ok=True)[0] == "SELL"
    assert lee_ready("100.05", BID, ASK, "100.04", quote_ok=True) == ("BUY", "lr_mid_uptick")
    assert lee_ready("100.06", BID, ASK, "100.00", quote_ok=False)[0] == "UNKNOWN"


def test_emo_only_at_quote_uses_quote_rule():
    assert emo("100.10", BID, ASK, "99.00", quote_ok=True)[0] == "BUY"
    assert emo("100.00", BID, ASK, "101.00", quote_ok=True)[0] == "SELL"
    # Inside the spread EMO ignores the midpoint and uses the tick.
    assert emo("100.06", BID, ASK, "100.07", quote_ok=True)[0] == "SELL"
    assert emo("100.04", BID, ASK, "100.03", quote_ok=True)[0] == "BUY"


def test_clnv_thirty_forty_thirty():
    # 100.08 is inside (100.07, 100.10] → buy even if the tick is down.
    assert clnv("100.08", BID, ASK, "100.09", quote_ok=True)[0] == "BUY"
    # 100.02 is inside [100.00, 100.03) → sell even if the tick is up.
    assert clnv("100.02", BID, ASK, "100.01", quote_ok=True)[0] == "SELL"
    # Middle 40% uses the tick, including the midpoint.
    assert clnv("100.05", BID, ASK, "100.04", quote_ok=True)[0] == "BUY"
    assert clnv("100.06", BID, ASK, "100.07", quote_ok=True)[0] == "SELL"
    # Through the ask is outside the CLNV quote band → tick.
    assert clnv("100.11", BID, ASK, "100.12", quote_ok=True)[0] == "SELL"


def test_bjzz_subpenny_ranges():
    assert bjzz_fraction("10.001") == Decimal("0.1")
    assert bjzz("10.001", off_exchange=True)[0] == "SELL"
    assert bjzz("10.009", off_exchange=True)[0] == "BUY"
    assert bjzz("10.005", off_exchange=True)[0] == "UNKNOWN"
    assert bjzz("10.000", off_exchange=True)[0] == "UNKNOWN"
    assert bjzz("10.004", off_exchange=True)[0] == "UNKNOWN"
    assert bjzz("10.006", off_exchange=True)[0] == "UNKNOWN"
    assert bjzz("10.001", off_exchange=False)[0] == "UNKNOWN"


def test_bvc_is_interval_share_and_sigma_ignores_current_bar():
    assert abs(normal_cdf(0.0) - 0.5) < 1e-12
    assert bvc_buy_share(0.0, 1.0) == 0.5
    bars = []
    price = 100.0
    for i in range(8):
        price += 0.10 if i % 2 == 0 else -0.04
        bars.append({"bar_end_ns": (i + 1) * 60_000_000_000, "last_price": price, "volume": 1000, "money": 100000})
    got = classify_bars(bars, min_changes=5)
    assert got[0]["status"] == "UNKNOWN"
    # Sigma becomes available only after 5 prior changes, so bar index 6 is the first SHARE
    # (index 0 has no delta; deltas exist at 1.. ; need 5 prior deltas before the current bar).
    statuses = [g["status"] for g in got]
    assert "SHARE" in statuses
    first = next(i for i, g in enumerate(got) if g["status"] == "SHARE")
    assert first >= 6
    row = got[first]
    assert row["buy_share"] is not None
    assert abs(row["buy_share"] + row["sell_share"] - 1.0) < 1e-12
    # A later bar's sigma must not be required for an earlier bar: recomputing a prefix matches.
    prefix = classify_bars(bars[: first + 1], min_changes=5)
    assert prefix[first]["sigma"] == row["sigma"]


def test_fi_unique_ask_match_and_hidden_mid_without_tick():
    quotes = [
        {"t": 1_000, "bp": 100.00, "ap": 100.10, "bs": 50, "as": 80},
        {"t": 2_000, "bp": 100.00, "ap": 100.10, "bs": 50, "as": 30},
    ]
    hit = fi_classify(
        price="100.10", size=50, trade_ns=1_500, quotes=quotes,
        bid=100.00, ask=100.10, quote_ts=1_000, quote_ok=True,
    )
    assert hit["label"] == "BUY" and hit["step"] == 2
    mid = fi_classify(
        price="100.05", size=10, trade_ns=1_500, quotes=quotes[:1],
        bid=100.00, ask=100.10, quote_ts=1_000, quote_ok=True,
    )
    assert mid["label"] == "MID" and mid["step"] == 4
    assert volume_change(Decimal("100.10"), Decimal(80), Decimal("100.10"), Decimal(30), side="ask") == Decimal(50)


def test_bvc_not_a_per_print_algorithm():
    import research.dpdc.algorithms as alg
    assert not hasattr(alg, "bvc")
