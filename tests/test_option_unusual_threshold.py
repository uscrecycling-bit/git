"""Options 异常大单：指数/ETF ≥$10M，个股 ≥$1M。门槛只在 live_monitor 定义一次。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import live_monitor as lm  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
import live_window as lw  # noqa: E402

HTML = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")


def test_unusual_thresholds_are_tiered_and_shared():
    for ticker in ("SPX", "SPY", "QQQ", "IWM", "SMH", "SPCX"):
        assert lm.option_unusual_threshold(ticker) == 10_000_000
        assert lt.actionable_min_money(ticker) == 10_000_000
    for ticker in ("NVDA", "TSLA", "MU", "AVGO", "VST", "GOOGL", "AAPL"):
        assert lm.option_unusual_threshold(ticker) == 1_000_000
        assert lt.actionable_min_money(ticker) == 1_000_000
    assert lm.option_large_order_threshold("SPY") == 1_000_000
    assert lm.option_large_order_threshold("NVDA") == 250_000
    assert lm.dark_pool_unusual_threshold() == 10_000_000


def test_live_payload_marks_unusual_with_shared_threshold():
    src = lw.Demo()
    state = lw.live_state_payload(src)
    assert state["options"]
    for row in state["options"]:
        floor = lm.option_unusual_threshold(row["ticker"])
        assert bool(row.get("unusual")) is (float(row.get("money") or 0) >= floor)
    alerts = [r for r in state["options"] if r.get("unusual")]
    assert all(float(r["money"]) >= lm.option_unusual_threshold(r["ticker"]) for r in alerts)


def test_unusual_pill_and_highlight_markup():
    assert 'data-q="unusual"' in HTML
    assert "chips.unusual&&!r.unusual" in HTML
    assert "orow.unusual" in HTML
    assert 'id="opin"' not in HTML
    assert "function paintAlerts(" not in HTML
