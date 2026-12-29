"""Dark-pool / option prints: pagination overlap must not triple-count the same trade."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab import option_flow as of  # noqa: E402

DAY = "2026-12-23"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))


def _tape():
    tape = lt.Tape(["AMD", "GOOGL", "NVDA"])
    tape.reset_stock(DAY, BOUNDS)
    tape.reset_option(DAY, BOUNDS)
    tape.paths = {"AMD": pd.Series([484.0], index=[BOUNDS[0]]), "NVDA": pd.Series([140.0], index=[BOUNDS[0]])}
    return tape


def test_dark_pagination_overlap_is_not_triple_counted(monkeypatch):
    print_row = {"t": "2026-12-23T21:05:59Z", "x": "D", "p": 484.0, "s": 2300, "i": 9001, "c": []}
    pages = [{"AMD": [print_row, print_row]}, {"AMD": [print_row]}]
    monkeypatch.setattr(lt.ad, "_paged", lambda *a, **k: iter(pages))
    tape = _tape()
    tape.dark_trades(["AMD"], pd.Timestamp(f"{DAY} 16:00", tz=ad.NY), pd.Timestamp(f"{DAY} 17:10", tz=ad.NY))
    rows = tape.dark.all()
    assert len(rows) == 1
    assert rows[0]["ticker"] == "AMD" and rows[0]["price"] == 484.0
    state = tape.state()
    assert state["dark_count"] == 1
    assert sum(b["n"] for b in state["dark_total"]) == 1
    assert abs(sum(b["money"] for b in state["dark_total"]) - 484.0 * 2300) < 1e-6


def test_dark_sidecar_restore_drops_duplicate_rows(tmp_path):
    tape = _tape()
    tape.dark_dir = tmp_path
    path = tape.dark_sidecar_path(DAY)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ticker": "GOOGL", "ns": 1_767_000_008_000_000_000, "time": "17:00:08",
        "price": 190.0, "size": 337000.0, "money": 64_030_000.0, "when": "盘后",
        "side": "unk", "exchange": "D", "trade_id": "g1",
    }
    path.write_text("".join(__import__("json").dumps(rec) + "\n" for _ in range(3)), encoding="utf-8")
    assert tape.load_dark_sidecar(DAY) == 1
    assert len(tape.dark.all()) == 1


def test_option_pagination_overlap_does_not_inflate_totals(monkeypatch):
    trade = {
        "symbol": "NVDA270115C00140000", "premium": 1_200_000.0, "size": 1000, "multi": False,
        "time": "2026-12-23T15:57:14Z", "price": 12.0, "codes": "", "exchange": "A", "trade_id": "opt-1",
    }
    monkeypatch.setattr(of, "big_trades", lambda *a, **k: [trade, trade, trade])
    tape = _tape()
    tape.fetch_options(["NVDA"], BOUNDS[0], live=False)
    tape.combine()
    state = tape.state()
    assert len(tape.options.all()) == 1
    assert state["option_count"] == 1
    assert sum(b["n"] for b in state["option_total"]) == 1
