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


NS = int(pd.Timestamp(f"{DAY} 15:59:51.007095415", tz=ad.NY).value)


def _opt(tape, exchange="", price=10.0, size=3000, symbol="NVDA270115C00140000", multi=False, ns=NS):
    return tape.option_trade({
        "symbol": symbol, "premium": price * size * 100, "size": size, "multi": multi, "price": price,
        "time": pd.Timestamp(ns, tz="UTC").isoformat(), "codes": "f" if multi else "I", "how": "",
        "exchange": exchange, "trade_id": None})


def test_archive_copy_without_exchange_is_the_same_print_in_either_order():
    for order in (("", "A"), ("A", "")):
        tape = _tape()
        fresh = [len(tape.options.add([_opt(tape, x)])) for x in order]
        rows = tape.options.all()
        assert fresh == [1, 0] and len(rows) == 1
        assert rows[0]["exchange"] == "A" and rows[0]["money"] == 3_000_000.0
        for x in ("", "A", ""):
            assert tape.options.add([_opt(tape, x)]) == []
    tape = _tape()
    assert len(tape.options.add([_opt(tape, ""), _opt(tape, "A")])) == 1


def test_two_real_exchanges_at_the_same_time_are_both_kept():
    for order in (("A", "C"), ("", "A", "C"), ("A", "C", "")):
        tape = _tape()
        for x in order:
            tape.options.add([_opt(tape, x)])
        assert sorted(r["exchange"] for r in tape.options.all()) == ["A", "C"]


def test_merge_keeps_known_side_and_fills_missing_side():
    tape = _tape()
    archive, fetched = _opt(tape, ""), _opt(tape, "A")
    archive[1].update(side="bull", q=[9.8, 10.0, NS - 1])
    tape.options.add([fetched])
    before = tape.options.changed
    tape.options.add([archive])
    row = tape.options.all()[0]
    assert row["side"] == "bull" and row["q"] == [9.8, 10.0, NS - 1] and tape.options.changed == before + 1
    other = _opt(tape, "")
    other[1].update(side="bear", q=[10.0, 10.2, NS - 1])
    tape.options.add([other])
    assert tape.options.all()[0]["side"] == "bull"


def test_combo_size_is_not_doubled_after_archive_and_refetch():
    tape = _tape()
    legs = (("NVDA270115C00140000", 11.0), ("NVDA270115P00140000", 7.7))
    for x in ("", "A"):
        tape.options.add([_opt(tape, x, price=p, size=300, symbol=s, multi=True) for s, p in legs])
    tape.combine()
    assert len(tape.orders) == 1
    assert tape.orders[0]["money"] == (11.0 + 7.7) * 300 * 100
    assert [x["size"] for x in tape.orders[0]["legs"]] == [300, 300]


def test_drop_then_add_again_works():
    tape = _tape()
    key, row = _opt(tape, "A")
    tape.options.add([(key, row)])
    tape.options.drop(key)
    assert tape.options.all() == []
    assert len(tape.options.add([_opt(tape, "")])) == 1
