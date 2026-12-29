"""开市时存盘不能再把整天的索引重建一遍（2026-12-29 看盘停录的原因）。"""
import json
import sqlite3

import pytest

from quant_lab import live_tape as lt
from quant_lab.live_record_io import append_day_records
from quant_lab.ocim_v3 import disk_book as db

DAY = "2026-12-28"
NS = 1_798_468_200_000_000_000


class _Tape:
    def __init__(self, folder):
        self.ocim01_dir, self.opt_day = str(folder), DAY


def _rec(i, premium=250_000.0, bid=None, ask=None, quote_ts=None, multi=True, source="none"):
    return {
        "event_key": f"k{i}", "symbol": "SPY270115C00600000", "underlying": "SPY", "execution_ts": NS + i,
        "price": 5.0, "size": 500, "premium": premium, "condition": "f", "condition_flags": {"multi_leg": multi},
        "bid": bid, "ask": ask, "quote_ts": quote_ts, "quote_source": source,
    }


def _save(book, rows):
    append_day_records(book.tape.ocim01_dir, DAY, rows)
    book.index_pending(rows)


def _large(book):
    con = sqlite3.connect(str(db.index_path(book.tape.ocim01_dir, DAY)))
    try:
        return {k: json.loads(p) for k, p in con.execute("SELECT event_key, payload FROM large_orders")}
    finally:
        con.close()


def test_saving_new_rows_never_rebuilds_the_day(tmp_path, monkeypatch):
    book = db.DiskOcimBook(_Tape(tmp_path))
    _save(book, [_rec(i) for i in range(50)])

    def boom(self):
        raise AssertionError("整天索引被重建")

    monkeypatch.setattr(db.DiskOcimBook, "_rebuild_index_locked", boom)
    for i in range(50, 60):
        _save(book, [_rec(i)])
    assert len(_large(book)) == 60
    got = book.companion_records({"SPY": [NS + 55]}, 2)
    assert {r["event_key"] for r in got} == {"k53", "k54", "k55", "k56", "k57"}


def test_restart_indexes_rows_written_before_a_crash(tmp_path):
    book = db.DiskOcimBook(_Tape(tmp_path))
    _save(book, [_rec(0)])
    append_day_records(str(tmp_path), DAY, [_rec(1)])  # 写进文件、还没进索引就退出
    again = db.DiskOcimBook(_Tape(tmp_path))
    assert again.load_large_from_index() == 2


def test_failed_index_write_is_repaired_by_the_next_save(tmp_path, monkeypatch):
    book = db.DiskOcimBook(_Tape(tmp_path))
    _save(book, [_rec(0)])
    real = db.DiskOcimBook._index_records

    def fail(self, con, records):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(db.DiskOcimBook, "_index_records", fail)
    with pytest.raises(sqlite3.OperationalError):
        _save(book, [_rec(1)])
    monkeypatch.setattr(db.DiskOcimBook, "_index_records", real)
    _save(book, [_rec(2)])
    assert set(_large(book)) == {"k0", "k1", "k2"}


@pytest.mark.parametrize("together", [True, False])
def test_causal_quote_is_not_replaced_by_a_missing_one(tmp_path, together):
    book = db.DiskOcimBook(_Tape(tmp_path))
    good, bad = _rec(0, bid=4.9, ask=5.1, quote_ts=NS - 1), _rec(0)
    for rows in ([[good, bad]] if together else [[good], [bad]]):
        _save(book, rows)
    assert _large(book)["k0"]["bid"] == 4.9


def test_recording_one_trade_does_not_scan_the_screen(tmp_path, monkeypatch):
    tape = lt.Tape(["SPY"])
    tape.opt_day = DAY

    def boom():
        raise AssertionError("每笔成交都扫描全部大单")

    monkeypatch.setattr(tape.options, "all", boom)
    n = tape.record_ocim01_trades([{
        "symbol": "SPY270115C00600000", "premium": 250_000.0, "size": 500, "price": 5.0, "multi": False,
        "time": NS, "codes": "I", "exchange": "C", "trade_id": "1",
    }], received_at=NS + 10)
    assert n == 1


def test_option_prints_finds_only_the_same_print():
    book = lt.Book()
    row = {"symbol": "SPY270115C00600000", "ns": NS, "price": 5.0, "size": 500, "exchange": "C", "ticker": "SPY"}
    book.add([(("a",), row), (("b",), row | {"ns": NS + 1})])
    got = book.option_prints([_rec(0)])
    assert [r["ns"] for r in got] == [NS]
