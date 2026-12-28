"""ChatGPT P0 data-gate acceptance: collisions, causal quotes, small legs, archive."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import option_sides as sides
from quant_lab.ocim_v3.archive import read_jsonl_gz, write_archive
from quant_lab.ocim_v3.recording import RecordBook, build_record, quote_quality

NS = sides.trade_ns("2026-12-23T15:00:00.000000000Z")
SYM = "NVDA270115C00200000"


def test_sides_key_collision_does_not_drop_second_print():
    k1 = sides.key(SYM, NS, 10.0, 100)
    k2 = sides.key(SYM, NS, 10.0, 100)
    assert k1 == k2
    e1 = sides.event_key(SYM, NS, 10.0, 100, exchange="C", source="cloud_recorder", occurrence=0)
    e2 = sides.event_key(SYM, NS, 10.0, 100, exchange="C", source="cloud_recorder", occurrence=1)
    assert e1 != e2
    book = RecordBook()
    a = build_record(source="cloud_recorder", symbol=SYM, price=10.0, size=100, execution_ts=NS,
                     received_at=NS + 1, condition="f", exchange="C")
    b = build_record(source="cloud_recorder", symbol=SYM, price=10.0, size=100, execution_ts=NS,
                     received_at=NS + 2, condition="f", exchange="C")
    book.upsert(a)
    book.upsert(b)
    rows = book.values()
    assert len(rows) == 2
    assert {r["occurrence_index"] for r in rows} == {0, 1}
    assert any(r.get("indistinguishable_duplicate") for r in rows)


def test_future_stale_locked_crossed_quotes():
    assert quote_quality(NS, 9.9, 10.1, NS + 10) == "FUTURE"
    assert quote_quality(NS, 9.9, 10.1, NS - 2_000_000_000) == "STALE"
    assert quote_quality(NS, 10.1, 10.1, NS - 10) == "LOCKED"
    assert quote_quality(NS, 10.2, 10.1, NS - 10) == "CROSSED"
    rec = build_record(source="t", symbol=SYM, price=10.1, size=10, execution_ts=NS, received_at=NS,
                       bid=11.0, ask=11.2, quote_ts=NS + 5)
    assert rec["quote_quality"] == "FUTURE"
    assert rec["bid"] is None and rec["ask"] is None and rec["quote_ts"] is None
    assert rec["post_trade_quote"]["quote_ts"] == NS + 5
    assert sides.direction("C", 10.1, NS, [11.0, 11.2, NS + 5]) == "unk"


def test_early_quote_late_receive_is_not_causal():
    rec = build_record(
        source="t", symbol=SYM, price=10.1, size=10, execution_ts=NS, received_at=NS + 100,
        bid=9.9, ask=10.1, quote_ts=NS - 50, quote_received_at=NS + 80, trade_received_at=NS + 20,
    )
    assert rec["quote_quality"] == "MISSING"
    assert rec["block_reason"] == "EARLY_QUOTE_LATE_RECEIVE"
    assert "EARLY_QUOTE_LATE_RECEIVE" in rec["data_quality"]
    assert rec["bid"] is None
    assert sides.direction("C", 10.1, NS, [9.9, 10.1, NS - 50], quote_received_at=NS + 80, trade_received_at=NS + 20) == "unk"


def test_small_multileg_leg_retained_in_recorder(monkeypatch, tmp_path):
    from scripts import option_side_recorder as rec

    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    r = rec.Recorder(tmp_path / "sides.enc")
    t = type("T", (), {"to_unix_nano": lambda self: NS})()
    r.handle([{"T": "t", "S": SYM, "p": 1.0, "s": 5, "t": t, "c": ["f"], "x": "C", "i": "small-ml"}])
    rows = r.ocim01.values()
    assert rows and rows[0]["trade_id"] == "small-ml"
    assert rows[0]["below_display_threshold"] is True
    assert rows[0]["condition_flags"]["multi_leg"] is True
    assert r.coverage["small_multileg_kept"] >= 1


def test_quote_trade_cross_day_is_not_causal():
    trade = sides.trade_ns("2026-12-23T14:30:00Z")  # 09:30 ET
    quote = sides.trade_ns("2026-12-23T04:59:00Z")  # previous ET evening
    rec = build_record(source="t", symbol=SYM, price=10.0, size=10, execution_ts=trade, received_at=trade,
                       bid=9.9, ask=10.1, quote_ts=quote)
    assert rec["quote_quality"] != "CAUSAL_OK"
    assert "QUOTE_TRADE_CROSS_DAY" in rec["data_quality"] or rec["quote_quality"] == "STALE"


def test_snapshot_failure_and_429_degrade_to_null(monkeypatch, tmp_path):
    from scripts import option_side_recorder as rec

    class Boom:
        def __init__(self, code=None):
            self.code = code

        def get(self, *a, **k):
            err = RuntimeError("fail")
            if self.code:
                err.response = type("R", (), {"status_code": self.code})()
            raise err

    ns = NS
    monkeypatch.setenv("APCA_API_KEY_ID", "k")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    r = rec.Recorder(tmp_path / "s.enc")
    monkeypatch.setattr(rec.lm, "session", lambda: Boom())
    r.quote(SYM, ns, 10.0, 3000)
    m = r.meta[sides.key(SYM, ns, 10.0, 3000)]
    assert m["bid"] is None and m["quote_source"] == "missing"
    assert r.coverage["snapshot_fail"] >= 1

    r2 = rec.Recorder(tmp_path / "s2.enc")
    monkeypatch.setattr(rec.lm, "session", lambda: Boom(429))
    r2.quote(SYM, ns, 10.0, 3000)
    assert r2.coverage["http_429"] >= 1
    assert r2.meta[sides.key(SYM, ns, 10.0, 3000)]["bid"] is None


def test_low_permission_missing_fields_stay_null():
    rec = build_record(source="t", symbol=SYM, price=10.0, size=10, execution_ts=NS, received_at=NS)
    assert rec["exchange"] is None
    assert rec["trade_id"] is None
    assert rec["native_complex_id"] is None
    assert rec["iv"] is None and rec["delta"] is None
    assert rec["report_ts"] is None
    assert "EXCHANGE_UNAVAILABLE" in rec["data_quality"]
    assert "TRADE_ID_UNAVAILABLE" in rec["data_quality"]
    assert "NATIVE_COMPLEX_ID_UNAVAILABLE" in rec["data_quality"]


def test_archive_tables_are_compressed_idempotent_and_checksummed(tmp_path):
    trades = [build_record(source="t", symbol=SYM, price=10.1, size=1500, execution_ts=NS, received_at=NS,
                           condition="f", bid=9.9, ask=10.1, quote_ts=NS - 20_000_000, exchange="C", trade_id="a1")]
    quotes = [{"symbol": SYM, "bid": 9.9, "ask": 10.1, "quote_ts": NS - 20_000_000, "received_at": NS - 10_000_000}]
    matches = [{"event_key": trades[0]["event_key"], "quote_quality": "CAUSAL_OK"}]
    combos = [{"leg_event_keys": [trades[0]["event_key"]], "complete": False}]
    first = write_archive(tmp_path, "2026-12-23", trades=trades, quotes=quotes, matches=matches, combos=combos)
    assert first["idempotent"] is False
    man = first["manifest"]
    assert man["schema_version"] == "sqrc-ocim-01-archive-v1"
    assert (tmp_path / "option_ocim_trades" / "2026-12-23.jsonl.gz").is_file()
    assert (tmp_path / "option_ocim_quality" / "2026-12-23.manifest.json").is_file()
    loaded = read_jsonl_gz(tmp_path / "option_ocim_trades" / "2026-12-23.jsonl.gz")
    assert loaded[0]["execution_ts"] == NS  # nanoseconds preserved
    second = write_archive(tmp_path, "2026-12-23", trades=trades, quotes=quotes, matches=matches, combos=combos)
    assert second["idempotent"] is True
    assert man["files"]["option_ocim_trades"]["sha256"]
    later = build_record(source="t", symbol=SYM, price=10.2, size=1600, execution_ts=NS + 1_000_000, received_at=NS + 1_000_000,
                         condition="f", bid=10.0, ask=10.2, quote_ts=NS, exchange="C", trade_id="a2")
    grown = write_archive(tmp_path, "2026-12-23", trades=[later], quotes=quotes, matches=[{"event_key": later["event_key"], "quote_quality": "CAUSAL_OK"}], combos=combos)
    assert grown["idempotent"] is False
    merged = read_jsonl_gz(tmp_path / "option_ocim_trades" / "2026-12-23.jsonl.gz")
    assert {row["event_key"] for row in merged} == {trades[0]["event_key"], later["event_key"]}
    partial = write_archive(tmp_path, "2026-12-23", trades=[{**later, "quote_quality": "MISSING", "bid": None, "ask": None, "quote_ts": None}], quotes=[], matches=[], combos=[])
    kept = read_jsonl_gz(tmp_path / "option_ocim_trades" / "2026-12-23.jsonl.gz")
    assert len(kept) == 2 and {row["trade_id"] for row in kept} == {"a1", "a2"}
    assert next(row for row in kept if row["trade_id"] == "a2")["quote_quality"] == "CAUSAL_OK"
    assert partial["manifest"]["files"]["option_ocim_trades"]["rows"] == 2


def test_csv_schema_still_nineteen_columns():
    import option_trades_store as st

    assert len(st.COLS) == 19
    text = (ROOT / ".github/workflows/option-sides.yml").read_text(encoding="utf-8")
    assert 'cron: "7,27,47 12-13 * * 1-5"' in text
    store = (ROOT / ".github/workflows/option-trades-store.yml").read_text(encoding="utf-8")
    assert 'cron: "41 16,18,21 * * 1-5"' in store
    assert 'cron: "15 10-16 * * 1-5"' in store
    assert "options_only" in store
    assert "cancel-in-progress: false" in store
    assert "option_ocim_trades" in store
