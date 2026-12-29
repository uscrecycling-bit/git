"""Dual timestamps and reconnect gap logging for option recording.

Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad
from quant_lab import live_nbbo as nbbo
from quant_lab import live_tape as lt
from quant_lab import option_sides as sides
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT
from quant_lab.ocim_v3.recording import build_record

DAY = "2026-12-23"
NS = sides.trade_ns("2026-12-23T15:00:00.000000000Z")
SYM = "NVDA270115C00200000"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_lookup_causal_quote_with_recv_keeps_exchange_and_receive_clocks():
    history = [
        ([9.9, 10.1, NS - 40_000_000], NS - 30_000_000),
        ([11.0, 11.2, NS + 10_000_000], NS + 20_000_000),
    ]
    quote, recv = nbbo.lookup_causal_quote_with_recv(history, NS, max_age_ms=1500)
    assert quote == [9.9, 10.1, NS - 40_000_000]
    assert recv == NS - 30_000_000
    assert nbbo.lookup_causal_quote(history, NS, max_age_ms=1500) == quote


def test_live_tape_ocim01_records_quote_and_trade_receive_timestamps(tmp_path):
    tape = lt.Tape(["NVDA"])
    tape.reset_stock(DAY, BOUNDS)
    tape.reset_option(DAY, BOUNDS)
    tape.set_watchlist(["NVDA"])
    tape.ocim01_dir = tmp_path
    quote_recv = NS - 20_000_000
    tape.quotes[SYM].append(([9.9, 10.1, NS - 40_000_000], quote_recv))
    trade_recv = NS + 5_000_000
    n = tape.record_ocim01_trades(
        [{
            "symbol": SYM,
            "premium": 1_515_000.0,
            "size": 1500,
            "time": NS,
            "price": 10.1,
            "codes": "",
            "exchange": "C",
            "trade_id": "dual-1",
        }],
        received_at=trade_recv,
    )
    assert n == 1
    rec = tape.ocim01.values()[0]
    assert rec["execution_ts"] == NS
    assert rec["quote_ts"] == NS - 40_000_000
    assert rec["received_at"] == trade_recv
    assert rec["trade_received_at"] == trade_recv
    assert rec["quote_received_at"] == quote_recv
    assert rec["quote_quality"] == "CAUSAL_OK"


def test_snapshot_ingest_does_not_mix_wall_clock_with_historical_trade_stamp(tmp_path):
    tape = lt.Tape(["NVDA"])
    tape.reset_stock(DAY, BOUNDS)
    tape.reset_option(DAY, BOUNDS)
    tape.set_watchlist(["NVDA"])
    tape.ocim01_dir = tmp_path
    tape.ingest_snapshot_quotes({SYM: {"latestQuote": {"bp": 9.9, "ap": 10.1, "t": NS - 40_000_000}}})
    tape.record_ocim01_trades(
        [{
            "symbol": SYM, "premium": 1_515_000.0, "size": 1500, "time": NS,
            "price": 10.1, "codes": "", "exchange": "C", "trade_id": "hist-stamp",
        }],
        received_at=NS + 10,
    )
    rec = tape.ocim01.values()[0]
    assert rec["quote_quality"] == "CAUSAL_OK"
    assert rec["bid"] == 9.9


def test_live_tape_late_quote_receive_is_not_causal(tmp_path):
    tape = lt.Tape(["NVDA"])
    tape.reset_stock(DAY, BOUNDS)
    tape.reset_option(DAY, BOUNDS)
    tape.set_watchlist(["NVDA"])
    tape.ocim01_dir = tmp_path
    trade_recv = NS + 20
    tape.quotes[SYM].append(([9.9, 10.1, NS - 50], trade_recv + 60))
    tape.record_ocim01_trades(
        [{
            "symbol": SYM, "premium": 1_515_000.0, "size": 1500, "time": NS,
            "price": 10.1, "codes": "", "exchange": "C", "trade_id": "late-q",
        }],
        received_at=trade_recv,
    )
    rec = tape.ocim01.values()[0]
    assert rec["quote_quality"] == "MISSING"
    assert rec["block_reason"] == "EARLY_QUOTE_LATE_RECEIVE"
    assert rec["bid"] is None


def test_cloud_recorder_ocim01_keeps_stream_quote_receive_time(monkeypatch, tmp_path):
    from scripts import option_side_recorder as rec

    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    monkeypatch.setenv("APCA_API_KEY_ID", "k")

    class Sess:
        def get(self, *a, **k):
            raise RuntimeError("offline")

    monkeypatch.setattr(rec.lm, "session", lambda: Sess())
    r = rec.Recorder(tmp_path / "sides.enc")
    quote_recv = NS - 10_000_000
    r.seen[SYM].append(([9.9, 10.1, NS - 40_000_000], quote_recv))
    r.cache.update(SYM, 9.9, 10.1, NS - 40_000_000, 3, 4)
    t = type("T", (), {"to_unix_nano": lambda self: NS})()
    r.handle([{"T": "t", "S": SYM, "p": 10.1, "s": 300, "t": t, "c": [], "x": "C", "i": "recv-1"}])
    r.pool.shutdown(wait=True)
    row = r.ocim01.values()[0]
    assert row["trade_id"] == "recv-1"
    assert row["execution_ts"] == NS
    assert row["quote_ts"] == NS - 40_000_000
    assert row["quote_received_at"] == quote_recv
    assert row["trade_received_at"] is not None
    assert row["received_at"] == row["trade_received_at"]
    assert row["quote_quality"] == "CAUSAL_OK"


def test_reconnect_delay_grows_and_stays_capped():
    from scripts import option_side_recorder as rec

    first = [rec.reconnect_delay(1) for _ in range(20)]
    later = [rec.reconnect_delay(6) for _ in range(20)]
    assert all(0.5 <= x <= 1.0 for x in first)
    assert all(15.0 <= x <= 30.0 for x in later)
    assert rec.reconnect_delay(20) <= 30.0


def test_stream_gap_log_roundtrip(monkeypatch, tmp_path):
    from scripts import option_side_recorder as rec

    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    r = rec.Recorder(tmp_path / "sides.enc")
    r.last_trade_execution_ts = NS
    r.last_trade_received_at = NS + 10
    r.open_stream_gap("WebSocketTimeoutException")
    r.open_stream_gap("ignored-second-open")
    assert r._open_gap["error_type"] == "WebSocketTimeoutException"
    r.close_stream_gap()
    assert r._open_gap is None
    assert len(r.gaps) == 1
    gap = r.gaps[0]
    assert gap["disconnected_at"] <= gap["reconnected_at"]
    assert gap["last_trade_execution_ts"] == NS
    assert gap["backfill"] == "sweep"
    assert "NVDA" not in str(gap)
    r.save()
    again = rec.Recorder(tmp_path / "sides.enc")
    assert again.gaps[0]["error_type"] == "WebSocketTimeoutException"
    assert again.gaps[0]["last_trade_received_at"] == NS + 10


def test_build_record_still_requires_receive_order_for_causal_ok():
    rec = build_record(
        source="t", symbol=SYM, price=10.1, size=10, execution_ts=NS, received_at=NS + 100,
        bid=9.9, ask=10.1, quote_ts=NS - 50, quote_received_at=NS + 80, trade_received_at=NS + 20,
    )
    assert rec["quote_quality"] == "MISSING"
