from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab.ocim_v3.archive import append_quote_shard, matches_from_trades
from quant_lab.ocim_v3.quote_capture import EncryptedQuoteJournal, iter_frames, raw_quote_event


def _seal(data: bytes) -> bytes:
    return b"test:" + data


def _unseal(data: bytes) -> bytes:
    assert data.startswith(b"test:")
    return data[5:]


def test_quote_event_preserves_raw_and_marks_quote_quality():
    msg = {"T": "q", "S": "AAPL270115C00200000", "t": "2026-12-28T15:00:00.000000001Z",
           "bx": "C", "bp": 3.2, "bs": 7, "ax": "N", "ap": 3.3, "as": 4, "c": "A"}
    event = raw_quote_event(msg, 1798470000000000000, 2)
    assert event["symbol"] == msg["S"]
    assert event["bid_exchange"] == "C" and event["ask_exchange"] == "N"
    assert event["event_ts_ns"] == 1798470000000000001
    assert event["receive_ts_ns"] == 1798470000000000000
    assert event["raw"] == msg
    assert event["validity"] == "VALID"


def test_quote_event_does_not_collapse_same_millisecond_prints():
    base = {"T": "q", "S": "AAPL270115C00200000", "t": "2026-12-28T15:00:00Z", "bp": 3.2, "bs": 5,
            "ap": 3.3, "as": 5}
    one = raw_quote_event(base, 1_000, 0)
    two = raw_quote_event(base, 1_001, 1)
    assert one["event_ts_ns"] == two["event_ts_ns"]
    assert one["event_id"] != two["event_id"]


def test_locked_crossed_and_missing_quotes_are_explicit():
    symbol = "AAPL270115C00200000"
    locked = raw_quote_event({"T": "q", "S": symbol, "t": "2026-12-28T15:00:00Z", "bp": 3, "ap": 3}, 1, 0)
    crossed = raw_quote_event({"T": "q", "S": symbol, "t": "2026-12-28T15:00:00Z", "bp": 4, "ap": 3}, 2, 1)
    missing = raw_quote_event({"T": "q", "S": symbol, "t": "2026-12-28T15:00:00Z", "bp": None}, 3, 2)
    assert "locked" in locked["missing_reason"]
    assert "crossed" in crossed["missing_reason"]
    assert "ask_missing" in missing["missing_reason"]


def test_encrypted_journal_is_append_only_idempotent_and_restartable(tmp_path):
    path = tmp_path / "quotes.enc"
    journal = EncryptedQuoteJournal(path, _seal, _unseal, batch_size=2)
    first = {"event_id": "a", "raw": {"T": "q"}}
    same = {"event_id": "a", "raw": {"T": "q"}}
    journal.append(first)
    journal.append(same)  # repeated source events remain visible, never value-deduped
    journal.flush()
    size_after_first_frame = path.stat().st_size
    journal = EncryptedQuoteJournal(path, _seal, _unseal, batch_size=1)
    journal.append({"event_id": "b"})
    journal.flush()
    rows = journal.read_all()
    assert [row["event_id"] for row in rows] == ["a", "a", "b"]
    assert path.stat().st_size > size_after_first_frame


def test_incomplete_tail_is_truncated_and_complete_frames_survive(tmp_path):
    path = tmp_path / "quotes.enc"
    journal = EncryptedQuoteJournal(path, _seal, _unseal, batch_size=1)
    journal.append({"event_id": "kept"})
    journal.flush()
    valid_size = path.stat().st_size
    path.write_bytes(path.read_bytes() + struct.pack(">I", 64) + b"partial")
    recovered = EncryptedQuoteJournal(path, _seal, _unseal, batch_size=1)
    assert path.stat().st_size == valid_size
    assert recovered.read_all() == [{"event_id": "kept"}]


def test_reader_rejects_corrupt_complete_frame():
    try:
        iter_frames(struct.pack(">I", 5) + b"oops!", _unseal)
    except AssertionError:
        pass
    else:
        raise AssertionError("corrupt encrypted frame must not be silently accepted")

def test_match_uses_only_pretrade_quote_received_before_trade():
    trade = {"event_key": "trade-1", "symbol": "AAPL270115C00200000", "execution_ts": 10_000_000_000,
             "received_at": 10_000_000_100, "price": 3.25}
    quotes = [
        {"event_id": "good-pre", "symbol": trade["symbol"], "event_ts_ns": 9_900_000_000,
         "receive_ts_ns": 9_950_000_000, "bid_price": 3.2, "ask_price": 3.3},
        {"event_id": "late-pre", "symbol": trade["symbol"], "event_ts_ns": 9_990_000_000,
         "receive_ts_ns": 10_000_000_101, "bid_price": 3.24, "ask_price": 3.26},
        {"event_id": "post", "symbol": trade["symbol"], "event_ts_ns": 10_100_000_000,
         "receive_ts_ns": 10_100_000_050, "bid_price": 3.25, "ask_price": 3.35},
    ]
    result = matches_from_trades([trade], quotes)[0]
    assert result["prev_valid_quote_id"] == "good-pre"
    assert result["first_post_quote_id"] == "post"
    assert abs(result["relative_fill_position"] - 0.5) < 1e-9
    assert result["post_trade_diagnostic_only"] is True


def test_raw_quote_shards_are_immutable_and_idempotent(tmp_path):
    events = [{"event_id": "q1", "symbol": "AAPL270115C00200000", "event_ts_ns": 1}]
    first = append_quote_shard(tmp_path, "2026-12-28", events)
    shard_path = tmp_path / "option_ocim_quotes_raw" / "2026-12-28" / first["quote_shard"]["path"]
    before = shard_path.read_bytes()
    again = append_quote_shard(tmp_path, "2026-12-28", events)
    assert again["quote_shard"] == first["quote_shard"]
    assert again["quote_shard_count"] == 1
    assert shard_path.read_bytes() == before
    second = append_quote_shard(tmp_path, "2026-12-28", events + [{"event_id": "q2"}])
    assert second["quote_shard_count"] == 2
    assert shard_path.exists()



def test_recorder_journals_all_quote_messages_before_validity_filter(tmp_path, monkeypatch):
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-only-recorder-secret")
    import option_side_recorder as recorder

    instance = recorder.Recorder(tmp_path / "sides.enc")
    symbol = "AAPL270115C00200000"
    instance.handle([
        {"T": "q", "S": symbol, "t": "2026-12-28T15:00:00Z", "bx": "C", "bp": 3.2, "bs": 7, "ax": "N", "ap": 3.3, "as": 4, "c": "A"},
        {"T": "q", "S": symbol, "t": "2026-12-28T15:00:01Z", "bp": 3.3, "ap": 3.3},
        {"T": "q", "S": symbol, "t": "2026-12-28T15:00:02Z", "bp": None},
    ])
    instance.save()
    saved = instance.quote_journal.read_all()
    assert len(saved) == 3
    assert saved[0]["raw"]["c"] == "A" and saved[0]["bid_exchange"] == "C"
    assert saved[1]["validity"] == "INVALID" and "locked" in saved[1]["missing_reason"]
    assert saved[2]["validity"] == "INVALID" and "ask_missing" in saved[2]["missing_reason"]
    assert instance.coverage["raw_quote_events"] == 3
    assert instance.coverage["invalid_raw_quotes"] == 2


def test_quote_journal_append_does_not_write_on_receiver_path(tmp_path):
    path = tmp_path / "quotes.enc"
    journal = EncryptedQuoteJournal(path, _seal, _unseal, batch_size=1)
    journal.append({"event_id": "queued"})
    assert not path.exists()
    assert journal.flush() == 1
    assert journal.read_all() == [{"event_id": "queued"}]

def test_quote_journal_requeues_events_when_frame_sealing_fails(tmp_path):
    path = tmp_path / "quotes.enc"
    calls = 0

    def flaky_seal(data: bytes) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("transient encryption failure")
        return _seal(data)

    journal = EncryptedQuoteJournal(path, flaky_seal, _unseal, batch_size=1)
    journal.append({"event_id": "first"})
    journal.append({"event_id": "second"})
    try:
        journal.flush()
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected transient seal failure")
    assert len(journal.pending) == 2

    journal.seal = _seal
    assert journal.flush() == 2
    assert [row["event_id"] for row in journal.read_all()] == ["first", "second"]
