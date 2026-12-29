"""KP1 standalone recorder: layout, quotes, direction '?', no UI imports."""
from __future__ import annotations

import ast
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.kp1_io import count_stream_lines, iter_stream_records, override_now_et, quarantine_torn_tail
from quant_lab.kp1_quotes import QuoteCache
from quant_lab.kp1_recorder import FORBIDDEN_IMPORTS, Kp1Recorder
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT
import pytest

ET = ZoneInfo("America/New_York")
DAY_NS = int(datetime(2026, 12, 29, 10, 15, tzinfo=ET).timestamp() * 1_000_000_000)
SYMBOL = "SPY270115C00600000"


@pytest.fixture(autouse=True)
def _clock():
    override_now_et(datetime(2026, 12, 29, 10, 30, tzinfo=ET))
    yield
    override_now_et(None)


def _trade(i: int, **extra) -> dict:
    row = {
        "kind": "trade",
        "symbol": SYMBOL,
        "price": 10.05,
        "size": 20,
        "execution_ts": DAY_NS + i * 1_000_000,
        "exchange": "A",
        "trade_id": f"t{i}",
        "source": "synthetic",
        "received_at": DAY_NS + i * 1_000_000 + 1000,
    }
    row.update(extra)
    return row


def _quote(i: int = 0, **extra) -> dict:
    row = {
        "kind": "quote",
        "symbol": SYMBOL,
        "bid": 10.00,
        "ask": 10.10,
        "bid_size": 5,
        "ask_size": 6,
        "quote_ts": DAY_NS - 50_000_000 + i,
        "received_at": DAY_NS - 40_000_000,
        "quote_source": "ws",
    }
    row.update(extra)
    return row


def test_cached_session_date_matches_recording():
    from quant_lab.kp1_recorder import _ORIG_SESSION_DATE, _cached_session_date
    from datetime import datetime
    for day in ("2026-03-08", "2026-11-01", "2026-12-29"):
        for hhmm in ("00:00:00", "12:00:00", "23:59:59"):
            ns = int(datetime.fromisoformat(f"{day}T{hhmm}").replace(tzinfo=ET).timestamp() * 1_000_000_000)
            for delta in (0, 123456789):
                assert _cached_session_date(ns + delta) == _ORIG_SESSION_DATE(ns + delta)


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_kp1_modules_do_not_import_ui():
    files = [
        ROOT / "quant_lab" / "kp1_io.py",
        ROOT / "quant_lab" / "kp1_quotes.py",
        ROOT / "quant_lab" / "kp1_recorder.py",
        ROOT / "scripts" / "kp1_recorder.py",
    ]
    banned = ("live_window", "live_flow_view", "live_tape")
    files.append(ROOT / "quant_lab" / "kp1_guard.py")
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for name in names:
                assert not any(b in name for b in banned), (path, name)
    for name in FORBIDDEN_IMPORTS:
        assert name not in sys.modules or name.startswith("quant_lab.kp1")


def test_hourly_layout_and_one_trade_per_line(tmp_path):
    rec = Kp1Recorder(tmp_path, quiesce_s=60, fsync_every=1)
    rec.on_quote(_quote())
    rec.on_trade(_trade(1))
    rec.flush()
    rec.close()
    day_dir = tmp_path / "ocim01" / "2026-12-29"
    hour_file = day_dir / "10.jsonl"
    assert hour_file.is_file()
    lines = [ln for ln in hour_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["event_key"]
    assert row["schema"] == "sqrc-ocim-01-v1"
    assert row["production_weight"] == 0.0
    quotes = list(iter_stream_records(tmp_path, "nbbo_quotes", "2026-12-29"))
    assert len(quotes) == 1
    assert quotes[0]["event_key"].startswith(SYMBOL)


def test_missing_quote_writes_question_mark_without_waiting(tmp_path):
    rec = Kp1Recorder(tmp_path, quiesce_s=60, fsync_every=1)
    got = rec.on_trade(_trade(2))
    rec.flush()
    rec.close()
    assert got is not None
    assert got["side"] == "unk"
    assert got["bid"] is None
    assert got["quote_source"] == "none"
    assert count_stream_lines(tmp_path, "ocim01") == 1


def test_causal_quote_sets_existing_direction_labels(tmp_path):
    rec = Kp1Recorder(tmp_path, quiesce_s=60, fsync_every=1)
    rec.on_quote(_quote())
    buy = rec.on_trade(_trade(3, price=10.10))
    rec.flush()
    rec.close()
    assert buy["side"] in {"bull", "bear", "mid", "unk"}
    assert buy["side"] != "unk"
    assert buy["quote_quality"] == "CAUSAL_OK"


def test_dedupe_by_event_key(tmp_path):
    rec = Kp1Recorder(tmp_path, quiesce_s=60, fsync_every=1)
    rec.on_trade(_trade(4))
    rec.on_trade(_trade(4))
    rec.flush()
    rec.close()
    assert count_stream_lines(tmp_path, "ocim01") == 1


def test_quote_cache_hard_cap_evicts_oldest():
    cache = QuoteCache(cap=3)
    for i in range(5):
        cache.put({
            "symbol": f"S{i}",
            "bid": 1.0,
            "ask": 1.1,
            "quote_ts": 1000 + i,
        })
    assert len(cache) == 3
    assert cache.causal("S0", 2000) is None
    assert cache.causal("S4", 2000) is not None
    assert cache.evicted == 2


def test_dark_print_appends_hourly_and_unknown_side(tmp_path):
    rec = Kp1Recorder(tmp_path, quiesce_s=60, fsync_every=1)
    ns = DAY_NS
    got = rec.on_dark({
        "ticker": "SPY",
        "price": 500.0,
        "size": 3000,
        "ns": ns,
        "exchange": "D",
        "trade_id": "d1",
    })
    rec.flush()
    rec.close()
    assert got is not None
    assert got["side"] == "unk"
    path = tmp_path / "dark" / "2026-12-29" / "10.jsonl"
    assert path.is_file()
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert row["ticker"] == "SPY"
    assert row["money"] == 1_500_000.0


def test_kp1_row_matches_existing_builder_and_direction(tmp_path):
    from quant_lab.ocim_v3.recording import build_record
    from quant_lab.option_flow import BIG
    from quant_lab.option_sides import direction

    rec = Kp1Recorder(tmp_path, quiesce_s=60, fsync_every=1)
    quote = _quote()
    trade = _trade(7, price=10.10, source="live_8765")
    rec.on_quote(quote)
    got = rec.on_trade(trade)
    rec.flush()
    rec.close()
    expected = build_record(
        source="live_8765",
        symbol=trade["symbol"],
        price=trade["price"],
        size=trade["size"],
        execution_ts=trade["execution_ts"],
        received_at=trade["received_at"],
        exchange=trade["exchange"],
        trade_id=trade["trade_id"],
        bid=quote["bid"],
        ask=quote["ask"],
        bid_size=quote["bid_size"],
        ask_size=quote["ask_size"],
        quote_ts=quote["quote_ts"],
        quote_received_at=quote["received_at"],
        trade_received_at=trade["received_at"],
        display_min=BIG,
    )
    expected["side"] = direction(
        "C", trade["price"], trade["execution_ts"],
        [quote["bid"], quote["ask"], quote["quote_ts"]],
        quote_received_at=quote["received_at"],
        trade_received_at=trade["received_at"],
    )
    expected["quote_source"] = "ws"
    expected["quote_lag_ms"] = int(round((quote["quote_ts"] - trade["execution_ts"]) / 1_000_000.0))
    expected["production_weight"] = 0.0
    for key, value in expected.items():
        assert got[key] == value, key
    assert got["event_key"] == expected["event_key"]
    assert got["side"] == expected["side"]


def test_opra_guard_refuses_when_old_window_port_is_held(tmp_path):
    import socket
    from quant_lab.kp1_guard import acquire_opra_lock, old_recorder_holds_opra

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 8765))
    sock.listen(1)
    try:
        assert old_recorder_holds_opra(tmp_path) == "old_window_port_8765"
        try:
            acquire_opra_lock(tmp_path)
            raised = False
        except RuntimeError:
            raised = True
        assert raised
    finally:
        sock.close()


def test_torn_tail_does_not_drop_valid_lines(tmp_path):
    path = tmp_path / "10.jsonl"
    path.write_bytes(b'{"event_key":"a","n":1}\n{"event_key":"b","n":2}\n{"event_key":"c"')
    got = quarantine_torn_tail(path)
    assert got["kept"] == 2
    assert got["quarantined"] is True
    text = path.read_text(encoding="utf-8")
    assert text == '{"event_key":"a","n":1}\n{"event_key":"b","n":2}\n'
    bad = path.with_name(path.name + ".bad")
    assert bad.is_file()
    assert b'"c"' in bad.read_bytes()
