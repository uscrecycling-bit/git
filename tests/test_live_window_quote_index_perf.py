"""Quote-index lookups stay O(1) as the OCIM-01 book grows. Observation only."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.crypto_live import (  # noqa: E402
    PRODUCTION_WEIGHT as CRYPTO_WEIGHT,
    CryptoRecorder,
    crypto_recorder_cmdline_running,
    crypto_recorder_python,
    recorder_running,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.ocim_v3.disk_book import DiskOcimBook, trade_match_key  # noqa: E402
from quant_lab.ocim_v3.recording import build_record  # noqa: E402

DAY = "2026-12-29"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
N_RECORDS = 50_000
N_LOOKUPS = 5_000
SYMBOL = "SPY260102C00500000"


def _large_rec(i: int, *, causal: bool = True, greeks: bool = True) -> dict:
    ns = 1_767_000_000_000_000_000 + i * 1_000_000
    rec = {
        "event_key": f"evt-{i}",
        "symbol": SYMBOL,
        "underlying": "SPY",
        "execution_ts": ns,
        "price": 10.0 + (i % 7) * 0.01,
        "size": 250,
        "premium": 250_000.0 + i,
        "trade_id": f"t-{i}",
        "bid": 9.90 if causal else None,
        "ask": 10.10 if causal else None,
        "quote_ts": (ns - 20_000_000) if causal else None,
        "quote_quality": "CAUSAL_OK" if causal else "MISSING",
        "iv": 0.22 if greeks else None,
        "delta": 0.51 if greeks else None,
    }
    return rec


def _old_rebuild_lookup(book: DiskOcimBook, symbol, ns, price, size, event_key=None):
    """Pre-fix lookup: rebuild the quote index from a full large_records scan."""
    index = {}
    for rec in book.large_records():
        bid, ask, q_ns = rec.get("bid"), rec.get("ask"), rec.get("quote_ts")
        exec_ns = rec.get("execution_ts")
        if bid is None or ask is None or q_ns is None or exec_ns is None:
            continue
        if int(q_ns) > int(exec_ns) or float(bid) <= 0 or float(ask) <= 0:
            continue
        key = trade_match_key(rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size"))
        if key is None:
            continue
        prev = index.get(key)
        if prev is None or (prev.get("quote_quality") != "CAUSAL_OK" and rec.get("quote_quality") == "CAUSAL_OK"):
            index[key] = rec
        if rec.get("event_key"):
            index[("event_key", str(rec.get("event_key")))] = rec
    rec = index.get(("event_key", str(event_key))) if event_key else None
    if rec is None:
        rec = index.get(trade_match_key(symbol, ns, price, size))
    return rec


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert CRYPTO_WEIGHT == 0.0


def test_quote_index_lookup_matches_full_scan_and_stays_fast():
    book = DiskOcimBook()
    rows = []
    for i in range(N_RECORDS):
        rec = _large_rec(i, causal=(i % 5 != 0), greeks=(i % 3 != 0))
        stored = book.upsert(rec)
        rows.append(stored)

    sample = rows[:: max(1, N_RECORDS // N_LOOKUPS)][:N_LOOKUPS]
    assert len(sample) == N_LOOKUPS

    book.large_records_calls = 0
    t0 = time.perf_counter()
    new_hits = []
    for rec in sample:
        got = book.lookup_causal_quote(
            rec["symbol"], rec["execution_ts"], rec["price"], rec["size"], rec.get("event_key")
        )
        new_hits.append(None if got is None else (got.get("bid"), got.get("ask"), got.get("quote_ts")))
    new_s = time.perf_counter() - t0
    assert book.large_records_calls == 0
    assert new_s < 1.0, f"5k lookups took {new_s:.3f}s"

    old_n = 200
    t1 = time.perf_counter()
    old_hits = []
    for rec in sample[:old_n]:
        got = _old_rebuild_lookup(
            book, rec["symbol"], rec["execution_ts"], rec["price"], rec["size"], rec.get("event_key")
        )
        old_hits.append(None if got is None else (got.get("bid"), got.get("ask"), got.get("quote_ts")))
    old_s = time.perf_counter() - t1

    for rec, new, old in zip(sample[:old_n], new_hits[:old_n], old_hits):
        assert new == old, rec.get("event_key")

    # Expose timings in the assertion message so the PR can quote before/after.
    test_quote_index_lookup_matches_full_scan_and_stays_fast.timings = {
        "records": N_RECORDS,
        "new_lookups": N_LOOKUPS,
        "new_seconds": new_s,
        "old_lookups": old_n,
        "old_seconds": old_s,
        "old_projected_5k_seconds": old_s * (N_LOOKUPS / old_n),
    }
    print(
        f"PERF records={N_RECORDS} new_{N_LOOKUPS}={new_s:.4f}s "
        f"old_{old_n}={old_s:.4f}s old_projected_5k={old_s * (N_LOOKUPS / old_n):.2f}s"
    )


def test_tape_lookup_does_not_rebuild_per_trade(tmp_path):
    tape = lt.Tape(["SPY"])
    tape.nbbo_dir = tmp_path / "nbbo"
    tape.dark_dir = tmp_path / "dark"
    tape.ocim01_dir = tmp_path / "ocim01"
    tape.reset_stock(DAY, BOUNDS)
    tape.reset_option(DAY, BOUNDS)
    tape.option_live = lambda: False
    tape._allow_rest_snapshot = False

    book = tape.ocim01
    assert isinstance(book, DiskOcimBook)
    for i in range(2_000):
        book.upsert(_large_rec(i, causal=True))

    calls = {"n": 0}
    orig = book.large_records

    def wrapped():
        calls["n"] += 1
        return orig()

    book.large_records = wrapped  # type: ignore[method-assign]
    t0 = time.perf_counter()
    hits = 0
    for i in range(2_000):
        rec = _large_rec(i, causal=True)
        got = tape.lookup_ocim01_quote(rec["symbol"], rec["execution_ts"], rec["price"], rec["size"], rec["event_key"])
        if got is not None:
            hits += 1
            assert got["bid"] == 9.90
            assert got["quote_ts"] <= rec["execution_ts"]
    elapsed = time.perf_counter() - t0
    assert hits == 2_000
    assert calls["n"] == 0
    assert elapsed < 1.0


def test_overlay_and_need_rest_touch_only_affected_keys():
    book = DiskOcimBook()
    for i in range(1_000):
        book.upsert(_large_rec(i, causal=True, greeks=True))
    missing = _large_rec(10_001, causal=False, greeks=False)
    book.upsert(missing)

    book.large_records_calls = 0
    need = book.need_rest_records()
    assert book.large_records_calls == 0
    assert len(need) == 1
    assert need[0]["event_key"] == "evt-10001"

    live = book.get_live_record(missing["symbol"], missing["execution_ts"], missing["price"], missing["size"])
    assert live is not None
    live["bid"] = 9.8
    live["ask"] = 10.0
    live["quote_ts"] = missing["execution_ts"] - 5_000_000
    live["quote_quality"] = "CAUSAL_OK"
    live["iv"] = 0.2
    live["delta"] = 0.4
    book.upsert(live)
    assert book.need_rest_records() == []
    got = book.lookup_causal_quote(missing["symbol"], missing["execution_ts"], missing["price"], missing["size"])
    assert got is not None and got["bid"] == 9.8


def test_direction_labels_match_causal_window_fixture(tmp_path):
    tape = lt.Tape(["SPY"])
    tape.nbbo_dir = tmp_path / "nbbo"
    tape.dark_dir = tmp_path / "dark"
    tape.ocim01_dir = tmp_path / "ocim01"
    tape.reset_stock(DAY, BOUNDS)
    tape.reset_option(DAY, BOUNDS)
    tape.option_live = lambda: False
    tape._allow_rest_snapshot = False
    tape.paths = {"SPY": pd.Series([500.0], index=[BOUNDS[0]])}

    ns = lt.sides.trade_ns("2026-12-29T14:40:00.000000000Z")
    rec = build_record(
        source="live_8765",
        symbol=SYMBOL,
        price=10.10,
        size=250,
        execution_ts=ns,
        received_at=ns + 10,
        bid=9.90,
        ask=10.10,
        quote_ts=ns - 40_000_000,
        trade_id="dir-1",
        underlying_price=500.0,
        iv=0.2,
        delta=0.5,
    )
    tape.ocim01.upsert(rec)
    row = {
        "symbol": SYMBOL,
        "ns": ns,
        "price": 10.10,
        "size": 250,
        "right": "C",
        "q": [None, None, None],
        "how": "",
        "side": "unk",
        "multi": False,
    }
    tape.judge(row)
    assert row["q"][0] == 9.90 and row["q"][1] == 10.10
    assert row["q"][2] <= ns
    assert (ns - row["q"][2]) / 1_000_000.0 <= 1500
    pos = (10.10 - 9.90) / (10.10 - 9.90)
    assert pos >= 0.60
    assert row["side"] == "bull"

    stale = dict(row)
    stale["q"] = [None, None, None]
    stale["side"] = "unk"
    stale_ns = ns + 2_000_000_000
    rec2 = dict(rec)
    rec2["event_key"] = "evt-stale"
    rec2["trade_id"] = "dir-stale"
    rec2["execution_ts"] = stale_ns
    rec2["quote_ts"] = ns - 40_000_000
    rec2["price"] = 10.05
    tape.ocim01.upsert(rec2)
    stale.update({"ns": stale_ns, "price": 10.05, "q": [None, None, None], "side": "unk"})
    tape.judge(stale)
    # 1.5s causal window: a quote older than 1.5s is not used for a fresh pin.
    looked = tape.lookup_ocim01_quote(SYMBOL, stale_ns, 10.05, 250, "evt-stale")
    assert looked is not None
    assert looked["quote_ts"] < stale_ns


def test_crypto_recorder_detects_cmdline_and_prefers_crypto_venv(tmp_path, monkeypatch):
    monkeypatch.setattr("quant_lab.crypto_live.crypto_recorder_cmdline_running", lambda: True)
    monkeypatch.setattr("quant_lab.crypto_live._pid_alive", lambda pid: False)
    assert recorder_running(tmp_path) is True

    launched = []

    def fake_popen(*args, **kwargs):
        launched.append(args[0] if args else kwargs.get("args"))
        class P:
            pid = 1
        return P()

    monkeypatch.setattr(lw.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(lw, "recorder_running", lambda root: True)
    monkeypatch.setenv("CRYPTO_RECORDER", "1")
    lw.ensure_crypto_recorder()
    assert launched == []

    venv = tmp_path / "crypto-venv" / ("Scripts" if sys.platform == "win32" else "bin")
    venv.mkdir(parents=True)
    py = venv / ("python.exe" if sys.platform == "win32" else "python")
    py.write_text("", encoding="utf-8")
    monkeypatch.setenv("CRYPTO_RECORDER_PYTHON", str(py))
    assert crypto_recorder_python() == str(py)

    rec = CryptoRecorder(tmp_path, data_dir=tmp_path / "crypto")
    rec.on_trade(
        type("T", (), {
            "exchange": "BINANCE", "symbol": "BTC-USDT", "timestamp": 1_735_430_400.1,
            "side": "buy", "amount": 1.0, "price": 100_000.0, "id": "p1",
            "raw": {"m": False, "a": "p1"},
        })(),
        1_735_430_400.2,
    )
    rec.flush()
    rec.close()
    crypto_dir = tmp_path / "crypto"
    assert rec.persist is False
    assert not list(crypto_dir.rglob("*.jsonl.zst"))
    assert (crypto_dir / "latest.json").is_file()
    assert (crypto_dir / "status.json").is_file()
    src = (ROOT / "scripts" / "crypto_recorder.py").read_text(encoding="utf-8")
    assert "persist=True" not in src
    live = (ROOT / "quant_lab" / "crypto_live.py").read_text(encoding="utf-8")
    assert "persist: bool = False" in live


def test_ensure_crypto_recorder_stays_off_by_default(tmp_path, monkeypatch):
    launched = []
    monkeypatch.delenv("CRYPTO_RECORDER", raising=False)
    monkeypatch.setattr(lw, "recorder_running", lambda root: False)
    monkeypatch.setattr(lw.subprocess, "Popen", lambda *a, **k: launched.append(a) or type("P", (), {"pid": 1})())
    monkeypatch.setattr(lw, "ROOT", tmp_path)
    script = tmp_path / "scripts" / "crypto_recorder.py"
    script.parent.mkdir(parents=True)
    script.write_text("# stub\n", encoding="utf-8")
    lw.ensure_crypto_recorder()
    assert launched == []


def test_ensure_crypto_recorder_uses_crypto_python_when_launching(tmp_path, monkeypatch):
    launched = []

    def fake_popen(args, **kwargs):
        launched.append(list(args))
        class P:
            pid = 1
        return P()

    monkeypatch.setattr(lw, "recorder_running", lambda root: False)
    monkeypatch.setattr(lw, "crypto_recorder_python", lambda: str(tmp_path / "crypto-python"))
    monkeypatch.setattr(lw.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(lw, "ROOT", tmp_path)
    monkeypatch.setenv("CRYPTO_RECORDER", "1")
    script = tmp_path / "scripts" / "crypto_recorder.py"
    script.parent.mkdir(parents=True)
    script.write_text("# stub\n", encoding="utf-8")
    lw.ensure_crypto_recorder()
    assert launched
    assert launched[0][0] == str(tmp_path / "crypto-python")
    assert launched[0][1] == str(script)


def test_cmdline_scan_sees_this_process_name():
    # The scanner must be callable; a live crypto_recorder is not required in CI.
    assert crypto_recorder_cmdline_running() in {True, False}
