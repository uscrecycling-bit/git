"""Compact local recording: zstd sidecars, rotation, quote dedupe, companion capture."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.live_record_io import (  # noqa: E402
    MAX_FILE_BYTES,
    append_day_records,
    dedupe_consecutive_quotes,
    list_day_files,
    load_day_records,
    load_sidecar,
    wait_compress,
    write_day_records,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.ocim_v3.recording import RECORD_FIELDS, append_jsonl, build_record, load_jsonl  # noqa: E402

DAY = "2026-12-28"
NS = 1_798_473_600_000_000_123
SYM = "NVDA270115C00200000"


@pytest.fixture(autouse=True)
def _reset_record_clock():
    from quant_lab.live_record_io import override_now_et
    override_now_et(None)
    yield
    override_now_et(None)


def _full_record(i: int) -> dict:
    rec = build_record(
        source="synthetic",
        symbol=SYM,
        price=10.10,
        size=1500,
        execution_ts=NS + i * 1_000_000,
        received_at=NS + i * 1_000_000 + 40,
        condition="f",
        exchange="C",
        trade_id=f"t{i}",
        bid=9.90,
        ask=10.10,
        bid_size=12,
        ask_size=15,
        quote_ts=NS + i * 1_000_000 - 80_000_000,
        underlying="NVDA",
        underlying_price=138.42,
        iv=0.412,
        delta=0.51,
        gamma=0.02,
        vega=0.18,
        theta=-0.04,
        oi=4200,
        oi_asof="2026-12-27",
    )
    return rec


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0


def test_zstd_round_trip_keeps_every_direction_field(tmp_path):
    rec = _full_record(1)
    append_day_records(tmp_path, DAY, [rec])
    assert wait_compress()
    assert (tmp_path / DAY / "11.jsonl.zst").is_file()
    got = load_sidecar(tmp_path / f"{DAY}.jsonl")[0]
    for field in RECORD_FIELDS:
        assert field in got, field
    assert got["execution_ts"] == rec["execution_ts"]
    assert got["exchange"] == "C"
    assert got["condition"] == rec["condition"]
    assert got["bid"] == 9.90 and got["ask"] == 10.10
    assert got["quote_age_ms"] == rec["quote_age_ms"]
    assert got["underlying_price"] == 138.42
    assert got["iv"] == 0.412 and got["delta"] == 0.51 and got["oi"] == 4200


def test_no_zstd_fallback_never_touches_legacy_jsonl(tmp_path, monkeypatch):
    monkeypatch.setattr("quant_lab.live_record_io.zstd_available", lambda: False)
    legacy = tmp_path / f"{DAY}.jsonl"
    append_jsonl(legacy, [_full_record(1)])
    original = legacy.read_text(encoding="utf-8")
    append_day_records(tmp_path, DAY, [_full_record(2)])
    assert wait_compress()
    assert legacy.read_text(encoding="utf-8") == original
    gz = tmp_path / DAY / "11.jsonl.gz"
    assert gz.is_file()
    ids = [row["trade_id"] for row in load_sidecar(legacy)]
    assert ids == ["t1", "t2"]
    write_day_records(tmp_path, DAY, [_full_record(3)])
    assert legacy.read_text(encoding="utf-8") == original
    assert [row["trade_id"] for row in load_day_records(tmp_path, DAY)][-1] == "t3"


def test_window_update_installs_zstandard_into_window_venv():
    text = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    assert "function Install-WindowDeps" in text
    assert "zstandard>=0.23" in text
    assert "window-venv" in text
    req = (ROOT / "windows" / "window-requirements.txt").read_text(encoding="utf-8")
    assert "zstandard" in req
    setup = (ROOT / "windows" / "window-setup.ps1").read_text(encoding="utf-8")
    assert "zstandard" in setup


def test_legacy_jsonl_and_new_zst_are_both_read(tmp_path):
    old = _full_record(1)
    new = _full_record(2)
    append_jsonl(tmp_path / f"{DAY}.jsonl", [old])
    append_day_records(tmp_path, DAY, [new])
    assert wait_compress()
    rows = load_jsonl(tmp_path / f"{DAY}.jsonl")
    ids = [r["trade_id"] for r in rows]
    assert ids == ["t1", "t2"]


def test_truncated_zst_keeps_complete_frames(tmp_path):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from quant_lab.live_record_io import override_now_et

    et = ZoneInfo("America/New_York")
    override_now_et(datetime(2026, 12, 28, 10, 5, tzinfo=et))
    append_day_records(tmp_path, DAY, [_full_record(1)])
    override_now_et(datetime(2026, 12, 28, 11, 5, tzinfo=et))
    append_day_records(tmp_path, DAY, [_full_record(2)])
    override_now_et(datetime(2026, 12, 28, 12, 0, tzinfo=et))
    from quant_lab.live_record_io import sweep_finished_shards
    sweep_finished_shards(tmp_path)
    assert wait_compress()
    path = tmp_path / DAY / "11.jsonl.zst"
    blob = path.read_bytes()
    path.write_bytes(blob[:-7])
    rows = load_day_records(tmp_path, DAY)
    assert rows and rows[0]["trade_id"] == "t1"


def test_rotation_starts_a_new_part_before_100mb(tmp_path, monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from quant_lab.live_record_io import override_now_et

    monkeypatch.setattr("quant_lab.live_record_io.MAX_FILE_BYTES", 800)
    override_now_et(datetime(2026, 12, 28, 11, 10, tzinfo=ZoneInfo("America/New_York")))
    recs = [_full_record(i) for i in range(40)]
    append_day_records(tmp_path, DAY, recs[:10])
    # Force the first hour file over the tiny cap, then append again.
    first = tmp_path / DAY / "11.jsonl"
    first.write_bytes(first.read_bytes() + b"\x00" * 900)
    append_day_records(tmp_path, DAY, recs[10:12])
    names = {p.name for p in list_day_files(tmp_path, DAY)}
    assert any(n.startswith("11.part") and n.endswith(".jsonl") for n in names)
    assert MAX_FILE_BYTES == 100 * 1024 * 1024


def test_rewrite_and_legacy_dark_or_nbbo_path(tmp_path):
    rows = [{"symbol": SYM, "ns": NS, "price": 10.1, "size": 15, "bid": 9.9, "ask": 10.1}]
    write_day_records(tmp_path, DAY, rows)
    assert load_sidecar(tmp_path / f"{DAY}.jsonl") == rows


def test_consecutive_unchanged_quotes_are_dropped():
    events = [
        {"symbol": SYM, "bid": 9.9, "ask": 10.1, "bid_size": 1, "ask_size": 2, "quote_ts": 1},
        {"symbol": SYM, "bid": 9.9, "ask": 10.1, "bid_size": 1, "ask_size": 2, "quote_ts": 2},
        {"symbol": SYM, "bid": 9.8, "ask": 10.1, "bid_size": 1, "ask_size": 2, "quote_ts": 3},
    ]
    kept = dedupe_consecutive_quotes(events)
    assert len(kept) == 2
    assert kept[0]["quote_ts"] == 1 and kept[1]["bid"] == 9.8


def test_cloud_recorder_drops_small_single_prints_but_keeps_companions(monkeypatch, tmp_path):
    from scripts import option_side_recorder as rec

    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    monkeypatch.setenv("APCA_API_KEY_ID", "k")

    class Sess:
        def get(self, *a, **k):
            raise RuntimeError("offline")

    monkeypatch.setattr(rec.lm, "session", lambda: Sess())
    r = rec.Recorder(tmp_path / "sides.enc")
    r.cache.update(SYM, 9.9, 10.1, NS - 40_000_000, 3, 4)
    r.cache.update_pit(SYM, {"iv": 0.33, "delta": 0.4, "gamma": 0.01, "vega": 0.2, "theta": -0.03,
                             "underlying_price": 201.0, "greeks_asof": NS - 40_000_000})
    t = type("T", (), {"to_unix_nano": lambda self: NS})()
    r.handle([
        {"T": "q", "S": SYM, "bp": 9.9, "ap": 10.1, "bs": 3, "as": 4, "t": pd.Timestamp(NS - 40_000_000, tz="UTC")},
        {"T": "q", "S": SYM, "bp": 9.9, "ap": 10.1, "bs": 3, "as": 4, "t": pd.Timestamp(NS - 20_000_000, tz="UTC")},
        {"T": "t", "S": SYM, "p": 1.0, "s": 1, "t": t, "c": [], "x": "C", "i": "tiny-single"},
        {"T": "t", "S": SYM, "p": 1.0, "s": 10, "t": t, "c": ["f"], "x": "C", "i": "ml-small"},
        {"T": "t", "S": SYM, "p": 10.1, "s": 300, "t": t, "c": [], "x": "C", "i": "big"},
    ])
    r.pool.shutdown(wait=True)
    rows = {row["trade_id"]: row for row in r.ocim01.values()}
    assert "tiny-single" not in rows
    assert "ml-small" in rows and "big" in rows
    big = rows["big"]
    assert big["execution_ts"] == NS
    assert big["exchange"] == "C"
    assert big["bid"] == 9.9 and big["ask"] == 10.1
    assert big["quote_age_ms"] is not None
    assert big["underlying_price"] == 201.0
    assert big["iv"] == 0.33 and big["delta"] == 0.4
    assert len(r.quote_events) == 1
    assert r.coverage.get("quote_deduped", 0) >= 1
    src = (ROOT / "scripts" / "option_side_recorder.py").read_text(encoding="utf-8")
    assert "companion or True" not in src


def test_quote_windows_large_only_skips_small_legs():
    from quant_lab.ocim_v3.archive import quote_windows

    events = [{"symbol": SYM, "bid": 9.9, "ask": 10.1, "quote_ts": NS - 10, "received_at": NS - 10}]
    small = _full_record(1)
    small["premium"] = 1_000.0
    small["below_display_threshold"] = True
    big = _full_record(2)
    big["premium"] = 1_515_000.0
    big["below_display_threshold"] = False
    windowed = quote_windows(events, [small, big], large_only=True)
    assert windowed
    assert all(abs(int(ev["quote_ts"]) - int(big["execution_ts"])) <= 2_000_000_000 for ev in windowed)


def test_winsw_templates_have_no_secrets_or_host_or_tailscale():
    window = (ROOT / "windows" / "winsw" / "SQRCWindow.xml").read_text(encoding="utf-8")
    crypto = (ROOT / "windows" / "winsw" / "SQRCCrypto.xml").read_text(encoding="utf-8")
    wrapper = (ROOT / "windows" / "winsw-window.ps1").read_text(encoding="utf-8")
    install = (ROOT / "windows" / "winsw-install.ps1").read_text(encoding="utf-8")
    update = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8")
    for text in (window, crypto, wrapper, install, update):
        assert "APCA_API_SECRET_KEY=" not in text
        assert " --host" not in text and '"--host"' not in text
        lowered = text.lower()
        if "tailscaled" in lowered:
            assert "never" in lowered or "未改动" in text or "不" in text
    assert "<delayedAutoStart>true</delayedAutoStart>" in window
    assert 'delay="5 sec"' in window and 'delay="60 sec"' in window
    assert 'mode="roll-by-size"' in window
    assert "--port 8765" in wrapper
    assert "SQRCWindow" in update and "Start-Service" in update
    crypto_wrap = (ROOT / "windows" / "winsw-crypto.ps1").read_text(encoding="utf-8")
    assert "exit 0" in crypto_wrap
    assert "Start-Process" not in crypto_wrap
    assert "& $py" not in crypto_wrap


def test_synthetic_day_size_reduction(tmp_path):
    """Realistic OCIM-01 day: full records, repeated keys, zstd + quote dedupe."""
    n = 12_000
    records = [_full_record(i) for i in range(n)]
    raw_path = tmp_path / "raw.jsonl"
    raw_path.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records), encoding="utf-8")
    append_day_records(tmp_path / "zst", DAY, records)
    assert wait_compress()
    zst = tmp_path / "zst" / DAY / "11.jsonl.zst"
    raw_bytes = raw_path.stat().st_size
    zst_bytes = zst.stat().st_size
    loaded = load_day_records(tmp_path / "zst", DAY)
    assert len(loaded) == n
    assert loaded[0]["iv"] == 0.412 and loaded[-1]["oi"] == 4200
    ratio = zst_bytes / raw_bytes
    # JSON with repeated OCIM keys typically lands well under 25% with zstd.
    assert ratio < 0.25, (raw_bytes, zst_bytes, ratio)
    quotes = []
    for i in range(8_000):
        bid = 9.9 if i % 5 else 9.8
        quotes.append({"symbol": SYM, "bid": bid, "ask": 10.1, "bid_size": 3, "ask_size": 4, "quote_ts": NS + i})
    deduped = dedupe_consecutive_quotes(quotes)
    print(
        f"synthetic_day records={n} jsonl={raw_bytes} zst={zst_bytes} "
        f"ratio={ratio:.3f} quotes={len(quotes)} deduped={len(deduped)}"
    )
    assert len(deduped) < len(quotes)
    (tmp_path / "size_report.txt").write_text(
        f"jsonl_bytes={raw_bytes}\nzst_bytes={zst_bytes}\nratio={ratio:.4f}\n"
        f"quotes_in={len(quotes)}\nquotes_kept={len(deduped)}\n",
        encoding="utf-8",
    )
