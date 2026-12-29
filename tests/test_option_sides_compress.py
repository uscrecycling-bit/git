"""sides.enc gzip-then-encrypt: round-trip, legacy uncompressed snapshots, corrupt tails."""
from __future__ import annotations

import gzip
import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import pytest

from quant_lab import option_sides as sd
from quant_lab.ocim_v3.recording import RECORD_FIELDS

needs_openssl = pytest.mark.skipif(shutil.which("openssl") is None, reason="sides.enc 用 openssl 加解密")


def _ocim_row(i: int) -> dict:
    ns = 1_735_689_600_123_456_789 + i
    row = {name: None for name in RECORD_FIELDS}
    row.update({
        "schema": "sqrc-ocim-01-v1",
        "source": "alpaca",
        "underlying": "NVDA",
        "root": "NVDA",
        "expiry": "2027-01-15",
        "strike": 140.0,
        "right": "C",
        "multiplier": 100.0,
        "exchange": "X",
        "trade_id": f"t{i}",
        "native_complex_id": None,
        "native_complex_id_available": False,
        "condition": "I",
        "condition_flags": {"multi_leg": True, "sweep": False},
        "size": 200 + i,
        "price": 12.35,
        "execution_ts": ns,
        "report_ts": ns + 12,
        "received_at": ns + 40,
        "decision_time": ns + 40,
        "available_at": ns + 40,
        "record_status": "final",
        "is_cancel": False,
        "is_correction": False,
        "is_duplicate": False,
        "is_late_report": False,
        "event_key": f"id|alpaca|NVDA270115C00140000|t{i}",
        "occurrence_index": 0,
        "sequence": i,
        "quote_ts": ns - 80_000_000,
        "quote_received_at": ns - 70_000_000,
        "trade_received_at": ns + 40,
        "bid": 12.30,
        "ask": 12.40,
        "bid_size": 18,
        "ask_size": 22,
        "quote_age_ms": 80.0,
        "quote_quality": "CAUSAL_OK",
        "post_trade_quote": None,
        "ewma_quote": None,
        "settlement": "PM",
        "adjusted_deliverable": False,
        "session_date": "2026-12-28",
        "underlying_price": 138.42,
        "iv": 0.412,
        "delta": 0.51,
        "gamma": 0.02,
        "vega": 0.18,
        "theta": -0.07,
        "oi": 4200,
        "oi_asof": "2026-12-27",
        "oi_available_at": ns,
        "structure_confidence": 0.8,
        "aggressor_confidence": 0.7,
        "position_confidence": 0.4,
        "block_reason": None,
        "residual": None,
        "data_quality": [],
        "symbol": "NVDA270115C00140000",
        "premium": 247000.0,
        "below_display_threshold": False,
        "production_weight": 0.0,
        "companion_legs": [{"symbol": "NVDA270115C00145000", "size": 200, "price": 10.1}],
    })
    return row


def _payload(n: int = 400) -> dict:
    rows = [_ocim_row(i) for i in range(n)]
    key = sd.key("NVDA270115C00140000", rows[0]["execution_ts"], 12.35, 200)
    return {
        "quotes": {key: [12.30, 12.40, rows[0]["quote_ts"]]},
        "spans": [["09:30:00", "10:00:00"]],
        "market": ["NVDA270115C00140000"],
        "meta": {key: {"quote_source": "live", "quote_lag_ms": 80, "quote_age_ms": 80.0,
                       "prev_oi": 4200, "cum_vol": 5100, "codes": "I"}},
        "cum_vol": {"NVDA270115C00140000": 5100},
        "codes": {key: "I"},
        "prev_oi": {"NVDA270115C00140000": 4200},
        "prev_oi_day": "2026-12-27",
        "ocim01": rows,
        "quote_events": [{"symbol": "NVDA270115C00140000", "quote_ts": rows[0]["quote_ts"],
                          "bid": 12.30, "ask": 12.40, "received_at": rows[0]["quote_received_at"]}],
        "coverage": {"seen": n, "ocim_recorded": n},
    }


def _legacy_seal(state: dict) -> bytes:
    """2026-12-28 及以前：未压缩 JSON 直接 openssl enc。"""
    return sd._openssl(json.dumps(state).encode(), "-salt")


@needs_openssl
def test_round_trip_gzip_encrypt_preserves_ocim01_bytes(monkeypatch):
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    state = _payload()
    raw = json.dumps(state).encode()
    blob = sd.seal(state)
    assert b"NVDA" not in blob and b"quote_age_ms" not in blob
    plain = sd._openssl(blob, "-d")
    assert plain.startswith(sd.GZIP_MAGIC)
    restored = gzip.decompress(plain)
    assert restored == raw
    got = sd.unseal(blob)
    assert got == state
    assert got["ocim01"][0]["execution_ts"] == state["ocim01"][0]["execution_ts"]
    assert got["ocim01"][0]["quote_age_ms"] == 80.0
    assert got["ocim01"][0]["companion_legs"][0]["symbol"] == "NVDA270115C00145000"
    assert got["ocim01"][0]["iv"] == 0.412 and got["ocim01"][0]["delta"] == 0.51
    assert got["ocim01"][0]["underlying_price"] == 138.42 and got["ocim01"][0]["oi"] == 4200
    packed = sd.pack_plain(state)
    assert len(packed) * 5 < len(raw)


@needs_openssl
def test_legacy_uncompressed_sides_enc_still_unseals(monkeypatch):
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    state = _payload(n=8)
    blob = _legacy_seal(state)
    plain = sd._openssl(blob, "-d")
    assert plain[:1] == b"{" and not plain.startswith(sd.GZIP_MAGIC)
    assert sd.unseal(blob) == state
    assert sd.decode_plain(plain) == state


@needs_openssl
def test_recorder_resumes_legacy_and_new_snapshots(monkeypatch, tmp_path):
    from scripts import option_side_recorder as rec

    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    state = _payload(n=4)
    legacy = tmp_path / "legacy.enc"
    legacy.write_bytes(_legacy_seal(state))
    old = rec.Recorder(legacy)
    try:
        assert old.quotes == state["quotes"]
        assert old.meta[next(iter(state["meta"]))]["quote_age_ms"] == 80.0
        assert old.codes == state["codes"]
    finally:
        old.pool.shutdown(wait=True)

    fresh = tmp_path / "sides.enc"
    writer = rec.Recorder(fresh)
    try:
        writer.quotes = dict(state["quotes"])
        writer.spans = [list(s) for s in state["spans"]]
        writer.market = set(state["market"])
        writer.meta = dict(state["meta"])
        writer.codes = dict(state["codes"])
        writer.cum_vol.update(state["cum_vol"])
        for row in state["ocim01"]:
            writer.ocim01.upsert(row)
        writer.quote_events = list(state["quote_events"])
        writer.coverage = dict(state["coverage"])
        writer.save()
    finally:
        writer.pool.shutdown(wait=True)
    blob = fresh.read_bytes()
    assert sd._openssl(blob, "-d").startswith(sd.GZIP_MAGIC)
    saved = sd.unseal(blob)
    assert saved["ocim01"][0]["companion_legs"] == state["ocim01"][0]["companion_legs"]
    assert saved["ocim01"][0]["execution_ts"] == state["ocim01"][0]["execution_ts"]
    again = rec.Recorder(fresh)
    try:
        assert again.quotes == state["quotes"]
        assert again.meta[next(iter(state["meta"]))]["quote_age_ms"] == 80.0
    finally:
        again.pool.shutdown(wait=True)


@needs_openssl
def test_load_reads_legacy_and_gzip_artifacts(monkeypatch):
    import requests

    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("GITHUB_REPOSITORY", "a/b")
    state = {"quotes": {"k": [1, 2, 3]}, "spans": [["09:30:00", "10:00:00"]], "ocim01": [_ocim_row(1)]}

    def serve(blob: bytes):
        z = io.BytesIO()
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("sides.enc", blob)

        class R:
            def __init__(self, body=None, content=b""):
                self.body, self.content = body, content

            def raise_for_status(self):
                pass

            def json(self):
                return self.body

        def get(url, params=None, **kw):
            if url == "zip":
                return R(content=z.getvalue())
            mine = params["name"].endswith("1012")
            arts = [{"expired": False, "archive_download_url": "zip",
                     "workflow_run": {"head_branch": "main", "id": 1}}] if mine else []
            return R({"artifacts": arts})

        monkeypatch.setattr(requests, "get", get)

    serve(_legacy_seal(state))
    legacy = sd.load("2026-12-28")
    assert legacy["quotes"] == state["quotes"] and legacy["ocim01"] == state["ocim01"]
    serve(sd.seal(state))
    fresh = sd.load("2026-12-28")
    assert fresh["quotes"] == state["quotes"] and fresh["ocim01"] == state["ocim01"]


@needs_openssl
def test_open_sealed_reads_gzip_and_legacy(monkeypatch):
    pytest.importorskip("cryptography")
    from scripts import live_window as lw

    monkeypatch.setenv("APCA_API_SECRET_KEY", "k")
    state = _payload(n=6)
    fresh, legacy = sd.seal(state), _legacy_seal(state)
    assert lw.open_sealed(fresh) == state
    assert lw.open_sealed(legacy) == state
    monkeypatch.setenv("APCA_API_SECRET_KEY", "other")
    with pytest.raises(ValueError, match="钥匙"):
        lw.open_sealed(fresh)


@needs_openssl
def test_unseal_uses_temp_files_and_cleans_them(monkeypatch, tmp_path):
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    state = _payload(n=6)
    blob = sd.seal(state)
    before = set(Path(tempfile.gettempdir()).glob("sides-unseal-*"))
    assert sd.unseal(blob) == state
    after = set(Path(tempfile.gettempdir()).glob("sides-unseal-*"))
    assert after <= before
    enc = tmp_path / "sides.enc"
    enc.write_bytes(blob)
    assert sd.unseal_file(enc) == state
    assert not enc.exists()
    assert not (tmp_path / "sides.enc.plain").exists()


@needs_openssl
def test_truncated_ciphertext_and_gzip_tail_raise(monkeypatch):
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    state = _payload(n=4)
    blob = sd.seal(state)
    with pytest.raises(Exception):
        sd.unseal(blob[:-24])
    packed = sd.pack_plain(state)
    broken = sd._openssl(packed[:-12], "-salt")
    with pytest.raises(Exception):
        sd.unseal(broken)
    with pytest.raises(Exception):
        sd.decode_plain(packed[:-12])
