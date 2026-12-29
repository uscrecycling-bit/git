"""Mocked Binance crypto recorder: side mapping, thresholds, 1s books, rotation, archive."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.crypto_archive import HARD_MAX_SHARD_BYTES, archive_day, list_day_archive_paths
from quant_lab.crypto_feed import (
    GEO_BACKOFF_SECONDS,
    GEO_BLOCK_STATUS,
    US_REST,
    US_WS,
    VISION_REST,
    VISION_WS,
    GeoBlockedError,
    is_geo_blocked,
    select_venue,
    venue_order,
)
from quant_lab.crypto_live import (
    ATOMIC_REPLACE_TRIES,
    CRYPTO_ALERT,
    PRODUCTION_WEIGHT,
    CryptoRecorder,
    RotatingZstdJsonl,
    _atomic_json,
    book_metrics,
    crypto_alert_threshold,
    map_aggressor_side,
    normalize_trade,
    read_latest_payload,
    trade_flags,
)
from quant_lab.live_monitor import crypto_large_order_threshold
import live_window as lw  # noqa: E402

pytest.importorskip("zstandard")
pytest.importorskip("pyarrow")


def _trade(*, side="buy", price=100_000.0, amount=1.0, symbol="BTC-USDT", trade_id="11", raw=None, exchange="BINANCE"):
    return SimpleNamespace(
        exchange=exchange,
        symbol=symbol,
        timestamp=1_735_430_400.123,
        side=side,
        amount=amount,
        price=price,
        id=trade_id,
        raw=raw if raw is not None else {"m": side.lower() == "sell", "a": trade_id, "f": 10, "l": 12},
    )


def _book(*, symbol="BTC-USDT", exchange="BINANCE", bid=100.0, ask=100.2):
    bids = {bid: 2.0, bid - 0.1: 3.0, bid - 0.2: 4.0}
    asks = {ask: 1.5, ask + 0.1: 2.5, ask + 0.2: 3.5}
    inner = SimpleNamespace(bids=bids, asks=asks)
    return SimpleNamespace(exchange=exchange, symbol=symbol, timestamp=1_735_430_400.5, book=inner)


def test_window_update_crypto_install_cannot_stop_8765():
    text = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
    install = text[text.index("function Install-CryptoDeps"):text.index("function Start-CryptoRecorder")]
    assert "crypto-venv" in install
    assert "crypto-requirements.txt" in install
    assert '"-3.13", "-3"' in install
    assert "window-venv" not in install
    assert "try {" in install and "catch {" in install
    assert "8765" in install
    running = next(line for line in text.splitlines() if line.startswith("function Running"))
    halt = next(line for line in text.splitlines() if line.startswith("function Halt"))
    assert "live_window.py" in running
    assert "crypto" not in halt
    assert "function Stop-CryptoRecorder" in text
    stop = text[text.index("function Stop-CryptoRecorder"):text.index("function Start-CryptoRecorder")]
    assert "try {" in stop and "catch" in stop
    update_tail = text[text.index("Open-Quiet"):]
    assert update_tail.index("Open-Quiet") < update_tail.index("Install-CryptoDeps")
    assert "exit 0" in text[text.rindex("Install-CryptoDeps"):]


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert crypto_large_order_threshold("BTCUSDT") == 100_000
    assert crypto_alert_threshold("ETHUSDT") == 500_000
    assert CRYPTO_ALERT == 500_000
    src = (ROOT / "quant_lab" / "crypto_live.py").read_text(encoding="utf-8")
    assert "from quant_lab.live_monitor" not in src
    assert "import pandas" not in src


def test_vision_endpoints_and_us_fallback_order():
    assert VISION_REST == "https://data-api.binance.vision"
    assert VISION_WS == "wss://data-stream.binance.vision"
    assert US_REST == "https://api.binance.us"
    assert US_WS == "wss://stream.binance.us:9443"
    assert venue_order("auto") == ["vision", "us"]
    assert venue_order("us") == ["us"]

    def probe(url):
        if "data-api.binance.vision" in url:
            return 451
        if "api.binance.us" in url:
            return 200
        return 0

    got = select_venue(probe=probe, order=["vision", "us"])
    assert got["name"] == "us" and got["rest"] == US_REST and got["ws"] == US_WS

    def vision_ok(url):
        return 200 if "binance.vision" in url else 451

    got = select_venue(probe=vision_ok, order=["vision", "us"])
    assert got["name"] == "vision" and got["ws"] == VISION_WS


def test_http_451_is_geo_blocked_with_long_backoff():
    assert is_geo_blocked(status=451)
    assert is_geo_blocked(RuntimeError("ClientResponseError 451 /api/v3/exchangeInfo"))
    assert not is_geo_blocked(RuntimeError("timeout"))
    assert GEO_BLOCK_STATUS == "geo_blocked"
    assert GEO_BACKOFF_SECONDS >= 300

    def all_blocked(url):
        return 451

    with pytest.raises(GeoBlockedError):
        select_venue(probe=all_blocked, order=["vision", "us"])
    text = (ROOT / "scripts" / "crypto_recorder.py").read_text(encoding="utf-8")
    assert "geo_blocked" in text or "GEO_BLOCK_STATUS" in text
    assert "GEO_BACKOFF_SECONDS" in text
    assert "BinanceFutures" not in text
    assert "PERP_SYMBOLS" not in text
    live = (ROOT / "quant_lab" / "crypto_live.py").read_text(encoding="utf-8")
    assert "CRYPTO_RECORD_FUTURES" not in live
    assert "record_futures_enabled" not in live
    ps1 = (ROOT / "windows" / "crypto-recorder.ps1").read_text(encoding="utf-8-sig")
    assert "CRYPTO_RECORD_FUTURES" not in ps1


def test_trade_side_maps_exchange_aggressor_never_question():
    assert map_aggressor_side("buy") == "BUY"
    assert map_aggressor_side("SELL") == "SELL"
    assert map_aggressor_side(None, {"m": True}) == "SELL"
    assert map_aggressor_side("", {"m": False}) == "BUY"
    buy = normalize_trade(_trade(side="buy"), 1_735_430_400.2)
    sell = normalize_trade(_trade(side="sell", trade_id="12"), 1_735_430_400.3)
    from_flag = normalize_trade(_trade(side="", raw={"m": True, "a": "13"}), 1_735_430_400.4)
    assert buy["side"] == "BUY" and buy["dir_source"] == "EXCHANGE"
    assert sell["side"] == "SELL" and sell["dir_source"] == "EXCHANGE"
    assert from_flag["side"] == "SELL" and from_flag["dir_source"] == "EXCHANGE"
    assert "?" not in {buy["side"], sell["side"], from_flag["side"]}
    assert buy["notional_usd"] == 100_000.0
    assert buy["trade_id"] == "11"
    assert buy["exchange_ts"] == 1_735_430_400.123
    assert buy["receive_ts"] == 1_735_430_400.2
    assert normalize_trade(_trade(side="maybe", raw={}), 1.0) is None


def test_large_and_alert_thresholds():
    assert trade_flags(99_999)["large"] is False
    assert trade_flags(100_000)["large"] is True
    assert trade_flags(100_000)["alert"] is False
    assert trade_flags(499_999)["alert"] is False
    assert trade_flags(500_000)["large"] is True and trade_flags(500_000)["alert"] is True


def test_atomic_json_retries_windows_permission_error(tmp_path, monkeypatch):
    path = tmp_path / "latest.json"
    path.write_text('{"ok": false}', encoding="utf-8")
    calls = {"n": 0}
    real_replace = __import__("os").replace

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError(13, "Access is denied", str(dst), 5)
        return real_replace(src, dst)

    monkeypatch.setattr("quant_lab.crypto_live.os.replace", flaky)
    monkeypatch.setattr("quant_lab.crypto_live.time.sleep", lambda _s: None)
    _atomic_json(path, {"ok": True, "n": 3})
    assert calls["n"] == 3
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True, "n": 3}


def test_atomic_json_skips_after_replace_retries(tmp_path, monkeypatch, caplog):
    path = tmp_path / "latest.json"
    path.write_text('{"ok": false, "kept": true}', encoding="utf-8")
    calls = {"n": 0}

    def always_denied(src, dst):
        calls["n"] += 1
        raise PermissionError(13, "Access is denied", str(dst), 5)

    monkeypatch.setattr("quant_lab.crypto_live.os.replace", always_denied)
    monkeypatch.setattr("quant_lab.crypto_live.time.sleep", lambda _s: None)
    with caplog.at_level("WARNING", logger="quant_lab.crypto_live"):
        _atomic_json(path, {"ok": True})
    assert calls["n"] == ATOMIC_REPLACE_TRIES
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": False, "kept": True}
    assert "skip atomic json write" in caplog.text

    rec = CryptoRecorder(tmp_path, data_dir=tmp_path / "crypto", flush_every=1)
    rec.on_trade(_trade(price=100_000.0, amount=1.0, trade_id="lock"), 20.0)
    rec.close()
    assert rec.trade_count == 1


def test_mocked_feed_records_large_flags(tmp_path):
    rec = CryptoRecorder(tmp_path, data_dir=tmp_path / "crypto", flush_every=1)
    small = rec.on_trade(_trade(price=100.0, amount=1.0, trade_id="1"), 10.0)  # $100
    large = rec.on_trade(_trade(price=100_000.0, amount=1.0, trade_id="2"), 11.0)  # $100k
    alert = rec.on_trade(_trade(price=100_000.0, amount=5.0, trade_id="3", side="sell"), 12.0)  # $500k
    rec.flush()
    crypto_dir = tmp_path / "crypto"
    assert not list(crypto_dir.rglob("*.jsonl.zst"))
    assert (crypto_dir / "latest.json").is_file()
    assert (crypto_dir / "status.json").is_file()
    assert small["large"] is False and large["large"] is True and alert["alert"] is True
    latest = read_latest_payload(data_dir=crypto_dir)
    assert latest["source"] == "binance"
    assert latest["persist"] is False
    assert {r["trade_id"] for r in latest["large_trades"]} >= {"2", "3"}
    assert latest["alerts"][0]["trade_id"] == "3"
    assert latest["flow"]["BTCUSDT"]["buy"] == pytest.approx(100_100.0)
    assert latest["flow"]["BTCUSDT"]["sell"] == pytest.approx(500_000.0)
    rec.close()


def test_one_second_book_snapshot_aggregation(tmp_path):
    rec = CryptoRecorder(tmp_path, data_dir=tmp_path / "crypto", depth=2, flush_every=1)
    rec.on_book(_book(bid=100.0, ask=100.2), 1_735_430_400.10)
    rec.on_book(_book(bid=100.1, ask=100.3), 1_735_430_400.80)
    first = rec.snapshot_books(1_735_430_400.90)
    again = rec.snapshot_books(1_735_430_400.95)
    nxt = rec.snapshot_books(1_735_430_401.01)
    rec.flush()
    assert len(first) == 1
    assert again == []
    assert len(nxt) == 1
    snap = first[0]
    assert snap["cadence_s"] == 1
    assert snap["depth"] == 2
    assert len(snap["bids"]) == 2 and len(snap["asks"]) == 2
    metrics = book_metrics(snap["bids"], snap["asks"])
    assert snap["mid"] == pytest.approx(metrics["mid"])
    assert snap["spread"] == pytest.approx(0.2)
    assert snap["bid_depth_usd"] > 0 and snap["ask_depth_usd"] > 0
    assert snap["imbalance"] is not None
    rec.close()


def test_file_rotation_under_size_cap(tmp_path):
    writer = RotatingZstdJsonl(tmp_path, "trades-spot-BTCUSDT", max_bytes=1200, flush_every=1, flush_seconds=0)
    for i in range(80):
        writer.write({"i": i, "pad": "x" * 80, "side": "BUY", "dir_source": "EXCHANGE"})
    writer.close()
    files = sorted(tmp_path.glob("trades-spot-BTCUSDT*.jsonl.zst"))
    assert len(files) >= 2
    assert all(p.stat().st_size <= 1200 for p in files)


def test_archive_shards_stay_under_50mb(tmp_path):
    runtime = tmp_path / "runtime"
    rec = CryptoRecorder(tmp_path, data_dir=runtime, flush_every=1, persist=True)
    day_ts = 1_735_430_400.0
    for i in range(120):
        rec.on_trade(_trade(price=1000.0 + i, amount=0.2, trade_id=str(i)), day_ts + i)
        rec.on_book(_book(), day_ts + i)
        rec.snapshot_books(day_ts + i)
    rec.close()
    day = rec.day_dir(day_ts).name
    # Force tiny shards with incompressible padding so the splitter actually cuts.
    from quant_lab.crypto_live import iter_jsonl_zst, list_runtime_files
    day_dir = runtime / day
    trade_path = list_runtime_files(day_dir, "trades-spot-BTCUSDT")[0]
    rows = list(iter_jsonl_zst(trade_path))
    import os
    import zstandard as zstd
    padded = []
    for i, row in enumerate(rows):
        row = dict(row)
        row["pad"] = os.urandom(48).hex()
        padded.append(row)
    blob = zstd.ZstdCompressor(level=3).compress(
        b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode() for r in padded)
    )
    trade_path.write_bytes(blob)
    out = tmp_path / "archive"
    manifest = archive_day(day, runtime_root=runtime, out_root=out, max_shard_bytes=12_000)
    assert manifest["production_weight"] == 0.0
    assert manifest["source"] == "binance"
    trade_parts = list_day_archive_paths(out / "crypto_trades", day)
    assert len(trade_parts) >= 2
    for table in ("crypto_trades", "crypto_book"):
        paths = list_day_archive_paths(out / table, day)
        assert paths
        assert all(p.stat().st_size < HARD_MAX_SHARD_BYTES for p in paths)
        assert all(p.name.endswith(".parquet") for p in paths)
        if len(paths) > 1:
            assert all(p.stat().st_size <= 12_000 for p in paths)
    assert (out / "crypto_quality" / f"{day}.manifest.json").is_file()


def test_api_crypto_and_data_new_key(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    monkeypatch.setenv("LIVE_WINDOW_CRYPTO_DIR", str(tmp_path / "crypto"))
    lw.reset_watchlist_cache()
    rec = CryptoRecorder(tmp_path, data_dir=tmp_path / "crypto", flush_every=1)
    rec.on_trade(_trade(price=100_000.0, amount=6.0, trade_id="99"), 20.0)
    rec.on_book(_book(), 20.1)
    rec.snapshot_books(20.1)
    rec.flush()
    rec.close()

    payload = lw.crypto_payload()
    assert payload["alerts"][0]["trade_id"] == "99"
    assert payload["source"] == "binance"
    warming = lw.warming_state_payload()
    assert "options" in warming and "crypto" in warming
    assert warming["crypto"]["source"] == "binance"

    import threading
    import urllib.request

    srv = lw.server(lw.Demo(), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        raw = opener.open(f"http://127.0.0.1:{srv.server_port}/api/crypto", timeout=2).read()
        got = json.loads(raw)
        assert got["source"] == "binance"
        assert got["alerts"][0]["dir_source"] == "EXCHANGE"
        data = json.loads(opener.open(f"http://127.0.0.1:{srv.server_port}/data", timeout=2).read())
        assert "options" in data and "dark" in data
        assert "crypto" in data
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()


def test_atomic_json_retries_windows_file_not_found(tmp_path, monkeypatch):
    path = tmp_path / "latest.json"
    path.write_text('{"ok": false}', encoding="utf-8")
    calls = {"n": 0}
    real_replace = __import__("os").replace

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] < 3:
            raise FileNotFoundError(2, "The system cannot find the file specified", str(src), 2)
        return real_replace(src, dst)

    monkeypatch.setattr("quant_lab.crypto_live.os.replace", flaky)
    monkeypatch.setattr("quant_lab.crypto_live.time.sleep", lambda _s: None)
    _atomic_json(path, {"ok": True, "n": 3})
    assert calls["n"] == 3
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True, "n": 3}


def test_concurrent_latest_writes_keep_valid_json(tmp_path, monkeypatch):
    monkeypatch.setattr("quant_lab.crypto_live.LATEST_WRITE_INTERVAL_S", 0.0)
    crypto_dir = tmp_path / "crypto"
    rec = CryptoRecorder(tmp_path, data_dir=crypto_dir, flush_every=1)
    errors: list[BaseException] = []

    def worker(offset: int) -> None:
        try:
            for i in range(40):
                rec.on_trade(
                    _trade(price=100_000.0, amount=1.0, trade_id=str(offset + i), side="buy" if i % 2 == 0 else "sell"),
                    20.0 + i * 0.001,
                )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n * 1000,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    rec.flush()
    assert errors == []
    latest_path = crypto_dir / "latest.json"
    payload = json.loads(latest_path.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["status"] == "live"
    assert payload["trade_count"] == 320
    assert payload["last_trade_at"] is not None
    leftovers = [p.name for p in crypto_dir.glob("latest.json*.tmp")]
    assert leftovers == []
    rec.close()


def test_latest_write_failure_does_not_break_trades(tmp_path, monkeypatch):
    rec = CryptoRecorder(tmp_path, data_dir=tmp_path / "crypto", flush_every=1)

    def boom(_path, _payload):
        raise FileNotFoundError(2, "The system cannot find the file specified", "latest.json.tmp", 2)

    monkeypatch.setattr("quant_lab.crypto_live._atomic_json", boom)
    row = rec.on_trade(_trade(price=100_000.0, amount=1.0, trade_id="keep"), 20.0)
    assert row is not None
    assert rec.trade_count == 1
    assert rec.status == "live"
    live = rec.latest_payload()
    assert live["status"] == "live"
    assert live["last_trade_at"] == 20.0
    assert live["trade_count"] == 1
    rec.close()
    assert rec.trade_count == 1


def test_crypto_payload_uses_in_memory_freshness_fields(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_CRYPTO_DIR", str(tmp_path / "crypto"))
    rec = CryptoRecorder(tmp_path, data_dir=tmp_path / "crypto", flush_every=1)
    rec.on_trade(_trade(price=100_000.0, amount=1.0, trade_id="fresh"), time.time())
    rec.flush()
    payload = lw.crypto_payload()
    assert payload["status"] == "live"
    assert payload["last_trade_at"] is not None
    assert payload["fresh_at"] is not None
    assert payload["fresh_at"] >= payload["last_trade_at"]
    rec.close()
