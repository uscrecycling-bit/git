"""GET /api/stream_health: cheap feed counters for the SQRC watchdog."""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.crypto_live import CryptoRecorder  # noqa: E402
from quant_lab.live_nbbo import QUOTE_POLL_BUDGET, QUOTE_WS_BUDGET  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.stream_health import (  # noqa: E402
    SCHEMA,
    STREAM_OPRA_QUOTES,
    STREAM_OPRA_TRADES,
    STREAM_SIP_EQUITY,
    StreamHealth,
    StreamMeter,
    crypto_stream_snapshot,
    sanitize_error,
)

DAY = "2026-12-23"
BOUNDS = (pd.Timestamp(f"{DAY} 09:30", tz=ad.NY), pd.Timestamp(f"{DAY} 16:00", tz=ad.NY))
STREAM_KEYS = {
    "name", "feed", "kind", "transport", "present", "connected",
    "last_message_ts", "last_message_ts_ns", "age_ms", "messages_60s",
    "reconnects_today", "reconnects_10m", "last_error", "subscribed",
    "budget", "poll_budget", "at_budget",
}


def make_tape() -> lt.Tape:
    tape = lt.Tape(["SPY", "QQQ", "NVDA"])
    tape.reset_stock(DAY, BOUNDS)
    tape.reset_option(DAY, BOUNDS)
    return tape


def _get(port: int, path: str, host: str | None = None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        headers={"Host": host or f"127.0.0.1:{port}"},
    )
    with opener.open(req, timeout=2) as resp:
        return resp.status, json.loads(resp.read())


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert QUOTE_WS_BUDGET == 1000
    from quant_lab.stream_health import PRODUCTION_WEIGHT as HEALTH_WEIGHT
    assert HEALTH_WEIGHT == 0.0


def test_sanitize_error_strips_urls_and_secrets():
    text = sanitize_error("HTTP 401 https://data.alpaca.markets/v2 APCA_API_SECRET_KEY=abcd1234secret")
    assert "https://" not in text
    assert "abcd1234secret" not in text
    assert "HTTP 401" in text


def test_meter_counts_messages_reconnects_and_stays_bounded():
    meter = StreamMeter("opra_quotes", transport="rest", feed="opra", kind="option_quotes", budget=1000)
    t0 = 1_767_000_000_000_000_000
    meter.note_ok(t0)
    meter.note_messages(3, t0)
    meter.note_error("timeout", t0 + 1_000_000)
    meter.note_ok(t0 + 2_000_000_000)
    meter.note_messages(2, t0 + 2_000_000_000)
    snap = meter.snapshot(now_ns=t0 + 2_500_000_000, live=True)
    assert snap["connected"] is True
    assert snap["messages_60s"] == 5
    assert snap["reconnects_today"] == 1
    assert snap["reconnects_10m"] == 1
    later = meter.snapshot(now_ns=t0 + 70_000_000_000, live=True)
    assert later["messages_60s"] == 0
    assert later["connected"] is False
    meter.set_subscribed(1000, budget=1000, poll_budget=QUOTE_POLL_BUDGET)
    full = meter.snapshot(now_ns=t0 + 70_000_000_000, live=False)
    assert full["subscribed"] == 1000 and full["at_budget"] is True
    assert full["budget"] == 1000
    assert len(meter._buckets) == 60
    assert meter._reconnect_at.maxlen == 64


def test_guard_maps_poll_loops_onto_streams():
    health = StreamHealth()
    health.note_guard("期权", ok=True)
    health.note_guard("报价", ok=False, error="HTTP 429")
    health.note_guard("暗池", ok=True)
    snap = health.snapshot(option_live=True, equity_live=True)
    assert snap["schema"] == SCHEMA
    assert snap["streams"][STREAM_OPRA_TRADES]["connected"] is True
    assert snap["streams"][STREAM_OPRA_QUOTES]["connected"] is False
    assert snap["streams"][STREAM_OPRA_QUOTES]["last_error"] == "HTTP 429"
    assert snap["streams"][STREAM_SIP_EQUITY]["connected"] is True
    assert set(snap["streams"]) == {"opra_trades", "opra_quotes", "sip_equity", "crypto"}


def test_tape_ingest_updates_quote_and_trade_counters(monkeypatch):
    tape = make_tape()
    symbol = "NVDA270115C00200000"

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"quotes": {symbol: {"bp": 1.0, "ap": 1.2, "t": "2026-12-23T20:00:00Z", "bs": 2, "as": 3}}}

    class FakeSession:
        def get(self, *a, **k):
            return FakeResp()

    monkeypatch.setattr(lt.lm, "session", lambda: FakeSession())
    monkeypatch.setattr(lt.ad, "_headers", lambda: {})
    tape.snap([symbol])
    quotes = tape.health.meter(STREAM_OPRA_QUOTES).snapshot(live=True)
    assert quotes["messages_60s"] == 1
    assert quotes["last_message_ts"] is not None

    monkeypatch.setattr(lt.of, "big_trades", lambda *a, **k: [{
        "symbol": symbol, "premium": 250_000.0, "size": 20, "multi": False,
        "time": "2026-12-23T20:00:00Z", "price": 1.25, "codes": "",
    }])
    monkeypatch.setattr(tape, "fill_rest_snapshot_fallback", lambda rows=None: 0)
    tape.fetch_options([symbol], BOUNDS[0], True)
    trades = tape.health.meter(STREAM_OPRA_TRADES).snapshot(live=True)
    assert trades["messages_60s"] == 1


def test_stream_health_endpoint_is_fast_and_host_gated(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "watchlist.json"))
    lw.reset_watchlist_cache()
    tape = make_tape()
    tape.health.note_ok(STREAM_OPRA_QUOTES)
    tape.health.note_messages(STREAM_OPRA_QUOTES, 7)
    tape.health.set_subscribed(STREAM_OPRA_QUOTES, 12, budget=QUOTE_WS_BUDGET, poll_budget=QUOTE_POLL_BUDGET)
    srv = lw.server(tape, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        t0 = time.perf_counter()
        status, payload = _get(srv.server_port, "/api/stream_health")
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert status == 200
        assert elapsed_ms < 200
        assert payload["ok"] is True
        assert payload["schema"] == SCHEMA
        assert payload["production_weight"] == 0.0
        assert payload["quote_ws_budget"] == 1000
        quotes = payload["streams"]["opra_quotes"]
        assert STREAM_KEYS <= set(quotes)
        assert quotes["messages_60s"] == 7
        assert quotes["subscribed"] == 12
        assert quotes["budget"] == 1000
        crypto = payload["streams"]["crypto"]
        assert crypto["present"] is False
        assert crypto["connected"] is False
        assert crypto["status"] == "disabled"
        try:
            _get(srv.server_port, "/api/stream_health", host="evil.example")
            raise AssertionError("host gate should reject foreign Host")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()


def test_crypto_payload_exposes_health_counters(tmp_path):
    rec = CryptoRecorder(tmp_path, data_dir=tmp_path / "crypto", persist=False, flush_every=1)
    rec.on_trade({
        "symbol": "BTC-USDT", "price": 100.0, "amount": 1.0, "side": "buy",
        "id": "1", "timestamp": 1_767_000_000.0,
    }, 1_767_000_000.0)
    rec.note_reconnect()
    rec.on_trade({
        "symbol": "BTC-USDT", "price": 101.0, "amount": 1.0, "side": "sell",
        "id": "2", "timestamp": 1_767_000_001.0,
    }, 1_767_000_001.0)
    latest = rec.latest_payload()
    assert latest["messages_60s"] >= 2
    assert latest["reconnects_today"] == 1
    snap = crypto_stream_snapshot(latest | {"status": "live", "books": {"spot:BTC-USDT": {}}})
    assert snap["present"] is False
    assert snap["connected"] is False
    assert snap["status"] == "disabled"
    rec.close()


def test_window_files_lists_stream_health():
    files = (ROOT / "windows" / "window-files.txt").read_text(encoding="utf-8").split()
    assert "quant_lab/stream_health.py" in files
    src = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    assert "/api/stream_health" in src
    html = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
    assert "/api/stream_health" not in html
