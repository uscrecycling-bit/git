"""KP1 standalone recorder process. Does not serve UI. Does not auto-restart.

Synthetic JSONL on stdin (tests / replay):
  {"kind":"quote","symbol":"...","bid":1.0,"ask":1.1,"quote_ts":...}
  {"kind":"trade","symbol":"...","price":1.05,"size":10,"execution_ts":...}
  {"kind":"dark","ticker":"SPY","price":500,"size":3000,"ns":...,"exchange":"D"}

Live mode (--live) uses the existing single OPRA socket for trades+quotes and
the existing SIP socket for dark prints. Keys come from the environment and
are never logged. Observation only. PRODUCTION_WEIGHT stays 0.0.

  python scripts/kp1_recorder.py --root data/live_window --feed stdin
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.kp1_recorder import Kp1Recorder, assert_no_ui_imports  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0


def _write_ready(path: Path | None, payload: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def run_stdin(recorder: Kp1Recorder, ready: Path | None) -> None:
    recorder.start_background()
    recorder.flush()
    _write_ready(ready, {"ready": True, "recovered": recorder.recovered, **recorder.stats()})
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line == "FLUSH":
            recorder.flush()
            continue
        if line == "STATS":
            sys.stdout.write(json.dumps(recorder.stats()) + "\n")
            sys.stdout.flush()
            continue
        try:
            event = json.loads(line)
        except Exception:
            continue
        if isinstance(event, dict):
            recorder.ingest(event)
    recorder.flush()


def run_live(recorder: Kp1Recorder, ready: Path | None) -> None:
    """Optional live ingest. Does not start unless --live is passed.

    Uses one OPRA connection for trades and quotes. Does not open a second
    OPRA socket. Does not install services or auto-restart.
    """
    from quant_lab.kp1_guard import acquire_opra_lock, release_opra_lock
    from quant_lab.opra_live_stream import OpraLiveStream
    from quant_lab.quote_slot_allocator import QuoteSlotAllocator

    acquire_opra_lock(recorder.root)

    allocator = QuoteSlotAllocator()

    def on_trade(msg: dict) -> None:
        recorder.submit_trade({
            "symbol": msg.get("symbol"),
            "price": msg.get("price"),
            "size": msg.get("size"),
            "execution_ts": msg.get("ns") or msg.get("time"),
            "condition": msg.get("codes"),
            "exchange": msg.get("exchange"),
            "trade_id": msg.get("trade_id"),
            "source": "live_8765",
        })
        symbol = msg.get("symbol")
        if symbol:
            try:
                allocator.note_trade(str(symbol), premium=float(msg.get("premium") or 0.0))
            except Exception:
                pass

    def on_quote(msg: dict) -> None:
        recorder.on_quote({
            "symbol": msg.get("symbol"),
            "bid": msg.get("bid"),
            "ask": msg.get("ask"),
            "bid_size": msg.get("bid_size"),
            "ask_size": msg.get("ask_size"),
            "quote_ts": msg.get("quote_ts"),
            "quote_source": "ws",
        })

    stream = OpraLiveStream(allocator, on_trade=on_trade, on_quote=on_quote)
    recorder.start_background()
    stream.start()
    sip_stop = threading.Event()
    sip_thread = threading.Thread(
        target=_sip_dark_loop, args=(recorder, sip_stop), name="kp1-sip", daemon=True
    )
    sip_thread.start()
    _write_ready(ready, {"ready": True, "live": True, **recorder.stats()})
    try:
        while True:
            time.sleep(0.5)
            try:
                stream.sync_quotes()
            except Exception:
                pass
    except KeyboardInterrupt:
        pass
    finally:
        sip_stop.set()
        stream.stop()
        release_opra_lock(recorder.root)


def _sip_dark_loop(recorder: Kp1Recorder, stop: threading.Event) -> None:
    """Existing SIP websocket. Not a new subscription product; dark prints only."""
    key = os.environ.get("APCA_API_KEY_ID", "")
    secret = os.environ.get("APCA_API_SECRET_KEY", "")
    if not key or not secret:
        return
    try:
        import msgpack
        import websocket
    except Exception:
        return
    url = "wss://stream.data.alpaca.markets/v2/sip"
    while not stop.is_set():
        ws = None
        try:
            ws = websocket.create_connection(url, timeout=10)
            ws.send(msgpack.packb({"action": "auth", "key": key, "secret": secret}))
            ws.send(msgpack.packb({"action": "subscribe", "trades": ["*"]}))
            ws.settimeout(1.0)
            while not stop.is_set():
                try:
                    raw = ws.recv()
                except Exception:
                    if stop.is_set():
                        break
                    continue
                try:
                    messages = msgpack.unpackb(raw, raw=False)
                except Exception:
                    try:
                        messages = json.loads(raw)
                    except Exception:
                        continue
                if isinstance(messages, dict):
                    messages = [messages]
                for msg in messages or ():
                    if not isinstance(msg, dict) or msg.get("T") != "t":
                        continue
                    recorder.on_dark({
                        "ticker": msg.get("S"),
                        "price": msg.get("p"),
                        "size": msg.get("s"),
                        "ns": _ts_ns(msg.get("t")),
                        "exchange": msg.get("x"),
                        "trade_id": msg.get("i"),
                        "conditions": msg.get("c") or [],
                    })
        except Exception:
            stop.wait(2.0)
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass


def _ts_ns(value) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value if value > 10**14 else value * 1_000_000
    try:
        from datetime import datetime

        text = str(value).replace("Z", "+00:00")
        stamp = datetime.fromisoformat(text)
        return int(stamp.timestamp() * 1_000_000_000)
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KP1 standalone recorder")
    parser.add_argument("--root", default=str(ROOT / "data" / "live_window"))
    parser.add_argument("--feed", choices=("stdin", "live"), default="stdin")
    parser.add_argument("--live", action="store_true", help="alias for --feed live")
    parser.add_argument("--ready-file", default="")
    parser.add_argument("--quote-cap", type=int, default=80_000)
    parser.add_argument("--quiesce-s", type=float, default=2.0)
    parser.add_argument("--now-et", default="", help="test clock YYYY-MM-DDTHH:MM")
    args = parser.parse_args(argv)
    if args.now_et:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        from quant_lab.kp1_io import override_now_et

        override_now_et(datetime.fromisoformat(args.now_et).replace(tzinfo=ZoneInfo("America/New_York")))
    assert_no_ui_imports()
    feed = "live" if args.live else args.feed
    recorder = Kp1Recorder(args.root, quote_cap=args.quote_cap, quiesce_s=args.quiesce_s)
    ready = Path(args.ready_file) if args.ready_file else None

    def _stop(signum, frame):
        recorder.flush()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _stop)
    try:
        if feed == "live":
            run_live(recorder, ready)
        else:
            run_stdin(recorder, ready)
    finally:
        recorder.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
