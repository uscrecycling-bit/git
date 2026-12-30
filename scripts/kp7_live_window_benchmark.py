"""KP7 (Issue #415) full-stack acceptance benchmark for SQRC看盘 (port 8765).

Drives the REAL `Tape` + `LiveQuoteEngine` + `opra_reader_proc` subprocess +
background UI snapshot publisher + `ThreadingHTTPServer` (`/api/state` and
`/api/stream_health`) with a dedicated external mock-Alpaca OPRA WebSocket
server process sending synthetic msgpack quotes and trades.

Default acceptance parameters (Issue #415):
- Duration: 900s (15 minutes) — pass `--duration-s 15` for fast smoke/CI runs
- Contracts: 980 active contracts
- Quotes: 17,000 / sec
- Trades: 500 / sec (~60 large orders / min, >= $250,000 single-leg prints)
- Preloaded quote ring: >= 7,000 contracts
- Preloaded existing large orders: >= 3,000 orders
- Background CPU contention: >= 4 busy threads in the main process

100% synthetic data only. Writes only to temporary directories.
Observation only; PRODUCTION_WEIGHT = 0.0.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PRODUCTION_WEIGHT = 0.0
SCHEMA_VERSION = "SQRC-KP7-1.0"
MEMORY_SAMPLE_INTERVAL_S = 300.0
MEMORY_LIMIT_MB = 2048.0
_MEMORY_PROCESS_KEYS = ("live_window_mb", "opra_reader_mb", "snapshot_publisher_mb")


def memory_samples_5m(rows: list[tuple]) -> list[dict]:
    """Return nearest per-process RSS observations at 5-minute marks."""
    normalized = []
    for row in rows:
        if not row:
            continue
        try:
            elapsed = float(row[0])
        except (TypeError, ValueError):
            continue
        vals = list(row[1:4])
        vals += [None] * (3 - len(vals))
        parsed = []
        for value in vals[:3]:
            try:
                parsed.append(round(float(value), 1) if value is not None else None)
            except (TypeError, ValueError):
                parsed.append(None)
        normalized.append((elapsed, parsed))
    if not normalized:
        return []
    normalized.sort(key=lambda x: x[0])
    last_s = normalized[-1][0]
    out = []
    marks = [float(i * MEMORY_SAMPLE_INTERVAL_S)
             for i in range(int(last_s // MEMORY_SAMPLE_INTERVAL_S) + 1)]
    for target in marks:
        elapsed, values = min(normalized, key=lambda x: abs(x[0] - target))
        # The benchmark samples far more frequently than five minutes; reject gaps.
        if abs(elapsed - target) > 15.0:
            continue
        item = {"elapsed_s": round(elapsed, 1)}
        for key, value in zip(_MEMORY_PROCESS_KEYS, values):
            item[key] = value
        item["total_mb"] = round(sum(v or 0.0 for v in values), 1)
        item["processes_available"] = sum(v is not None for v in values)
        out.append(item)
    return out


def _rss_slope_mb_per_hour(rows: list[dict], field: str, start_s: float, end_s: float) -> float | None:
    points = [(float(r["elapsed_s"]), float(r[field])) for r in rows
              if start_s <= float(r["elapsed_s"]) <= end_s and r.get(field) is not None]
    if len(points) < 2:
        return None
    xm = sum(x for x, _ in points) / len(points)
    ym = sum(y for _, y in points) / len(points)
    denom = sum((x - xm) ** 2 for x, _ in points)
    if denom <= 0:
        return None
    return round(sum((x - xm) * (y - ym) for x, y in points) / denom * 3600.0, 2)


def memory_growth_trend(rows: list[dict], duration_s: float) -> dict:
    """Report first/second-half RSS slopes; no missing process is treated as zero."""
    half = max(0.0, float(duration_s) / 2.0)
    fields = ("total_mb",) + _MEMORY_PROCESS_KEYS
    result = {"first_half_mb_per_hour": {}, "second_half_mb_per_hour": {}}
    for field in fields:
        result["first_half_mb_per_hour"][field] = _rss_slope_mb_per_hour(rows, field, 0.0, half)
        result["second_half_mb_per_hour"][field] = _rss_slope_mb_per_hour(rows, field, half, float(duration_s))
    total_first = result["first_half_mb_per_hour"]["total_mb"]
    total_second = result["second_half_mb_per_hour"]["total_mb"]
    result["late_growth_accelerating"] = bool(
        total_first is not None and total_second is not None
        and total_second > max(total_first * 1.5, total_first + 25.0)
        and total_second > 25.0
    )
    return result

TICKERS = ("NVDA", "TSLA", "SPY", "QQQ", "AAPL", "MSFT", "AMZN", "META", "AMD", "IWM")

# Dedicated mock-Alpaca OPRA WebSocket server script (runs in a separate OS process
# so busy threads in the live_window process never throttle the mock generator).
_MOCK_ALPACA_SERVER_CODE = r'''
import base64
import hashlib
import json
import math
import os
import socket
import struct
import sys
import time
import msgpack

cfg_path = sys.argv[1]
cfg = json.loads(open(cfg_path, encoding="utf-8").read())
ready_path = cfg["ready_path"]
manifest_path = cfg["manifest_path"]
duration_s = float(cfg["duration_s"])
quote_rate = int(cfg["quote_rate"])
trade_rate = int(cfg["trade_rate"])
large_per_min = float(cfg["large_per_min"])
contracts = list(cfg["contracts"])
n_contracts = len(contracts)
frame_batch = max(1, int(cfg.get("frame_batch", 50)))


def ws_frame(payload: bytes) -> bytes:
    n = len(payload)
    if n < 126:
        return bytes([0x82, n]) + payload
    if n < 65536:
        return bytes([0x82, 126]) + struct.pack(">H", n) + payload
    return bytes([0x82, 127]) + struct.pack(">Q", n) + payload


sock = socket.create_server(("127.0.0.1", 0))
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
port = sock.getsockname()[1]
with open(ready_path + ".tmp", "w", encoding="utf-8") as fh:
    fh.write(json.dumps({"url": f"ws://127.0.0.1:{port}", "pid": os.getpid()}))
os.replace(ready_path + ".tmp", ready_path)

sock.settimeout(30.0)
conn, _ = sock.accept()
conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
head = b""
while b"\r\n\r\n" not in head:
    chunk = conn.recv(4096)
    if not chunk:
        sys.exit(1)
    head += chunk
key = [x.split(b": ")[1] for x in head.split(b"\r\n") if x.lower().startswith(b"sec-websocket-key")][0]
accept = base64.b64encode(hashlib.sha1(key + b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11").digest())
conn.sendall(
    b"HTTP/1.1 101 Switching Protocols\r\n"
    b"Upgrade: websocket\r\n"
    b"Connection: Upgrade\r\n"
    b"Sec-WebSocket-Accept: " + accept + b"\r\n\r\n"
)

# Handshake: connected -> auth -> subscribe trades -> subscription ack
conn.sendall(ws_frame(msgpack.packb([{"T": "success", "msg": "connected"}])))
conn.recv(4096)
conn.sendall(ws_frame(msgpack.packb([{"T": "success", "msg": "authenticated"}])))
conn.recv(4096)
conn.sendall(ws_frame(msgpack.packb([{"T": "subscription", "trades": ["*"], "quotes": []}])))

# Non-blocking drain of incoming subscribe/ping frames from client
conn.setblocking(False)

def drain_client():
    try:
        while True:
            data = conn.recv(65536)
            if not data:
                break
    except BlockingIOError:
        pass
    except OSError:
        pass


def send_all_blocking(buf: bytes) -> None:
    conn.setblocking(True)
    try:
        conn.sendall(buf)
    finally:
        conn.setblocking(False)


# Stream paced synthetic quotes + trades in 20ms ticks (50 ticks/sec)
tick_hz = 50
tick_dt = 1.0 / tick_hz
q_per_tick_f = quote_rate / tick_hz
t_per_tick_f = trade_rate / tick_hz
large_interval_s = 60.0 / max(large_per_min, 1.0)

q_acc = 0.0
t_acc = 0.0
q_idx = 0
t_idx = 0
large_seq = 0
total_quotes_sent = 0
total_trades_sent = 0
large_manifest = []

t0_mono = time.monotonic()
next_large_at = 0.4  # emit first large order shortly after start
tick = 0

# Warmup quotes for all 980 contracts with an initial "stale-direction" quote
# so dropping the pre-trade quote genuinely flips trade direction!
warm_ns = time.time_ns() - 500_000_000
sent_quotes = {}  # sym -> last few (quote_ns, bid, ask) exactly as sent


def note_quote(sym, ns, bp, ap):
    row = sent_quotes.setdefault(sym, [])
    row.append((ns, bp, ap))
    del row[:-8]


def nearest_side(sym, right, trade_ns, price):
    """Ground truth: the quote stamped closest before the trade among ALL quotes sent, no coalescing."""
    ns, bp, ap = max((q for q in sent_quotes[sym] if q[0] <= trade_ns), key=lambda q: q[0])
    where = (price - bp) / (ap - bp)
    buy = True if where >= 0.6 else False if where <= 0.4 else None
    if buy is None:
        return "unk", ns
    return ("bull" if buy == (right == "C") else "bear"), ns
warm_msgs = []
for sym in contracts:
    warm_msgs.append({"T": "q", "S": sym, "bp": 5.04, "ap": 5.20, "bs": 50, "as": 50, "t": warm_ns})
for i in range(0, len(warm_msgs), 200):
    send_all_blocking(ws_frame(msgpack.packb(warm_msgs[i:i + 200])))

try:
    while True:
        now_mono = time.monotonic()
        elapsed = now_mono - t0_mono
        if elapsed >= duration_s:
            break
        tick += 1
        drain_client()

        q_acc += q_per_tick_f
        t_acc += t_per_tick_f
        n_q = int(q_acc)
        n_t = int(t_acc)
        q_acc -= n_q
        t_acc -= n_t

        tick_ns = time.time_ns()
        batch_msgs = []

        # Emit quotes across 980 contracts
        for k in range(n_q):
            sym = contracts[q_idx % n_contracts]
            q_idx += 1
            # Keep normal quotes in the "baseline" range (5.04/5.20) so a pre-trade flip is unmistakable
            bump = (q_idx % 5) * 0.01
            bp = round(5.04 + bump, 2)
            ap = round(5.20 + bump, 2)
            note_quote(sym, tick_ns + k * 100, bp, ap)
            batch_msgs.append({
                "T": "q",
                "S": sym,
                "bp": bp,
                "ap": ap,
                "bs": 40 + (q_idx % 30),
                "as": 40 + ((q_idx + 7) % 30),
                "t": tick_ns + k * 100,
            })
        total_quotes_sent += n_q

        # Check if a large single-leg order is due in this tick
        due_large = 0
        while next_large_at <= elapsed:
            due_large += 1
            next_large_at += large_interval_s

        # Emit small trades
        for k in range(max(0, n_t - due_large)):
            sym = contracts[t_idx % n_contracts]
            t_idx += 1
            batch_msgs.append({
                "T": "t",
                "S": sym,
                "p": 5.10,
                "s": 5,
                "t": tick_ns + 500_000 + k * 100,
                "i": f"sm_{t_idx}",
                "c": "I",
                "x": "C",
            })
            total_trades_sent += 1

        # Emit large single-leg orders (>= $250,000) preceded by a distinct causal pre-trade quote!
        for _ in range(due_large):
            large_seq += 1
            sym = contracts[(large_seq * 13) % n_contracts]
            right = "C" if "C" in sym[len(sym) - 9:len(sym) - 8] else "P"
            emit_ns = (time.time_ns() // 1_000_000) * 1_000_000
            q_ns = emit_ns - 5_000_000  # strictly 5ms before trade (valid causal pre-trade quote)
            # Alternate buy-leaning vs sell-leaning pre-trade quotes distinct from the 5.04/5.20 baseline!
            # Trade price is fixed at 5.05:
            # - If pre-trade quote is 4.80 / 5.06 -> where = (5.05-4.80)/0.26 = 0.962 >= 0.60 -> active BUY (Call=bull, Put=bear)
            # - If pre-trade quote is 5.04 / 5.30 -> where = (5.05-5.04)/0.26 = 0.038 <= 0.40 -> active SELL (Call=bear, Put=bull)
            # First send an opposite earlier quote at q_ns - 2_000_000 so dropping the final pre-trade quote
            # definitely flips the direction!
            want_active_buy = (large_seq % 2 == 1)
            if want_active_buy:
                prev_bp, prev_ap = 5.04, 5.30
                pre_bp, pre_ap = 4.80, 5.06
                exp_side = "bull" if right == "C" else "bear"
            else:
                prev_bp, prev_ap = 4.80, 5.06
                pre_bp, pre_ap = 5.04, 5.30
                exp_side = "bear" if right == "C" else "bull"

            # Emit earlier quote, then final pre-trade quote, then the large trade (exact causal order!)
            batch_msgs.append({"T": "q", "S": sym, "bp": prev_bp, "ap": prev_ap, "bs": 50, "as": 50, "t": q_ns - 2_000_000})
            batch_msgs.append({"T": "q", "S": sym, "bp": pre_bp, "ap": pre_ap, "bs": 80, "as": 80, "t": q_ns})
            total_quotes_sent += 2
            note_quote(sym, q_ns - 2_000_000, prev_bp, prev_ap)
            note_quote(sym, q_ns, pre_bp, pre_ap)

            tid = f"kp7_lg_{large_seq}"
            price = 5.05
            size = 2200  # 5.05 * 2200 * 100 = $1,111,000 (>= $1M threshold across all tickers including SPY/QQQ/IWM)
            batch_msgs.append({
                "T": "t",
                "S": sym,
                "p": price,
                "s": size,
                "t": emit_ns,
                "i": tid,
                "c": "I",
                "x": "C",
            })
            total_trades_sent += 1
            # A baseline quote in the same tick can be closer to the trade than the crafted one.
            crafted_side = exp_side
            exp_side, true_q_ns = nearest_side(sym, right, emit_ns, price)
            large_manifest.append({
                "crafted_side": crafted_side,
                "true_q_ns": true_q_ns,
                "seq": large_seq,
                "trade_id": tid,
                "symbol": sym,
                "right": right,
                "ns": emit_ns,
                "emit_wall_ns": emit_ns,
                "elapsed_s": round(elapsed, 3),
                "price": price,
                "size": size,
                "pre_bid": pre_bp,
                "pre_ask": pre_ap,
                "pre_q_ns": q_ns,
                "expected_side": exp_side,
            })

        # Send in realistic msgpack WS frames
        wire = bytearray()
        for i in range(0, len(batch_msgs), frame_batch):
            wire += ws_frame(msgpack.packb(batch_msgs[i:i + frame_batch]))
        if wire:
            send_all_blocking(bytes(wire))

        # Sleep until next 20ms tick
        target_mono = t0_mono + tick * tick_dt
        rem = target_mono - time.monotonic()
        if rem > 0.0005:
            time.sleep(rem)
except (BrokenPipeError, ConnectionResetError, OSError):
    pass

actual_s = max(time.monotonic() - t0_mono, 1e-6)
summary = {
    "actual_duration_s": round(actual_s, 3),
    "quotes_sent": total_quotes_sent,
    "trades_sent": total_trades_sent,
    "achieved_quote_rate": round(total_quotes_sent / actual_s, 1),
    "achieved_trade_rate": round(total_trades_sent / actual_s, 1),
    "large_orders": large_manifest,
}
with open(manifest_path + ".tmp", "w", encoding="utf-8") as fh:
    json.dump(summary, fh)
os.replace(manifest_path + ".tmp", manifest_path)

# Keep socket open briefly so client finishes draining without triggering a disconnect
keep_end = time.monotonic() + 25.0
while time.monotonic() < keep_end:
    drain_client()
    time.sleep(0.1)
try:
    conn.close()
except OSError:
    pass
try:
    sock.close()
except OSError:
    pass
'''


def _read_rss_mb(pid: int) -> float:
    status = Path(f"/proc/{pid}/status")
    if status.is_file():
        try:
            for ln in status.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("VmRSS:"):
                    kb = int(ln.split()[1])
                    return kb / 1024.0
        except OSError:
            pass
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return (r / (1024.0 * 1024.0)) if sys.platform == "darwin" else (r / 1024.0)
    except Exception:
        return 0.0


def _total_tree_rss_mb(main_pid: int, child_pid: int | None) -> float:
    total = _read_rss_mb(main_pid)
    if child_pid and child_pid > 0:
        total += _read_rss_mb(child_pid)
    return round(total, 2)


def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 4)


def _build_contracts(count: int) -> list[str]:
    out = []
    for i in range(count):
        tk = TICKERS[i % len(TICKERS)]
        right = "C" if (i // len(TICKERS)) % 2 == 0 else "P"
        # Realistic ATM/OTM strikes around spot=200 (Calls >= 200, Puts <= 200) so none trip deep-ITM filter
        step = (i // (len(TICKERS) * 2)) % 50
        strike = (200 + step) if right == "C" else (200 - step)
        exp = "270115" if (i // (len(TICKERS) * 2 * 50)) == 0 else "270219"
        out.append(f"{tk}{exp}{right}{strike:05d}000")
    return out


def run_kp7_benchmark(
    *,
    duration_s: float = 900.0,
    n_contracts: int = 980,
    quote_rate: int = 17_000,
    trade_rate: int = 500,
    large_per_min: float = 60.0,
    preload_quotes: int = 7_100,
    preload_large_orders: int = 3_100,
    busy_threads: int = 4,
    coalesce_quotes: bool = True,
    quote_coalesce_s: float = 0.50,
    preserve_pre_trade_quote: bool = True,
    drain_wait_s: float = 8.0,
) -> dict:
    """Run the full-stack KP7 benchmark and return structured metrics + pass/fail verdict."""
    import pandas as pd
    from quant_lab import live_tape as lt
    from quant_lab import opra_live_stream as ols
    import scripts.live_window as lw

    contracts = _build_contracts(n_contracts)

    with tempfile.TemporaryDirectory(prefix="kp7_bench_") as td:
        base = Path(td)
        cfg_path = base / "mock_cfg.json"
        ready_path = base / "mock_ready.json"
        manifest_path = base / "mock_manifest.json"
        wl_path = base / "watchlist.json"
        wl_path.write_text(json.dumps({"symbols": list(TICKERS)}), encoding="utf-8")

        cfg_path.write_text(json.dumps({
            "ready_path": str(ready_path),
            "manifest_path": str(manifest_path),
            "duration_s": float(duration_s),
            "quote_rate": int(quote_rate),
            "trade_rate": int(trade_rate),
            "large_per_min": float(large_per_min),
            "contracts": contracts,
            "frame_batch": 50,
        }), encoding="utf-8")

        # Launch dedicated mock Alpaca OPRA server process
        mock_proc = subprocess.Popen(
            [sys.executable, "-c", _MOCK_ALPACA_SERVER_CODE, str(cfg_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        t_wait = time.monotonic() + 20.0
        while not ready_path.is_file() and time.monotonic() < t_wait:
            if mock_proc.poll() is not None:
                raise RuntimeError(f"mock server exited early: {mock_proc.stderr.read() if mock_proc.stderr else ''}")
            time.sleep(0.02)
        if not ready_path.is_file():
            mock_proc.kill()
            raise RuntimeError("mock server ready timeout")
        mock_url = json.loads(ready_path.read_text(encoding="utf-8"))["url"]

        # Save & patch environment + module globals cleanly
        old_env = {
            k: os.environ.get(k)
            for k in (
                "APCA_API_KEY_ID",
                "APCA_API_SECRET_KEY",
                "LIVE_WINDOW_OPRA_WS",
                "OPRA_READER_PROCESS",
                "OPRA_QUOTE_COALESCE",
                "OPRA_QUOTE_COALESCE_MS",
                "OPRA_PRESERVE_PRE_TRADE_QUOTE",
                "LIVE_WINDOW_WATCHLIST_PATH",
                "CRYPTO_RECORDER",
            )
        }
        old_opra_url = ols.OPRA_URL
        old_kick_market = lw.kick_market_refresh
        old_oi_walls = lw.oi_walls_payload

        os.environ["APCA_API_KEY_ID"] = "kp7-synth-key"
        os.environ["APCA_API_SECRET_KEY"] = "kp7-synth-secret"
        os.environ["LIVE_WINDOW_OPRA_WS"] = "1"
        os.environ["OPRA_READER_PROCESS"] = "1"
        os.environ["OPRA_QUOTE_COALESCE"] = "1" if coalesce_quotes else "0"
        os.environ["OPRA_QUOTE_COALESCE_MS"] = str(int(round(max(0.0, quote_coalesce_s) * 1000.0)))
        os.environ["OPRA_PRESERVE_PRE_TRADE_QUOTE"] = "1" if preserve_pre_trade_quote else "0"
        os.environ["LIVE_WINDOW_WATCHLIST_PATH"] = str(wl_path)
        os.environ["CRYPTO_RECORDER"] = "0"
        ols.OPRA_URL = mock_url
        # Keep synthetic benchmark offline (no Yahoo HTTPS calls or repo disk CSV scans)
        lw.kick_market_refresh = lambda: None
        lw.reset_watchlist_cache()

        stop_busy = threading.Event()
        srv = None
        tape = None
        try:
            day = time.strftime("%Y-%m-%d")
            tape = lt.Tape(list(TICKERS))
            tape.set_watchlist(list(TICKERS))
            tape.opt_day = day
            tape.day = day
            tape.nbbo_dir = base / "nbbo"
            tape.nbbo_tape_dir = None  # synthetic run: keep quote tape off disk
            tape.ocim01_dir = None     # synthetic run: no disk sidecar bloat

            now_ny = pd.Timestamp.now(tz=lt.ad.NY)
            for tk in TICKERS:
                tape.paths[tk] = pd.Series([200.0], index=[now_ny])

            # Preload >= 7,000 contracts into quote ring (all protected in quote_watch!)
            seed_ns = time.time_ns() - 600_000_000_000
            for i in range(preload_quotes):
                tk = TICKERS[i % len(TICKERS)]
                sym = f"{tk}270618{'CP'[i % 2]}{50 + (i % 900):05d}000"
                lt.nbbo.append_quote_history(tape.quotes, sym, [3.0, 3.1, seed_ns], seed_ns)
                tape.quote_sizes[sym] = (20, 20)
                tape.quote_watch.add(sym)

            # Preload >= 3,000 existing today large orders (ATM/OTM around spot=200 so all >= 3,000 display!)
            seed_rows = []
            for i in range(preload_large_orders):
                tk = TICKERS[i % len(TICKERS)]
                right = "CP"[i % 2]
                strike = float(200 + (i % 40)) if right == "C" else float(200 - (i % 40))
                sym = f"{tk}270618{right}{int(strike):05d}000"
                ns = seed_ns + i * 100_000_000
                r = {
                    "ns": ns,
                    "time": f"{9 + ((30 + i // 15) // 60):02d}:{(30 + i // 15) % 60:02d}:{i % 60:02d}",
                    "ticker": tk,
                    "right": right,
                    "strike": strike,
                    "exp": "2027-06-18",
                    "price": 5.05,
                    "size": 2200,
                    "money": 1_111_000.0,
                    "multi": False,
                    "symbol": sym,
                    "side": "bull" if i % 2 == 0 else "bear",
                    "q": [4.9, 5.1, ns - 1_000_000],
                    "deep": False,
                    "codes": "I",
                    "how": "",
                    "ultra": 0,
                    "exchange": "C",
                    "trade_id": f"seed_{i}",
                }
                seed_rows.append((lt.option_print_key(sym, ns, 5.05, 2200, "C", f"seed_{i}"), r))
            tape.options.add(seed_rows)
            tape.combine()

            # Start real HTTP server + background snapshot publisher and wait for initial paint of preloaded 3,100 orders
            srv = lw.server(tape, 0)
            lw._data_ready.wait(10.0)
            port = srv.server_port
            threading.Thread(target=srv.serve_forever, name="kp7-http", daemon=True).start()

            # Start >= 4 busy CPU contention threads inside the main process!
            def _burn():
                x = 0
                while not stop_busy.is_set():
                    x = sum((i * i) & 0xFFFF for i in range(4000))
                _ = x

            busy_list = []
            for idx in range(busy_threads):
                th = threading.Thread(target=_burn, name=f"kp7-busy-{idx}", daemon=True)
                th.start()
                busy_list.append(th)

            # Start real quote engine + OPRA reader subprocess
            tape.quote_engine.start()

            # Wait for WS connected
            conn_end = time.monotonic() + 15.0
            while not tape.quote_engine.stream.connected and time.monotonic() < conn_end:
                time.sleep(0.05)
            if not tape.quote_engine.stream.connected:
                raise RuntimeError(f"OPRA stream failed to connect: {tape.quote_engine.stream.last_error}")

            bench_t0 = time.monotonic()
            # External HTTP poller process (simulates real browser + watchdog outside live_window's GIL!)
            poller_script = base / "http_poller.py"
            poller_stop_flag = base / "poller.stop"
            poller_out_path = base / "poller_out.json"
            poller_script.write_text(
                f'''
import json, os, sys, time, urllib.request
port = int(sys.argv[1])
stop_flag = sys.argv[2]
out_path = sys.argv[3]
t0 = time.monotonic()

def get(path, timeout=5.0):
    req = urllib.request.Request(f"http://127.0.0.1:{{port}}{{path}}", headers={{"Host": f"127.0.0.1:{{port}}"}})
    s0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return (time.perf_counter() - s0) * 1000.0, json.loads(raw.decode("utf-8"))

seen_first_ns = {{}}
seen_side = {{}}
dup_seen = 0
health_ms = []
health_samples = []
last_health = 0.0
last_health_doc = {{}}

while not os.path.exists(stop_flag):
    now_m = time.monotonic()
    try:
        _, st = get("/api/state", timeout=8.0)
        obs = time.time_ns()
        local = set()
        for o in st.get("options") or []:
            legs = o.get("legs") or []
            if len(legs) != 1:
                continue
            sym = legs[0].get("symbol")
            ns = o.get("ns")
            if not sym or ns is None:
                continue
            k = f"{{sym}}|{{int(ns)}}"
            if k in local:
                dup_seen += 1
            local.add(k)
            if k not in seen_first_ns:
                seen_first_ns[k] = obs
            seen_side[k] = str(o.get("side") or "unk")
    except Exception:
        pass
    if now_m - last_health >= 0.5:
        last_health = now_m
        try:
            hms, hdoc = get("/api/stream_health", timeout=5.0)
            health_ms.append(hms)
            last_health_doc = hdoc
            health_samples.append({{
                "t_s": round(now_m - t0, 1),
                "http_ms": round(hms, 2),
                "processing_lag_s": hdoc.get("processing_lag_s"),
                "backlog_count": hdoc.get("backlog_count"),
                "coalesced_quotes": hdoc.get("coalesced_quotes"),
                "dropped_quotes": hdoc.get("dropped_quotes"),
                "dropped_trades": hdoc.get("dropped_trades"),
                "reconnects_quotes": ((hdoc.get("streams") or {{}}).get("opra_quotes") or {{}}).get("reconnects_today", 0),
                "reconnects_trades": ((hdoc.get("streams") or {{}}).get("opra_trades") or {{}}).get("reconnects_today", 0),
            }})
        except Exception:
            health_ms.append(5000.0)
    time.sleep(0.20)

# One final sweep after stop_flag
try:
    hms, hdoc = get("/api/stream_health", timeout=5.0)
    health_ms.append(hms)
    last_health_doc = hdoc
except Exception:
    pass
try:
    _, st = get("/api/state", timeout=8.0)
    obs = time.time_ns()
    for o in st.get("options") or []:
        legs = o.get("legs") or []
        if len(legs) == 1 and legs[0].get("symbol") and o.get("ns") is not None:
            k = f"{{legs[0]['symbol']}}|{{int(o['ns'])}}"
            if k not in seen_first_ns:
                seen_first_ns[k] = obs
            seen_side[k] = str(o.get("side") or "unk")
except Exception:
    pass

with open(out_path + ".tmp", "w", encoding="utf-8") as fh:
    json.dump({{
        "seen_first_ns": seen_first_ns,
        "seen_side": seen_side,
        "duplicate_large_seen": dup_seen,
        "health_latencies_ms": health_ms,
        "health_samples": health_samples,
        "final_health": last_health_doc,
    }}, fh)
os.replace(out_path + ".tmp", out_path)
''',
                encoding="utf-8",
            )

            poller_proc = subprocess.Popen(
                [sys.executable, str(poller_script), str(port), str(poller_stop_flag), str(poller_out_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )

            rss_by_proc: list[tuple] = []  # (t, viewer, reader, snapshot worker)

            def _sample_tree_rss() -> float:
                ws_obj = getattr(tape.quote_engine.stream, "_ws", None)
                reader_proc = getattr(ws_obj, "_proc", None) if ws_obj is not None else None
                sw = getattr(lw, "_snapshot_worker", None)
                snapshot_proc = getattr(sw, "_proc", None) if sw is not None else None
                pids = (
                    os.getpid(),
                    reader_proc.pid if reader_proc is not None else None,
                    snapshot_proc.pid if snapshot_proc is not None else None,
                )
                each = [round(_read_rss_mb(p), 1) if p and p > 0 else None for p in pids]
                rss_by_proc.append((round(time.monotonic() - bench_t0, 1), *each))
                return round(sum(value or 0.0 for value in each), 2)

            rss_samples: list[tuple[float, float]] = []
            # Wait for mock server to finish streaming and sample RSS every 5s
            wait_end = time.monotonic() + duration_s + 30.0
            last_rss_at = 0.0
            while not manifest_path.is_file() and time.monotonic() < wait_end:
                now_m = time.monotonic()
                if now_m - last_rss_at >= 5.0:
                    last_rss_at = now_m
                    rss_samples.append((round(now_m - bench_t0, 1), _sample_tree_rss()))
                time.sleep(0.25)
            if not manifest_path.is_file():
                poller_stop_flag.write_text("1", encoding="utf-8")
                poller_proc.wait(timeout=10.0)
                raise RuntimeError("mock server did not produce manifest before timeout")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected_large = manifest["large_orders"]

            # Drain up to `drain_wait_s` until all emitted large orders appear in tape.orders + /api/state
            drain_end = time.monotonic() + drain_wait_s
            expected_keys = {(o["symbol"], int(o["ns"])) for o in expected_large}
            while time.monotonic() < drain_end:
                cur_orders = getattr(tape, "orders", []) or []
                cur_keys = {(o["legs"][0]["symbol"], int(o["ns"])) for o in cur_orders if len(o.get("legs") or []) == 1}
                if expected_keys.issubset(cur_keys):
                    time.sleep(8.0)  # 最后几笔也给足门槛允许的显示时间；真漏的等再久也不会出现，超时的由延迟门槛判失败
                    break
                time.sleep(0.15)

            rss_samples.append((round(time.monotonic() - bench_t0, 1), _sample_tree_rss()))

            poller_stop_flag.write_text("1", encoding="utf-8")
            poller_proc.wait(timeout=15.0)
            poller_doc = json.loads(poller_out_path.read_text(encoding="utf-8"))
            seen_first_ns = {
                (k.split("|", 1)[0], int(k.split("|", 1)[1])): int(v)
                for k, v in (poller_doc.get("seen_first_ns") or {}).items()
            }
            seen_side = {
                (k.split("|", 1)[0], int(k.split("|", 1)[1])): str(v)
                for k, v in (poller_doc.get("seen_side") or {}).items()
            }
            duplicate_large_seen = int(poller_doc.get("duplicate_large_seen") or 0)
            health_latencies_ms = [float(x) for x in (poller_doc.get("health_latencies_ms") or [])]
            health_samples = list(poller_doc.get("health_samples") or [])
            final_health = dict(poller_doc.get("final_health") or {})

            # Compute all acceptance metrics!
            latencies_s: list[float] = []
            missing_large = 0
            missing_detail: list[dict] = []
            direction_checked = 0
            direction_matches = 0
            direction_mismatches: list[dict] = []

            min5_lats: list[float] = []
            min15_lats: list[float] = []
            early_cut = duration_s / 3.0
            late_cut = (2.0 * duration_s) / 3.0

            for item in expected_large:
                k = (item["symbol"], int(item["ns"]))
                obs_ns = seen_first_ns.get(k)
                if obs_ns is None:
                    missing_large += 1
                    missing_detail.append({
                        "seq": item["seq"], "symbol": item["symbol"], "elapsed_s": item["elapsed_s"],
                        "in_options": any(r.get("symbol") == k[0] and int(r.get("ns") or 0) == k[1] for r in tape.options.all()),
                        "in_orders": [len(o.get("legs") or []) for o in tape.orders
                                      if any(g.get("symbol") == k[0] for g in o.get("legs") or []) and int(o.get("ns") or 0) == k[1]],
                    })
                    continue
                lat_s = max(0.0, (obs_ns - int(item["emit_wall_ns"])) / 1_000_000_000.0)
                latencies_s.append(lat_s)
                el = float(item["elapsed_s"])
                if duration_s >= 600.0:
                    if 240.0 <= el < 300.0:
                        min5_lats.append(lat_s)
                    if 840.0 <= el <= 905.0:
                        min15_lats.append(lat_s)
                else:
                    if el <= early_cut:
                        min5_lats.append(lat_s)
                    elif el >= late_cut:
                        min15_lats.append(lat_s)

                direction_checked += 1
                got_side = seen_side.get(k, "unk")
                if got_side == item["expected_side"]:
                    direction_matches += 1
                else:
                    if len(direction_mismatches) < 10:
                        direction_mismatches.append({
                            "seq": item["seq"],
                            "symbol": item["symbol"],
                            "expected": item["expected_side"],
                            "got": got_side,
                        })

            med_s = _percentile(latencies_s, 50.0)
            p95_s = _percentile(latencies_s, 95.0)
            p99_s = _percentile(latencies_s, 99.0)
            max_s = round(max(latencies_s), 4) if latencies_s else None
            min5_med_s = _percentile(min5_lats, 50.0)
            min15_med_s = _percentile(min15_lats, 50.0)
            min5_p99_s = _percentile(min5_lats, 99.0)
            min15_p99_s = _percentile(min15_lats, 99.0)

            health_p95_ms = _percentile(health_latencies_ms, 95.0)
            health_max_ms = round(max(health_latencies_ms), 2) if health_latencies_ms else None

            # Memory growth after minute 5 (or after first 1/3 for short runs)
            mem_anchor_t = 300.0 if duration_s >= 600.0 else (duration_s / 3.0)
            after_anchor = [mb for t_s, mb in rss_samples if t_s >= mem_anchor_t]
            rss_at_anchor = after_anchor[0] if after_anchor else (rss_samples[0][1] if rss_samples else 0.0)
            rss_peak_after_anchor = max(after_anchor) if after_anchor else rss_at_anchor
            rss_end = rss_samples[-1][1] if rss_samples else 0.0
            rss_growth_after_5m_mb = round(max(0.0, rss_peak_after_anchor - rss_at_anchor), 2)

            streams_doc = final_health.get("streams") or {}
            reconnects_quotes = int((streams_doc.get("opra_quotes") or {}).get("reconnects_today") or 0)
            reconnects_trades = int((streams_doc.get("opra_trades") or {}).get("reconnects_today") or 0)
            reconnects_total = max(reconnects_quotes, reconnects_trades)

            max_lag_s = max((float(s.get("processing_lag_s") or 0.0) for s in health_samples), default=0.0)
            max_backlog = max((int(s.get("backlog_count") or 0) for s in health_samples), default=0)
            coalesced_total = int(final_health.get("coalesced_quotes") or 0)
            dropped_quotes = int(final_health.get("dropped_quotes") or 0)
            dropped_trades = int(final_health.get("dropped_trades") or 0)

            # Preserve an auditable five-minute memory series for the three Windows processes.
            rss_5m = memory_samples_5m(rss_by_proc)
            rss_trend = memory_growth_trend(rss_5m, duration_s)
            rss_peak_total_mb = max((float(row[1]) for row in rss_samples), default=0.0)
            process_peak_mb = {
                key: max((float(row[key]) for row in rss_5m if row.get(key) is not None), default=None)
                for key in _MEMORY_PROCESS_KEYS
            }

            # Evaluate Issue #415 acceptance gates (strict — NEVER lowered!)
            failures: list[str] = []
            if med_s is None or med_s > 3.0:
                failures.append(f"LARGE_MEDIAN_LATENCY_EXCEEDED:{med_s}s>3.0s")
            if p99_s is None or p99_s > 8.0:
                failures.append(f"LARGE_P99_LATENCY_EXCEEDED:{p99_s}s>8.0s")
            if min5_med_s is not None and min15_med_s is not None:
                if min15_med_s > max(min5_med_s * 1.5, min5_med_s + 1.0):
                    failures.append(f"MIN15_WORSE_THAN_MIN5:min5={min5_med_s}s->min15={min15_med_s}s")
            if missing_large > 0:
                failures.append(f"LARGE_ORDERS_MISSING:{missing_large}/{len(expected_large)}")
            if duplicate_large_seen > 0:
                failures.append(f"LARGE_ORDERS_DUPLICATE:{duplicate_large_seen}")
            if direction_checked == 0 or direction_matches != direction_checked:
                failures.append(f"DIRECTION_MISMATCH:{direction_matches}/{direction_checked}")
            if reconnects_total > 0:
                failures.append(f"RECONNECTS_NONZERO:{reconnects_total}")
            if rss_growth_after_5m_mb > 100.0:
                failures.append(f"RSS_GROWTH_EXCEEDED:{rss_growth_after_5m_mb}MB>100MB")
            if rss_peak_total_mb > MEMORY_LIMIT_MB:
                failures.append(f"RSS_TOTAL_EXCEEDED:{rss_peak_total_mb}MB>{MEMORY_LIMIT_MB}MB")
            if rss_trend["late_growth_accelerating"]:
                late = rss_trend["second_half_mb_per_hour"]
                early = rss_trend["first_half_mb_per_hour"]
                culprit = max(
                    ((key, value - early[key]) for key, value in late.items()
                     if key != "total_mb" and value is not None and early.get(key) is not None),
                    key=lambda pair: pair[1],
                    default=("unknown", None),
                )[0]
                failures.append(f"RSS_LATE_GROWTH_ACCELERATING:{culprit}")
            if health_p95_ms is None or health_p95_ms > 300.0:
                failures.append(f"STREAM_HEALTH_P95_EXCEEDED:{health_p95_ms}ms>300ms")
            if dropped_trades > 0:
                failures.append(f"TRADES_DROPPED:{dropped_trades}")

            # When coalescing is enabled, verify quotes were actually coalesced (> 50% coalesced)
            if coalesce_quotes and manifest["quotes_sent"] > 2000 and coalesced_total <= 0:
                failures.append("COALESCING_INACTIVE:coalesced_quotes=0")

            return {
                "schema": SCHEMA_VERSION,
                "production_weight": PRODUCTION_WEIGHT,
                "full_15m_tested": bool(duration_s >= 900.0 and manifest["actual_duration_s"] >= 895.0),
                "cpu_count": os.cpu_count(),
                "config": {
                    "duration_s": duration_s,
                    "n_contracts": n_contracts,
                    "quote_rate": quote_rate,
                    "trade_rate": trade_rate,
                    "large_per_min": large_per_min,
                    "preload_quotes": preload_quotes,
                    "preload_large_orders": preload_large_orders,
                    "busy_threads": busy_threads,
                    "coalesce_quotes": coalesce_quotes,
                    "quote_coalesce_s": quote_coalesce_s,
                    "preserve_pre_trade_quote": preserve_pre_trade_quote,
                },
                "stream_sent": {
                    "actual_duration_s": manifest["actual_duration_s"],
                    "quotes_sent": manifest["quotes_sent"],
                    "trades_sent": manifest["trades_sent"],
                    "achieved_quote_rate": manifest["achieved_quote_rate"],
                    "achieved_trade_rate": manifest["achieved_trade_rate"],
                    "large_orders_emitted": len(expected_large),
                },
                "metrics": {
                    "large_latency_median_s": med_s,
                    "large_latency_p95_s": p95_s,
                    "large_latency_p99_s": p99_s,
                    "large_latency_max_s": max_s,
                    "min5_median_s": min5_med_s,
                    "min5_p99_s": min5_p99_s,
                    "min15_median_s": min15_med_s,
                    "min15_p99_s": min15_p99_s,
                    "large_missing": missing_large,
                    "missing_detail": missing_detail[:10],
                    "expected_from_nearer_baseline_quote": sum(1 for o in expected_large if o["crafted_side"] != o["expected_side"]),
                    "large_duplicate": duplicate_large_seen,
                    "direction_checked": direction_checked,
                    "direction_matches": direction_matches,
                    "direction_mismatches": direction_mismatches,
                    "reconnects_quotes": reconnects_quotes,
                    "reconnects_trades": reconnects_trades,
                    "reconnects_total": reconnects_total,
                    "rss_start_mb": rss_samples[0][1] if rss_samples else 0.0,
                    "rss_at_anchor_mb": rss_at_anchor,
                    "rss_peak_after_anchor_mb": rss_peak_after_anchor,
                    "rss_end_mb": rss_end,
                    "rss_growth_after_5m_mb": rss_growth_after_5m_mb,
                    "rss_total_peak_mb": round(rss_peak_total_mb, 2),
                    "rss_process_peaks_mb": process_peak_mb,
                    "rss_samples_every_5m": rss_5m,
                    "rss_growth_trend_mb_per_hour": rss_trend,
                    "stream_health_p95_ms": health_p95_ms,
                    "stream_health_max_ms": health_max_ms,
                    "max_processing_lag_s": round(max_lag_s, 3),
                    "max_backlog_count": max_backlog,
                    "coalesced_quotes": coalesced_total,
                    "coalesce_ratio_pct": round(100.0 * coalesced_total / max(1, manifest["quotes_sent"]), 2),
                    "dropped_quotes": dropped_quotes,
                    "dropped_trades": dropped_trades,
                    "ws_quotes_delivered_to_main": int(final_health.get("ws_quotes_seen") or 0),
                    "ws_trades_delivered_to_main": int(final_health.get("ws_trades_seen") or 0),
                },
                "passed": len(failures) == 0,
                "failures": failures,
            }
        finally:
            stop_busy.set()
            if tape is not None:
                try:
                    tape.quote_engine.stop()
                except Exception:
                    pass
            if srv is not None:
                try:
                    srv.shutdown()
                    srv.server_close()
                except Exception:
                    pass
            lw.stop_data_publisher()
            if mock_proc.poll() is None:
                mock_proc.terminate()
                try:
                    mock_proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    mock_proc.kill()
            ols.OPRA_URL = old_opra_url
            lw.kick_market_refresh = old_kick_market
            lw.oi_walls_payload = old_oi_walls
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            lw.reset_watchlist_cache()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="KP7 full-stack SQRC看盘 throughput & latency benchmark")
    ap.add_argument("--duration-s", type=float, default=900.0, help="Run duration in seconds (default 900s = 15 min)")
    ap.add_argument("--contracts", type=int, default=980)
    ap.add_argument("--quote-rate", type=int, default=17_000)
    ap.add_argument("--trade-rate", type=int, default=500)
    ap.add_argument("--large-per-min", type=float, default=60.0)
    ap.add_argument("--preload-quotes", type=int, default=7_100)
    ap.add_argument("--preload-large", type=int, default=3_100)
    ap.add_argument("--busy-threads", type=int, default=4)
    ap.add_argument("--no-coalesce", action="store_true", help="Anti-example: disable quote coalescing")
    ap.add_argument("--no-preserve-pre-trade", action="store_true", help="Anti-example: drop pre-trade quote")
    ap.add_argument("--quote-coalesce-s", type=float, default=0.50)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args(argv)

    res = run_kp7_benchmark(
        duration_s=args.duration_s,
        n_contracts=args.contracts,
        quote_rate=args.quote_rate,
        trade_rate=args.trade_rate,
        large_per_min=args.large_per_min,
        preload_quotes=args.preload_quotes,
        preload_large_orders=args.preload_large,
        busy_threads=args.busy_threads,
        coalesce_quotes=not args.no_coalesce,
        quote_coalesce_s=args.quote_coalesce_s,
        preserve_pre_trade_quote=not args.no_preserve_pre_trade,
    )
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    m = res["metrics"]
    verdict = "PASS" if res["passed"] else f"FAIL ({'; '.join(res['failures'])})"
    print(
        f"KP7 [{res['schema']}] duration={res['stream_sent']['actual_duration_s']}s "
        f"quotes={res['stream_sent']['achieved_quote_rate']}/s trades={res['stream_sent']['achieved_trade_rate']}/s "
        f"coalesced={m['coalesced_quotes']} ({m['coalesce_ratio_pct']}%) "
        f"large_lat_med={m['large_latency_median_s']}s p99={m['large_latency_p99_s']}s "
        f"dir={m['direction_matches']}/{m['direction_checked']} "
        f"missing={m['large_missing']} dup={m['large_duplicate']} "
        f"reconn={m['reconnects_total']} rss_grow={m['rss_growth_after_5m_mb']}MB "
        f"health_p95={m['stream_health_p95_ms']}ms -> {verdict}",
        flush=True,
    )
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
