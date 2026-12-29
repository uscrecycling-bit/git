"""KP1 synthetic load measurements. Not a production installer.

Prints JSON with achieved rates, p99 write latency, loss, RSS.
Observation only. Does not connect to live markets.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab.kp1_io import count_stream_lines, override_now_et, _orjson
from quant_lab.kp1_recorder import MEMORY_CAP_BYTES, Kp1Recorder, current_rss_bytes

ET = ZoneInfo("America/New_York")
BASE_NS = int(datetime(2026, 12, 29, 10, 0, tzinfo=ET).timestamp() * 1_000_000_000)
SYMBOL = "SPY270115C00600000"


def _trade(i: int) -> dict:
    return {
        "symbol": SYMBOL,
        "price": 10.05,
        "size": 20,
        "execution_ts": BASE_NS + i,
        "exchange": "A",
        "trade_id": f"M{i}",
        "source": "synthetic",
        "received_at": BASE_NS + i + 5,
    }


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def run_paced(root: Path, n: int, rate: float, preload: int = 0) -> dict:
    rec = Kp1Recorder(root, quiesce_s=60, fsync_every=64)
    rec.io.collect_latencies = True
    rec.on_quote({
        "symbol": SYMBOL, "bid": 10.0, "ask": 10.1,
        "quote_ts": BASE_NS - 10_000_000, "received_at": BASE_NS - 9_000_000,
    })
    for i in range(preload):
        rec.on_trade(_trade(i))
    rec.flush()
    rec.io.write_latencies_ms.clear()
    t0 = time.perf_counter()
    nxt = t0
    interval = 1.0 / rate
    behind = 0
    for i in range(n):
        now = time.perf_counter()
        if now < nxt:
            time.sleep(nxt - now)
        elif now - nxt > 0.05:
            behind += 1
        rec.submit_trade(_trade(preload + i))
        nxt += interval
    ingest_elapsed = time.perf_counter() - t0
    rec.flush()
    durable_elapsed = time.perf_counter() - t0
    lats = list(rec.io.write_latencies_ms)
    rec.close()
    written = count_stream_lines(root, "ocim01")
    expected = preload + n
    return {
        "n": n,
        "rate_target": rate,
        "preload": preload,
        "ingest_elapsed_s": round(ingest_elapsed, 3),
        "durable_elapsed_s": round(durable_elapsed, 3),
        "catchup_s": round(max(0.0, durable_elapsed - ingest_elapsed), 3),
        "behind_events": behind,
        "written": written,
        "expected": expected,
        "lost": expected - written,
        "p50_write_ms": round(_pct(lats, 50), 3),
        "p99_write_ms": round(_pct(lats, 99), 3),
        "max_write_ms": round(max(lats) if lats else 0.0, 3),
        "rss_bytes": current_rss_bytes(),
        "rss_cap_bytes": MEMORY_CAP_BYTES,
        "rss_ok": current_rss_bytes() < MEMORY_CAP_BYTES,
    }


def run_restart(root: Path, n: int = 500) -> dict:
    script = ROOT / "scripts" / "kp1_recorder.py"
    ready = root / "ready.json"
    proc = subprocess.Popen(
        [sys.executable, str(script), "--root", str(root), "--feed", "stdin",
         "--ready-file", str(ready), "--quiesce-s", "30", "--now-et", "2026-12-29T10:30"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(ROOT),
    )
    deadline = time.time() + 20
    while time.time() < deadline and not ready.is_file():
        time.sleep(0.05)
    assert proc.stdin is not None
    for i in range(n):
        proc.stdin.write((json.dumps({"kind": "trade", **_trade(i)}) + "\n").encode())
    proc.stdin.write(b"FLUSH\n")
    proc.stdin.flush()
    deadline = time.time() + 15
    while time.time() < deadline and count_stream_lines(root, "ocim01") < n:
        time.sleep(0.05)
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=10)
    after_kill = count_stream_lines(root, "ocim01")
    ready2 = root / "ready2.json"
    t0 = time.perf_counter()
    proc2 = subprocess.Popen(
        [sys.executable, str(script), "--root", str(root), "--feed", "stdin",
         "--ready-file", str(ready2), "--quiesce-s", "30", "--now-et", "2026-12-29T10:30"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(ROOT),
    )
    deadline = time.time() + 60
    while time.time() < deadline and not ready2.is_file():
        time.sleep(0.05)
    recover_s = time.perf_counter() - t0
    assert proc2.stdin is not None
    for i in range(n):
        proc2.stdin.write((json.dumps({"kind": "trade", **_trade(i)}) + "\n").encode())
    proc2.stdin.close()
    proc2.wait(timeout=20)
    final = count_stream_lines(root, "ocim01")
    return {
        "n": n,
        "after_kill": after_kill,
        "recover_s": round(recover_s, 3),
        "final": final,
        "lost": n - after_kill,
        "duplicates": final - n,
        "recover_ok": recover_s <= 60 and after_kill == n and final == n,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--full-targets", action="store_true")
    args = parser.parse_args()
    override_now_et(datetime(2026, 12, 29, 10, 30, tzinfo=ET))
    out = {
        "clock": "2026-12-29T10:30 America/New_York",
        "synthetic": True,
        "write_latency_definition": "trade arrival -> write()+flush() returned, milliseconds",
        "batch_window_ms": 5,
        "fsync_interval_ms": 300,
        "kill9_loss_window": "at most lines not yet write()+flush()'d; under target load that is the <=5 ms batch",
        "json_encoder": "orjson" if _orjson is not None else "stdlib",
    }
    with tempfile.TemporaryDirectory() as d:
        out["restart"] = run_restart(Path(d), 400)
    specs = [
        ("normal_1000", 1000, 20 if args.quick else (300 if args.full_targets else 60), 0),
        ("peak_3000", 3000, 15 if args.quick else (300 if args.full_targets else 30), 0),
        ("burst_10000", 10000, 5 if args.quick else 60, 0),
        ("preload_50k", 1000, 10 if args.quick else 30, 50_000),
    ]
    for name, rate, seconds, preload in specs:
        n = int(rate * seconds)
        with tempfile.TemporaryDirectory() as d:
            out[name] = run_paced(Path(d), n, rate, preload=preload)
            out[name]["seconds"] = seconds
    print(json.dumps(out, indent=2))
    override_now_et(None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
