"""Open-peak and full-day replay for the split 看盘 processes.

Synthetic feed only. No Alpaca calls, no raw ticks written to the repo.
Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.kanpan_runtime import MEMORY_CAP_MB, rss_mb
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0
ET = ZoneInfo("America/New_York")
DAY = "2026-12-29"
STARTUP_WAIT_LIMIT_S = 8.0
MIN_POLL_AFTER_READY_S = 4.0
BURST_CLIENTS = 30
BURST_LIMIT_MS = 2000.0


def open_bounds(day: str = DAY) -> tuple[int, int]:
    start = datetime(int(day[:4]), int(day[5:7]), int(day[8:10]), 9, 25, tzinfo=ET)
    end = datetime(int(day[:4]), int(day[5:7]), int(day[8:10]), 9, 45, tzinfo=ET)
    return int(start.timestamp() * 1_000_000_000), int(end.timestamp() * 1_000_000_000)


def write_open_feed(path: Path, *, volume: int = 1, trades_1x: int = 2400, day: str = DAY) -> dict:
    """09:25-09:45 window. volume multiplies trade and quote counts."""
    start, end = open_bounds(day)
    n = int(trades_1x) * int(volume)
    span = max(1, end - start)
    path.parent.mkdir(parents=True, exist_ok=True)
    large = 0
    quotes = 0
    with path.open("w", encoding="utf-8") as fh:
        for i in range(n):
            ts = start + (i * span) // max(1, n)
            symbol = f"{'SPY' if i % 2 == 0 else 'QQQ'}261231{'C' if i % 4 < 2 else 'P'}{(600 + i % 20) * 1000:08d}"
            # Quote arrives 200 ms before the trade.
            fh.write(json.dumps({
                "kind": "quote",
                "symbol": symbol,
                "bid": 4.8,
                "ask": 5.0,
                "quote_ts": ts - 200_000_000,
            }, separators=(",", ":")) + "\n")
            quotes += 1
            big = i % 6 == 0
            price, size = (5.0, 2200) if big else (0.5, 8)
            if big:
                large += 1
            fh.write(json.dumps({
                "kind": "trade",
                "symbol": symbol,
                "underlying": "SPY" if i % 2 == 0 else "QQQ",
                "price": price,
                "size": size,
                "premium": price * size * 100,
                "time": ts,
                "trade_id": f"{volume}-{i}",
                "multi": False,
            }, separators=(",", ":")) + "\n")
            if i % 40 == 0:
                fh.write(json.dumps({
                    "kind": "dark",
                    "symbol": "SPY" if i % 2 == 0 else "QQQ",
                    "price": 600.0 if i % 3 else 599.9,
                    "size": 2000,
                    "money": 1_200_000,
                    "bid": 599.9,
                    "ask": 600.1,
                    "time": ts,
                    "trade_id": f"d{volume}-{i}",
                }, separators=(",", ":")) + "\n")
    return {"trades": n, "quotes": quotes, "large_trades": large, "volume": volume}


def _get(url: str, timeout: float = 2.0) -> tuple[float, dict | None]:
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return (time.perf_counter() - t0) * 1000.0, body
    except Exception:
        return (time.perf_counter() - t0) * 1000.0, None


def _last_trading_day(day: str) -> str:
    from datetime import datetime, timedelta
    from quant_lab.m01_m02_report import NYSE_HOLIDAYS

    cursor = datetime.strptime(day, "%Y-%m-%d") - timedelta(days=1)
    for _ in range(12):
        stamp = cursor.strftime("%Y-%m-%d")
        if cursor.weekday() < 5 and stamp not in NYSE_HOLIDAYS:
            return stamp
        cursor -= timedelta(days=1)
    return cursor.strftime("%Y-%m-%d")


def _history_burst(port: int, day: str, clients: int = BURST_CLIENTS) -> dict:
    import concurrent.futures

    path = f"/api/history?day={day}"

    def one(_n: int) -> tuple[float, bool]:
        ms, body = _get(f"http://127.0.0.1:{port}{path}", timeout=3.0)
        return ms, body is not None and not body.get("error")

    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
        rows = list(pool.map(one, range(clients)))
    times = [ms for ms, _ok in rows]
    return {
        "history_day": day,
        "burst_clients": clients,
        "burst_max_ms": round(max(times), 2) if times else None,
        "burst_ok": bool(rows) and all(ok and ms <= BURST_LIMIT_MS for ms, ok in rows),
        "burst_slow": [{"path": path, "ms": round(ms, 2)} for ms, ok in rows if (not ok) or ms > BURST_LIMIT_MS],
    }


def _burst(port: int, day: str, clients: int = BURST_CLIENTS) -> dict:
    """Hit the page, /data, and today's history from many clients at once."""
    import concurrent.futures

    paths = ("/", "/data", f"/api/history?day={day}")
    jobs = [paths[i % len(paths)] for i in range(clients)]

    def one(path: str) -> tuple[str, float, bool]:
        if path == "/":
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3.0) as resp:
                    body = resp.read()
                ms = (time.perf_counter() - t0) * 1000.0
                return path, ms, bool(body)
            except Exception:
                return path, (time.perf_counter() - t0) * 1000.0, False
        ms, body = _get(f"http://127.0.0.1:{port}{path}", timeout=3.0)
        return path, ms, body is not None

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
        rows = list(pool.map(one, jobs))
    times = [ms for _path, ms, _ok in rows]
    return {
        "burst_clients": clients,
        "burst_max_ms": round(max(times), 2) if times else None,
        "burst_ok": bool(rows) and all(ok and ms <= BURST_LIMIT_MS for _path, ms, ok in rows),
        "burst_slow": [
            {"path": path, "ms": round(ms, 2)}
            for path, ms, ok in rows
            if (not ok) or ms > BURST_LIMIT_MS
        ],
    }


def run_split(feed: Path, root: Path, port: int, day: str = DAY, seconds: float = 12.0) -> dict:
    import subprocess

    stop = root / "health" / "stop"
    env = os.environ.copy()
    env["SQRC_KANPAN_DATA"] = str(root)
    env["SQRC_KANPAN_SPLIT"] = "1"
    env["SQRC_KANPAN_REPLAY"] = "1"
    env["CRYPTO_RECORDER"] = "0"
    env["PYTHONUTF8"] = "1"
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts" / "kanpan_launcher.py"),
         "--day", day, "--port", str(port), "--root", str(root),
         "--feed", str(feed), "--stop-file", str(stop)],
        cwd=str(ROOT),
        env=env,
    )
    lat = []
    stalls = []
    startup_gaps = []
    t0 = time.time()
    last_ok = t0
    started = False
    ready_at = None
    open_gap = False
    deadline = t0 + seconds
    last_count = -1
    stable_since = t0
    page = None
    try:
        while time.time() < deadline:
            ms, body = _get(f"http://127.0.0.1:{port}/data", timeout=2.0)
            lat.append(ms)
            now = time.time()
            if body is None:
                gap = now - last_ok
                if gap > 2.0:
                    # One outage counts once. Before the first /data it is startup
                    # wait. After ready, a gap over 2s is a real UI stall and fails.
                    bucket = stalls if started else startup_gaps
                    if open_gap and bucket:
                        bucket[-1] = round(gap, 2)
                    else:
                        bucket.append(round(gap, 2))
                        open_gap = True
            else:
                open_gap = False
                if not started:
                    ready_at = now
                started = True
                last_ok = now
                count = int(body.get("option_count") or 0)
                if count != last_count:
                    last_count = count
                    stable_since = now
            # Keep polling for a minimum time after the first /data, even if the index is stable.
            polled_enough = ready_at is not None and now - ready_at >= MIN_POLL_AFTER_READY_S
            if polled_enough and last_count > 0 and now - stable_since > 1.5 and now > deadline - seconds + 3:
                break
            time.sleep(0.05)
        burst = _burst(port, day) if started else {"burst_clients": BURST_CLIENTS, "burst_max_ms": None, "burst_ok": False, "burst_slow": []}
        history_day = _last_trading_day(day)
        history_burst = _history_burst(port, history_day) if started else {
            "history_day": history_day, "burst_max_ms": None, "burst_ok": False, "burst_slow": [],
        }
        ms, health = _get(f"http://127.0.0.1:{port}/api/stream_health", timeout=2.0)
        lat.append(ms)
        _, page = _get(f"http://127.0.0.1:{port}/data", timeout=2.0)
    finally:
        stop.parent.mkdir(parents=True, exist_ok=True)
        stop.write_text("stop", encoding="utf-8")
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.terminate()
    lat_sorted = sorted(lat)
    def pct(p):
        if not lat_sorted:
            return None
        return round(lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * p))], 2)
    hearts = {}
    for role in ("collector", "compute", "ui"):
        path = root / "health" / f"{role}.json"
        try:
            hearts[role] = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            hearts[role] = {}
    spool = root / "spool" / day / "events.jsonl"
    persisted = 0
    if spool.is_file():
        persisted = sum(1 for line in spool.read_text(encoding="utf-8").splitlines() if line.strip())
    return {
        "p50_ms": pct(0.50),
        "p99_ms": pct(0.99),
        "max_ms": round(max(lat), 2) if lat else None,
        "samples": len(lat),
        "stalls_over_2s": len(stalls),
        "post_ready_stalls_s": stalls,
        "startup_wait_s": None if ready_at is None else round(ready_at - t0, 2),
        "startup_wait_limit_s": STARTUP_WAIT_LIMIT_S,
        "startup_gaps_over_2s": startup_gaps,
        "ready": bool(started),
        "burst_clients": burst.get("burst_clients"),
        "burst_max_ms": burst.get("burst_max_ms"),
        "burst_ok": bool(burst.get("burst_ok")),
        "burst_slow": burst.get("burst_slow") or [],
        "history_day": history_burst.get("history_day"),
        "history_burst_max_ms": history_burst.get("burst_max_ms"),
        "history_burst_ok": bool(history_burst.get("burst_ok")),
        "history_burst_slow": history_burst.get("burst_slow") or [],
        "option_count": last_count,
        "persisted_rows": persisted,
        "health_ok": bool(health and health.get("ok")),
        "page_version": (page or {}).get("version") or "",
        "rss_mb": {role: (hearts.get(role) or {}).get("rss_mb") for role in hearts},
        "dropped_trades": (hearts.get("collector") or {}).get("dropped_trades"),
        "caps_mb": MEMORY_CAP_MB,
        "launcher_rss_mb": None if rss_mb() is None else round(rss_mb(), 1),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import tempfile

    parser = argparse.ArgumentParser()
    parser.add_argument("--volume", type=int, default=1)
    parser.add_argument("--trades", type=int, default=2400)
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    tmp = Path(tempfile.mkdtemp(prefix="kanpan-open-"))
    feed = tmp / "feed.jsonl"
    meta = write_open_feed(feed, volume=args.volume, trades_1x=args.trades)
    result = run_split(feed, tmp / "data", args.port, seconds=args.seconds)
    result["feed"] = meta
    blob = json.dumps(result, ensure_ascii=False, indent=2)
    print(blob)
    if args.out:
        Path(str(args.out).strip('"')).write_text(blob, encoding="utf-8")
    dropped = int(result.get("dropped_trades") or 0)
    # Never serving /data is a failed trial even if no post-ready stall was counted.
    wait = result.get("startup_wait_s")
    if (not result.get("ready") or int(result.get("stalls_over_2s") or 0) > 0
            or dropped > 0 or not result.get("health_ok")
            or wait is None or float(wait) > STARTUP_WAIT_LIMIT_S
            or not result.get("burst_ok") or not result.get("history_burst_ok")):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
