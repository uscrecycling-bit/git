"""收了一整天以后重启：走真的录制、存盘、读回、画面子进程和网页服务，确认单子都在、画面在动。

每次安装前必跑。规模可用 SQRC_RESTART_ORDERS / SQRC_RESTART_LEGS 加大。"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.ocim_v3.recording import MULTI_LEG_CODES  # noqa: E402

NY = "America/New_York"
ORDERS = int(os.environ.get("SQRC_RESTART_ORDERS", "3000"))
LEGS = int(os.environ.get("SQRC_RESTART_LEGS", "12000"))


def new_tape(folder, day):
    bounds = (pd.Timestamp(f"{day} 00:00", tz=NY), pd.Timestamp(f"{day} 23:59:59", tz=NY))
    t = lt.Tape(["SPY", "QQQ"])
    t.reset_stock(day, bounds)
    t.reset_option(day, bounds)
    t.ocim01_dir = folder / "ocim01"
    t.nbbo_dir = folder / "nbbo"
    t.dark_dir = folder / "dark"
    t.multi = set(MULTI_LEG_CODES)
    return t


def test_restart_after_a_full_day_shows_every_order_and_keeps_moving(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_WATCHLIST_PATH", str(tmp_path / "wl.json"))
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    monkeypatch.setattr(lw, "current_watchlist", lambda: ["SPY", "QQQ"])
    day = pd.Timestamp.now(tz=NY).strftime("%Y-%m-%d")
    code, start = sorted(MULTI_LEG_CODES)[0], time.time_ns() - 3_600_000_000_000
    start = max(start, pd.Timestamp(f"{day} 00:00:01", tz=NY).value)
    trades = []
    for i in range(ORDERS + LEGS):
        big = i < ORDERS
        multi = not big or i % 3 == 0
        ns = start + (i if big else (i - ORDERS) % ORDERS) * (3_400_000_000_000 // ORDERS) + (0 if big else 1_000_000)
        price, size = (5.0, 2200 + i % 50) if big else (0.5, 20 + i % 40)
        strike = 600 + i % 200
        trades.append({"symbol": f"{'SPY' if i % 2 else 'QQQ'}300118{'C' if i % 4 < 2 else 'P'}{strike * 1000:08d}", "price": price,
                       "size": size, "premium": price * size * 100, "codes": [code] if multi else ["I"], "time": ns, "exchange": "C",
                       "trade_id": str(i)})
    open_start = pd.Timestamp(f"{day} 09:30", tz=NY).value
    peak = []
    for i in range(40):
        ns = open_start + i * 30_000_000_000
        combo = i % 2 == 0
        peak.append({
            "symbol": f"SPY300118{'C' if combo else 'P'}{(610 + i) * 1000:08d}",
            "price": 6.0,
            "size": 2400,
            "premium": 6.0 * 2400 * 100,
            "codes": [code] if combo else ["I"],
            "time": ns,
            "exchange": "C",
            "trade_id": f"open-{i}",
        })
        if combo:
            peak.append({
                "symbol": f"SPY300118P{(610 + i) * 1000:08d}",
                "price": 5.5,
                "size": 2400,
                "premium": 5.5 * 2400 * 100,
                "codes": [code],
                "time": ns + 1_000_000,
                "exchange": "C",
                "trade_id": f"open-{i}-leg",
            })
    trades.extend(peak)
    first = new_tape(tmp_path, day)
    for i in range(0, len(trades), 2000):
        first.record_ocim01_trades(trades[i:i + 2000], received_at=trades[i]["time"])
    first.persist_ocim01_sidecar(force=True)

    again = new_tape(tmp_path, day)  # 重启
    assert again.load_ocim01_sidecar(day) >= ORDERS
    again.restore_option_prints_from_ocim01()
    want = len(again.options.rows)
    assert want >= ORDERS * 0.99
    again.combine()
    single = [o for o in again.orders if len(o["legs"]) == 1][0]
    single.update(multi=True, name="Call Spread", lean="Bearish", side="bear")  # 真实遇到过的坏单
    single.pop("line", None)

    srv = lw.server(again, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(path):
        return json.loads(op.open(f"http://127.0.0.1:{srv.server_port}{path}", timeout=10).read())
    try:
        end = time.time() + 30
        while time.time() < end and len(get("/data")["options"]) < len(again.orders):
            time.sleep(0.3)
        got = get("/data")
        assert len(got["options"]) == len(again.orders) > ORDERS * 0.5
        assert any(len(row.get("legs") or []) > 1 or row.get("multi") for row in got["options"]), "重放结果里没有组合单"
        open_end = pd.Timestamp(f"{day} 10:00", tz=NY).value
        assert any(open_start <= int(row.get("ns") or 0) < open_end for row in got["options"]), "重放结果里没有开盘高峰的单"
        clock = got["now"]
        time.sleep(5)
        health = get("/api/stream_health")
        assert get("/data")["now"] != clock, "画面时间没走"
        assert health["page_age_s"] < 5 and health["page_error"] == "" and health["bad_orders"] == 0
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()
