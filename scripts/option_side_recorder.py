"""盘中录期权大单成交时的买卖价（option-sides.yml 里跑）。

python scripts/option_side_recorder.py --until 12:50 --out sides.enc   录制
python scripts/option_side_recorder.py --wait 10:12                    等到这个时刻（美东）
python scripts/option_side_recorder.py --gate                          今天是否开市
python scripts/option_side_recorder.py --check                         只测连接：登录并订阅，收到确认就退出
python scripts/option_side_recorder.py --handoff 12:35                 等上午班结束（或到这个时刻）再放行下午班

订阅全市场期权成交；名单内单笔 ≥100 万美元的一出现，马上取该合约最新买卖价。只读行情，不碰账户。
日志公开：只写状态和条数，不写代码、价格。
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_monitor as lm  # noqa: E402
from quant_lab import option_flow as of  # noqa: E402
from quant_lab import option_sides as sides  # noqa: E402
from quant_lab import sip_sessions as ss  # noqa: E402

URL = "wss://stream.data.alpaca.markets/v1beta1/opra"
ROOTS = {r for t in lm.OPTIONS for r in lm.ROOTS.get(t, (t,))}


def at(hhmm: str) -> pd.Timestamp:
    return pd.Timestamp.now(tz=ad.NY).normalize() + pd.Timedelta(f"{hhmm}:00")


def wanted(msg: dict) -> bool:
    if msg.get("T") != "t" or msg["p"] * msg["s"] * 100 < lm.OPT_MIN:
        return False
    m = of.OCC.match(msg["S"])
    return bool(m and m[1] in ROOTS)


class Recorder:
    def __init__(self, out: Path):
        self.out, self.quotes, self.spans, self.lock = out, {}, [], threading.Lock()
        self.pool = ThreadPoolExecutor(16)
        self.missed = 0
        if out.exists():  # 程序中途退出后重启：接着已录的往下录
            old = sides.unseal(out.read_bytes())
            self.quotes, self.spans = old["quotes"], old["spans"]

    def quote(self, symbol: str, ns: int, price: float, size: float) -> None:
        try:
            r = lm.session().get(f"{of.BASE}/quotes/latest", params={"symbols": symbol, "feed": "opra"}, headers=ad._headers(), timeout=5)
            r.raise_for_status()
            q = r.json()["quotes"][symbol]
            row = [q["bp"], q["ap"], sides.trade_ns(q["t"])]
        except Exception:  # 取不到就留空，图上是 ❓
            self.missed += 1
            return
        with self.lock:
            self.quotes[sides.key(symbol, ns, price, size)] = row

    def handle(self, messages: list[dict]) -> None:
        for m in messages:
            if wanted(m):
                self.pool.submit(self.quote, m["S"], m["t"].to_unix_nano(), m["p"], m["s"])

    def save(self) -> None:
        with self.lock:
            state = {"quotes": dict(self.quotes), "spans": [list(s) for s in self.spans]}
        tmp = self.out.with_suffix(".tmp")
        tmp.write_bytes(sides.seal(state))
        tmp.replace(self.out)

    def stream(self, until: pd.Timestamp | None) -> None:
        """until=None：只确认能登录和订阅。"""
        import msgpack
        import websocket

        ws = websocket.create_connection(URL, header=["Content-Type: application/msgpack"], timeout=30)
        try:
            def read():
                return msgpack.unpackb(ws.recv())

            def expect(kind: str):
                got = read()
                if any(m.get("T") == "error" for m in got) or not any(m.get("T") == kind for m in got):
                    raise ConnectionError(f"错误码 {next((m.get('code') for m in got if m.get('T') == 'error'), '未知')}")
            expect("success")
            ws.send_binary(msgpack.packb({"action": "auth", "key": os.environ["APCA_API_KEY_ID"], "secret": os.environ["APCA_API_SECRET_KEY"]}))
            expect("success")
            ws.send_binary(msgpack.packb({"action": "subscribe", "trades": ["*"]}))
            expect("subscription")
            if until is None:
                return
            clock = lambda: pd.Timestamp.now(tz=ad.NY).strftime("%H:%M:%S")  # noqa: E731
            span = [clock(), clock()]
            with self.lock:
                self.spans.append(span)
            print(f"{span[0]} 已连接", flush=True)
            while pd.Timestamp.now(tz=ad.NY) < until:
                try:
                    self.handle(read())
                except websocket.WebSocketTimeoutException:  # 30 秒没有成交：开盘前正常，用 ping 确认还连着
                    ws.ping()
                span[1] = clock()
        finally:
            ws.close()

    def run(self, until: pd.Timestamp) -> None:
        done = threading.Event()

        def saver():
            while not done.wait(5):
                self.save()
        t = threading.Thread(target=saver, daemon=True)
        t.start()
        while pd.Timestamp.now(tz=ad.NY) < until:
            try:
                self.stream(until)
            except Exception as exc:  # 断线重连；中断期间的单子是 ❓。只写错误类型，不写内容
                print(f"断线 {type(exc).__name__}{'：' + str(exc) if type(exc) is ConnectionError else ''}", flush=True)
                time.sleep(3)
        self.pool.shutdown(wait=True)
        done.set()
        t.join()
        self.save()
        print(f"结束：录到 {len(self.quotes)} 笔，取报价失败 {self.missed} 笔", flush=True)


def handoff(limit: pd.Timestamp) -> bool:
    """上午班提前结束（出错）返回 True，下午班立刻接手；否则等到 limit，让下午班先把环境装好。"""
    import requests

    url = f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}/jobs"
    while pd.Timestamp.now(tz=ad.NY) < limit:
        try:
            jobs = requests.get(url, headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"}, timeout=30).json()["jobs"]
            if any(j["name"] == "am" and j["status"] == "completed" for j in jobs):
                return True
        except Exception as exc:
            print(f"查询失败 {type(exc).__name__}", file=sys.stderr, flush=True)
        time.sleep(30)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--until")
    ap.add_argument("--wait")
    ap.add_argument("--start", default="09:25")
    ap.add_argument("--handoff")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--out", default="sides.enc")
    a = ap.parse_args()
    if a.gate:
        now = pd.Timestamp.now(tz=ad.NY)
        day = str(now.date())
        bounds = next(iter(ss.session_schedule(day, day).values()), None)
        print(f"open={'true' if bounds and now < bounds[1] else 'false'}\nday={day}")
        return 0
    if a.check:
        Recorder(Path(a.out)).stream(None)
        print("连接、登录、订阅全部成功")
        return 0
    if a.handoff:
        print(f"early={str(handoff(at(a.handoff))).lower()}")
        return 0
    if a.wait:
        time.sleep(max(0.0, (at(a.wait) + pd.Timedelta(seconds=8) - pd.Timestamp.now(tz=ad.NY)).total_seconds()))
        return 0
    start = at(a.start)
    time.sleep(max(0.0, (start - pd.Timestamp.now(tz=ad.NY)).total_seconds()))
    Recorder(Path(a.out)).run(at(a.until))
    return 0


if __name__ == "__main__":
    sys.exit(main())
