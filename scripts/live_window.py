"""电脑上的实时大单窗口：python scripts/live_window.py

- 只在本机 127.0.0.1 打开；手机要看就经用户自己的 Tailscale 转发（windows/window-phone.ps1），不公开；只读行情，不下单，不存盘。
- 需要环境变量 APCA_API_KEY_ID / APCA_API_SECRET_KEY（由 windows/window.ps1 从本机加密文件读取）。
- 页面关掉 10 分钟后自动退出（开了手机访问则盘中不退出）。--demo 用假数据看样子；--check 用真实数据跑一遍，只打印笔数。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
os.environ.setdefault("APCA_REALTIME", "1")

from quant_lab import live_monitor as lm  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402

PORT, IDLE = 8765, 600
EXTRA, EXCLUDE = ["AMZN", "IWM", "AVGO", "GLD", "IVE", "SGOV"], {"BIL", "PANW", "SPX", "NDX"}  # 指数没有股票成交


def focus() -> list[str]:
    p = ROOT / "focus.txt"
    return [w for line in p.read_text(encoding="utf-8").splitlines() for w in re.findall(r"[A-Z.]+", line.split("#")[0])] if p.is_file() else []


def dark_names() -> list[str]:
    return [s for s in dict.fromkeys(lm.INDEXES + lm.OPTIONS + focus() + EXTRA) if s not in EXCLUDE]


class Demo:
    """假数据：看样子和自动测试用。"""

    def __init__(self):
        self.rows, self.n = {"options": [], "dark": []}, 0
        for _ in range(40):
            self.tick()

    def tick(self):
        self.n += 1
        kind = "options" if self.n % 2 else "dark"
        t = random.choice(lm.OPTIONS if kind == "options" else dark_names())
        money = random.choice([1.2e6, 2.4e6, 6e6, 1.3e7] if kind == "options" else [6e6, 1.4e7, 6.2e7])
        row = {"id": self.n, "time": time.strftime("%H:%M:%S"), "ticker": t, "price": 12.5, "size": 1000, "money": money, "side": random.choice(["bull", "bear", "mid", "unk"]),
               "ultra": lt.ultra("option" if kind == "options" else "dark", t, money), "multi": self.n % 3 == 0, "right": "C", "strike": 500, "exp": "2027-01-15", "when": ""}
        self.rows[kind].insert(0, row)

    def state(self):
        self.tick()

        def total(rows):
            return [{"ticker": r["ticker"], "n": 1, "money": r["money"], "bull": r["money"], "bear": 0, "mid": 0, "unk": 0, "ultra": 0} for r in rows[:8]]
        return {"day": "演示", "option_day": "演示", "option_live": True, "now": time.strftime("%H:%M:%S"), "live": True, "index": [{"ticker": s, "price": 100.0, "chg": 0.004} for s in lt.TOP], "top": lt.TOP,
                "options": self.rows["options"][:300], "dark": self.rows["dark"][:300], "option_total": total(self.rows["options"]), "dark_total": total(self.rows["dark"]),
                "errors": [], "lag": 2.1, "option_ready": True, "dark_ready": "", "stale": False}


def hosts(port: int) -> set[str]:
    """允许的网址：本机，加上用户自己 Tailscale 网络里的这台电脑（手机用，WINDOW_HOST 由 window.ps1 给）。"""
    mine = os.environ.get("WINDOW_HOST", "").strip(". ").lower()
    names = {"127.0.0.1", "localhost"} | ({mine, mine.split(".")[0]} if mine else set())
    return {f"{n}:{port}" for n in names}


def server(source, port: int) -> ThreadingHTTPServer:
    page = ROOT / "scripts" / "live_window.html"  # 每次重读：更新页面不用重启程序

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.server.last = time.time()
            if self.headers.get("Host") not in hosts(self.server.server_port):
                return self.reply(403, "text/plain", b"")  # 防止别的网页借域名读到
            if self.path == "/":
                return self.reply(200, "text/html; charset=utf-8", page.read_bytes())
            if self.path == "/data":
                return self.reply(200, "application/json", json.dumps(source.state(), ensure_ascii=False).encode())
            return self.reply(404, "text/plain", b"")

        def reply(self, code, kind, body):
            self.send_response(code)
            for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store", "X-Frame-Options": "DENY",
                         "X-Content-Type-Options": "nosniff", "Cross-Origin-Resource-Policy": "same-origin"}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    s = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    s.last = time.time()
    return s


def github_token() -> None:
    """有登录过的 GitHub 工具，就能读 GitHub 录到的报价，补上窗口打开之前的方向；没有也能用。"""
    if os.name != "nt" or os.environ.get("GITHUB_TOKEN"):
        return
    try:
        flag = {"creationflags": 0x08000000}
        gh = next((p for p in (r"C:\Program Files\GitHub CLI\gh.exe",) if Path(p).is_file()), "gh")
        token = subprocess.run([gh, "auth", "token"], capture_output=True, text=True, timeout=20, check=True, **flag).stdout.strip()
        os.environ["PATH"] += r";C:\Program Files\Git\usr\bin"
        os.environ |= {"GITHUB_TOKEN": token, "GITHUB_REPOSITORY": "uscrecycling-bit/git"}
    except (OSError, subprocess.SubprocessError):
        pass


def check(tape, minutes: float) -> int:
    end, last = time.time() + minutes * 60, ""
    t0 = time.time()
    while time.time() < end:
        time.sleep(5)
        s = tape.state()
        line = f"期权 {sum(b['n'] for b in s['option_total'])} 笔 {len(s['option_total'])} 只，暗池 {sum(b['n'] for b in s['dark_total'])} 笔 {len(s['dark_total'])} 只，大盘 {len(s['index'])} 只"
        if line != last:
            print(f"{time.time() - t0:.0f} 秒：{line}；待补暗池 {s['dark_ready'] or '无'}；出错环节 {s['errors'] or '无'}", flush=True)
            last = line
        if not s["dark_ready"] and s["option_total"] and len(tape.known) == len(tape.premium) and not s["errors"]:
            break
    s = tape.state()
    print("出错原因：", dict(tape.err) or "无", "；热门合约", len(tape.premium), flush=True)
    return 0 if s["option_total"] and s["dark_total"] and s["index"] and not s["dark_ready"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--check", type=float, default=0, metavar="分钟")
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args()
    if a.demo:
        source = Demo()
    else:
        source = lt.Tape(dark_names())
        github_token()
        if a.check:
            source.start(threading.Event())
            return check(source, a.check)
    s = server(source, a.port)  # 先占端口：已经开着一个就直接退出，不重复取数
    if not a.demo:
        source.start(threading.Event())
    threading.Thread(target=s.serve_forever, daemon=True).start()
    print(f"窗口地址 http://127.0.0.1:{s.server_port}", flush=True)
    phone = bool(os.environ.get("WINDOW_HOST")) and not a.demo  # 手机也要看：盘中一直开着
    while time.time() - s.last < IDLE or (phone and source.active()):
        time.sleep(5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
