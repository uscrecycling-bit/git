"""电脑上的实时大单窗口：python scripts/live_window.py

- 只在本机 127.0.0.1 打开；手机要看就经用户自己的 Tailscale 转发（windows/window-phone.ps1），不公开；只读行情，不下单，不存盘。
- 需要环境变量 APCA_API_KEY_ID / APCA_API_SECRET_KEY（由 windows/window.ps1 从本机加密文件读取）。
- 页面关掉 10 分钟后自动退出（开了手机访问则盘中不退出）。--demo 用假数据看样子；--check 用真实数据跑一遍，只打印笔数。
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import hmac
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
os.environ.setdefault("APCA_REALTIME", "1")

from quant_lab import live_monitor as lm  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab import option_sides as sides  # noqa: E402

PORT, IDLE = 8765, 600
EXTRA, EXCLUDE = ["AMZN", "IWM", "AVGO", "GLD", "IVE", "SGOV"], {"BIL", "PANW", "SPX", "NDX"}  # 指数没有股票成交


def focus() -> list[str]:
    p = ROOT / "focus.txt"
    return [w for line in p.read_text(encoding="utf-8").splitlines() for w in re.findall(r"[A-Z.]+", line.split("#")[0])] if p.is_file() else []


def dark_names() -> list[str]:
    return [s for s in dict.fromkeys(lm.INDEXES + lm.OPTIONS + focus() + EXTRA) if s not in EXCLUDE]


class Demo:
    """假数据：看样子和自动测试用。组合识别和完整单子走真的程序。"""

    def __init__(self):
        self.tape, self.n = lt.Tape(dark_names()), 0
        self.tape.opt_day = self.tape.day = time.strftime("%Y-%m-%d")
        for _ in range(40):
            self.tick()

    def tick(self):
        self.n += 1
        ns, clock, side = time.time_ns() + self.n, time.strftime("%H:%M:%S"), random.choice(["bull", "bear", "mid", "unk"])
        if self.n % 2 == 0:
            t, size, price = random.choice(dark_names()), random.choice([12_000, 28_000, 140_000]), 500.0
            row = {"ns": ns, "time": clock, "ticker": t, "price": price, "size": size, "money": price * size, "when": "", "side": side, "q": (499.98, 500.04), "ultra": lt.ultra("dark", t, price * size)}
            self.tape.dark.add([((t, ns, price, size), row)])
            return
        t, size, multi, found = random.choice(lm.OPTIONS), random.choice([800, 2400, 6000]), self.n % 3 == 0, []
        for strike, price, word in ((500, 25.0, side), (520, 14.0, {"bull": "bear", "bear": "bull"}.get(side, side)))[:2 if multi else 1]:
            row = {"ns": ns, "time": clock, "ticker": t, "right": "C", "strike": strike, "exp": "2027-01-15", "price": price, "size": size, "money": price * size * 100, "multi": multi,
                   "symbol": f"{t}270115C{strike * 1000:08d}", "side": word, "q": {"bull": [price - 0.4, price], "bear": [price, price + 0.4]}.get(word, [price - 0.2, price + 0.2]), "deep": False, "how": "", "ultra": lt.ultra("option", t, price * size * 100)}
            found.append(((row["symbol"], ns, price, size), row))
        self.tape.options.add(found)

    def card(self, number: int) -> dict:
        return self.tape.card(number)

    def dark_ticket(self, number: int) -> str:
        return self.tape.dark_ticket(number)

    def state(self):
        self.tick()
        self.tape.made = (-1, 0.0)
        return self.tape.state() | {"day": "演示", "option_day": "演示", "option_live": True, "live": True, "index": [{"ticker": x, "price": 100.0, "chg": 0.004} for x in lt.TOP],
                                    "lag": 2.1, "option_ready": True, "dark_ready": "", "stale": False}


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
                state = source.state() | {"version": hashlib.sha256(page.read_bytes()).hexdigest()[:12]}  # 换了新版，开着的页面自己刷新
                return self.reply(200, "application/json", json.dumps(state, ensure_ascii=False, separators=(",", ":")).encode())
            if got := re.fullmatch(r"/card/(\d{1,9})", self.path):
                return self.reply(200, "application/json", json.dumps(source.card(int(got[1])), ensure_ascii=False).encode())
            if got := re.fullmatch(r"/dark/(\d{1,9})", self.path):
                return self.reply(200, "text/plain; charset=utf-8", source.dark_ticket(int(got[1])).encode())
            return self.reply(404, "text/plain", b"")

        def reply(self, code, kind, body):
            self.send_response(code)
            if len(body) > 2000 and "gzip" in (self.headers.get("Accept-Encoding") or ""):  # 手机用流量看时省一大半
                body = gzip.compress(body, 3)
                self.send_header("Content-Encoding", "gzip")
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


GIT, DATA = "repos/uscrecycling-bit/git", "repos/uscrecycling-bit/sqrc-data"


def open_sealed(blob: bytes) -> dict:
    """解开 GitHub 盘中录制（openssl enc 格式）；电脑上不一定有 openssl，所以用 Python 解。"""
    from cryptography.hazmat.primitives import padding
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    word = hmac.new(os.environ["APCA_API_SECRET_KEY"].encode(), b"option-sides-v1", hashlib.sha256).hexdigest().encode()
    k = hashlib.pbkdf2_hmac("sha256", word, blob[8:16], 100000, 48)
    d = Cipher(algorithms.AES(k[:32]), modes.CBC(k[32:])).decryptor()
    u = padding.PKCS7(128).unpadder()
    try:
        plain = d.update(blob[16:]) + d.finalize()
        return json.loads(u.update(plain) + u.finalize())
    except ValueError:
        raise ValueError("这台电脑的 Alpaca 钥匙和 GitHub 上的不同，盘中方向用窗口自己记的") from None


def connect_github(tape) -> None:
    """用电脑上已登录的 GitHub 工具读私库存档和盘中录制；没有登录也能用，只是不对账。"""
    exe = next((p for p in (r"C:\Program Files\GitHub CLI\gh.exe",) if Path(p).is_file()), shutil.which("gh"))
    if not exe:
        return
    flag = {"creationflags": 0x08000000} if os.name == "nt" else {}

    def call(*args) -> bytes | None:
        r = subprocess.run([exe, "api", *args], capture_output=True, timeout=120, **flag)
        if r.returncode == 0:
            return r.stdout
        if b"HTTP 404" in r.stderr:
            return None
        code = re.search(rb"HTTP \d+", r.stderr)
        raise ValueError("GitHub 读取失败 " + (code[0].decode() if code else "（没网或登录过期）"))

    opened: dict[int, dict] = {}  # 下载过的不再下载

    def snapshots(day: str) -> dict:
        out, done = {"quotes": {}}, set()  # 同一次录制的同一班，最新一份已包含前面的，只下载最新的
        et = lt.pd.Timestamp.now(tz=lt.ad.NY)
        now = et.strftime("%H%M") if day == str(et.date()) else "2400"
        for snap in reversed([x for x in sides.SNAPS if x <= now]):
            got = json.loads(call(f"{GIT}/actions/artifacts?name={sides.artifact(day, snap)}") or b"{}")
            for a in got.get("artifacts", []):
                run = a.get("workflow_run") or {}
                shift = (run.get("id"), snap <= "1250")
                if a["expired"] or run.get("head_branch") != "main" or shift in done:
                    continue
                if a["id"] not in opened:
                    with zipfile.ZipFile(io.BytesIO(call(f"{GIT}/actions/artifacts/{a['id']}/zip"))) as f:
                        opened.clear() if len(opened) > 6 else None
                        opened[a["id"]] = open_sealed(f.read("sides.enc"))["quotes"]
                done.add(shift)
                out["quotes"] = opened[a["id"]] | out["quotes"]
        return out
    tape.archive = lambda box, day: call(f"{DATA}/contents/{box}/{day}.csv", "-H", "Accept: application/vnd.github.raw")
    tape.snapshots = snapshots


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
    if tape.archive:
        tape.sync()
        print("对账：", tape.option_sync, "；", tape.dark_sync)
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
        connect_github(source)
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
