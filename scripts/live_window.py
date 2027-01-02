"""电脑上的 SQRC看盘 窗口：python scripts/live_window.py

- 只在本机 127.0.0.1 打开；手机要看就经用户自己的 Tailscale 转发（windows/window-phone.ps1），不公开；只读行情，不下单。成交前盘口和 OCIM 分类写本机 `data/live_window/nbbo/`，不改原始 CSV。
- 需要环境变量 APCA_API_KEY_ID / APCA_API_SECRET_KEY（由 windows/window.ps1 从本机加密文件读取）。
- 页面关掉 10 分钟后自动退出（开了手机访问则盘中不退出）。--demo 用假数据看样子；--check 用真实数据跑一遍，只打印笔数。
"""
from __future__ import annotations

import argparse
import bisect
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
if os.environ.get("SQRC_ALPACA_TIER", "").strip().lower() not in {"free", "basic", "iex"}:
    os.environ.setdefault("APCA_REALTIME", "1")

from quant_lab import live_monitor as lm  # noqa: E402
from quant_lab import live_tape as lt  # noqa: E402
from quant_lab.live_monitor import (  # noqa: E402
    crypto_large_order_threshold,
    dark_pool_large_order_threshold,
    dark_pool_unusual_threshold,
    option_large_order_threshold,
    option_unusual_threshold,
)
from quant_lab import live_flow_view as fv  # noqa: E402
from quant_lab.dpim_resolve import attach_dpim as dpim_attach  # noqa: E402
from quant_lab import live_chart as lchart  # noqa: E402
from quant_lab import option_sides as sides  # noqa: E402
from quant_lab.crypto_live import (  # noqa: E402
    crypto_recorder_python,
    empty_crypto_payload,
    read_latest_payload,
    recorder_running,
)

PERSPECTIVE_ROOT = (ROOT / "scripts" / "vendor" / "perspective").resolve()
_HALT = threading.Event()
_HTTPD = None
PERSPECTIVE_PREFIX = "/vendor/perspective/"
PERSPECTIVE_TYPES = {
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".wasm": "application/wasm",
    ".md": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}


def page_version() -> str:
    """HTML plus Perspective and chart stamps; phones reload when any of them change."""
    digest = hashlib.sha256()
    page = ROOT / "scripts" / "live_window.html"
    try:
        digest.update(page.read_bytes())
    except Exception:  # noqa: BLE001
        return ""
    stamp = PERSPECTIVE_ROOT / "VERSION"
    try:
        digest.update(stamp.read_bytes())
    except Exception:  # noqa: BLE001
        pass
    try:
        digest.update(lchart.page_version_bytes(ROOT))
    except Exception:  # noqa: BLE001
        pass
    return digest.hexdigest()[:12]


def perspective_asset(url_path: str) -> tuple[str, bytes] | None:
    """Serve a vendored Perspective file. Rejects path escape and unknown types."""
    path = (url_path or "").split("?", 1)[0]
    if not path.startswith(PERSPECTIVE_PREFIX):
        return None
    rel = path[len(PERSPECTIVE_PREFIX):]
    if not rel or rel.startswith("/") or ".." in Path(rel).parts:
        return None
    target = (PERSPECTIVE_ROOT / rel).resolve()
    try:
        target.relative_to(PERSPECTIVE_ROOT)
    except ValueError:
        return None
    kind = PERSPECTIVE_TYPES.get(target.suffix.lower())
    if not kind or not target.is_file():
        return None
    return kind, target.read_bytes()


try:
    from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT as OCIM_V3_WEIGHT
    HAS_OCIM_V3 = OCIM_V3_WEIGHT == 0.0
except Exception:  # pragma: no cover - older standalone Windows installs
    OCIM_V3_WEIGHT = 0.0
    HAS_OCIM_V3 = False

PORT, IDLE = 8765, 600
EXTRA, EXCLUDE = ["AMZN", "IWM", "AVGO", "GLD", "IVE", "SGOV"], {"BIL", "PANW", "SPX", "NDX"}  # 指数没有股票成交
DEFAULT_WATCHLIST = ["QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH"]
TICKER_RE = re.compile(r"^[A-Z0-9.-]{1,10}$")
WATCHLIST_MAX = 40
_watch_lock = threading.RLock()
_watch: dict = {"symbols": None, "path": None, "custom": False}
_watch_source = None


def focus() -> list[str]:
    p = ROOT / "focus.txt"
    return [w for line in p.read_text(encoding="utf-8").splitlines() for w in re.findall(r"[A-Z.]+", line.split("#")[0])] if p.is_file() else []


def watchlist_path(root=ROOT) -> Path:
    env = os.environ.get("LIVE_WINDOW_WATCHLIST_PATH", "").strip()
    return Path(env) if env else Path(root) / "data" / "live_window" / "watchlist.json"


def normalize_ticker(raw) -> str:
    """去空白、转大写；不合格返回空字符串。"""
    t = str(raw or "").strip().upper()
    return t if TICKER_RE.fullmatch(t) else ""


def _clean_symbols(raw) -> list[str]:
    out = []
    for item in raw or []:
        t = normalize_ticker(item)
        if t and t not in out:
            out.append(t)
        if len(out) >= WATCHLIST_MAX:
            break
    return out


def _read_watchlist_file(path: Path) -> list[str] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    raw = doc.get("symbols") if isinstance(doc, dict) else doc
    got = _clean_symbols(raw if isinstance(raw, list) else [])
    return got or None


def atomic_write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def reset_watchlist_cache() -> None:
    with _watch_lock:
        _watch["symbols"] = None
        _watch["path"] = None
        _watch["custom"] = False


def current_watchlist() -> list[str]:
    path = watchlist_path()
    with _watch_lock:
        if _watch["symbols"] is not None and _watch["path"] == str(path):
            return list(_watch["symbols"])
        loaded = _read_watchlist_file(path)
        symbols = loaded if loaded else list(DEFAULT_WATCHLIST)
        _watch.update(symbols=list(symbols), path=str(path), custom=bool(loaded))
        return list(symbols)


def dark_names() -> list[str]:
    return [s for s in current_watchlist() if s not in EXCLUDE]


def option_watch_names() -> list[str]:
    return [s for s in current_watchlist() if "/" not in s]


def bind_watchlist_source(source) -> None:
    global _watch_source
    _watch_source = source
    apply_watchlist(source)


def apply_watchlist(source=None) -> None:
    src = source if source is not None else _watch_source
    if src is None:
        return
    names = current_watchlist()
    tape = src.tape if isinstance(src, Demo) else src
    if hasattr(tape, "set_watchlist"):
        tape.set_watchlist(names)
    elif hasattr(tape, "dark_names"):
        tape.dark_names = dark_names()


def watchlist_payload() -> dict:
    symbols = current_watchlist()
    with _watch_lock:
        custom = bool(_watch["custom"])
    return {"symbols": symbols, "default": list(DEFAULT_WATCHLIST), "custom": custom, "count": len(symbols)}


def _commit_watchlist(symbols: list[str]) -> dict:
    symbols = _clean_symbols(symbols) or list(DEFAULT_WATCHLIST)
    path = watchlist_path()
    atomic_write_json(path, {"symbols": symbols})
    with _watch_lock:
        _watch.update(symbols=list(symbols), path=str(path), custom=True)
    apply_watchlist()
    refresh_data_snapshot_now()
    return watchlist_payload() | {"ok": True}


def add_watch_symbol(raw) -> tuple[int, dict]:
    t = normalize_ticker(raw)
    if not t:
        return 400, {"ok": False, "error": "invalid", "symbols": current_watchlist()}
    cur = current_watchlist()
    if t in cur:
        return 200, watchlist_payload() | {"ok": True, "duplicate": True, "added": t}
    if len(cur) >= WATCHLIST_MAX:
        return 400, {"ok": False, "error": "full", "symbols": cur}
    return 200, _commit_watchlist(cur + [t]) | {"added": t}


def remove_watch_symbol(raw) -> tuple[int, dict]:
    t = normalize_ticker(raw)
    if not t:
        return 400, {"ok": False, "error": "invalid", "symbols": current_watchlist()}
    cur = current_watchlist()
    if t not in cur:
        return 200, watchlist_payload() | {"ok": True, "missing": True, "removed": t}
    if len(cur) <= 1:
        return 400, {"ok": False, "error": "last", "symbols": cur}
    return 200, _commit_watchlist([s for s in cur if s != t]) | {"removed": t}


def reset_watchlist() -> dict:
    path = watchlist_path()
    try:
        if path.is_file():
            path.unlink()
    except OSError:
        pass
    with _watch_lock:
        _watch.update(symbols=list(DEFAULT_WATCHLIST), path=str(path), custom=False)
    apply_watchlist()
    refresh_data_snapshot_now()
    return watchlist_payload() | {"ok": True, "reset": True}


def filter_watchlist_state(state: dict) -> dict:
    allow = set(current_watchlist())

    def keep(row):
        return str((row or {}).get("ticker") or "").upper() in allow

    out = dict(state)
    for key in ("options", "dark", "option_total", "dark_total"):
        if isinstance(out.get(key), list):
            out[key] = [r for r in out[key] if keep(r)]
    out["watchlist"] = current_watchlist()
    return out


class Demo:
    """假数据：看样子和自动测试用。组合识别（含 O02 V2.3.1）、盘口延迟、Vol/OI 和完整单子走真的程序。"""

    SPOTS = {"SPY": 595.0, "QQQ": 518.0, "IWM": 226.0, "SMH": 252.0, "TSLA": 432.0, "SPCX": 42.0,
             "NVDA": 140.0, "AAPL": 252.0, "MSFT": 438.0, "META": 608.0, "AMZN": 228.0, "AVGO": 240.0,
             "SPX": 5950.0, "NDX": 21400.0, "VST": 145.0, "INTC": 21.0}

    def __init__(self):
        import pandas as pd
        self.tape, self.n = lt.Tape(dark_names()), 0
        self.tape.set_watchlist(current_watchlist())
        self.tape.opt_day = self.tape.day = time.strftime("%Y-%m-%d")
        now_ny = pd.Timestamp.now(tz=lt.ad.NY)
        for s, px in self.SPOTS.items():
            if s not in lm.INDEX_PROXY:
                self.tape.paths[s] = pd.Series([px], index=[now_ny])
        self.tape.ratio = {"SPX": 10.0, "NDX": 41.3}
        for _ in range(40):
            self.tick()
        self.samples()  # 两笔固定样本：一笔 ≥1000 万的异常大单，一笔其他条件都满足但不到 1000 万
        self.repeats()  # 固定样本：TSLA 同一张 Put 连打 3 笔 → 连击 x3
        self.polish()  # 固定样本：追价连击、砸盘连击、SPX 箱式借贷、暗池延迟上报
        self.opening_rules()  # 固定样本：确认开仓、宽价差、EWMA兜底
        self.uw_demo()  # 演示：当日到期的 SPX / SPY / QQQ 大单，给 0DTE 和报警列表看

    def _quote_for(self, price: float, word: str, ns: int, mode: str) -> list:
        if mode == "no_quote":
            return [None, None, None]
        if mode == "stale":
            return [round(price - 0.4, 2), round(price, 2), ns - 6_500_000_000]
        lag_ns = random.choice([45, 120, 260, 480]) * 1_000_000
        q_ns = None if mode == "no_ts" else (ns - lag_ns)
        if word == "bull":
            return [round(max(0.05, price - 0.4), 2), round(price, 2), q_ns]
        if word == "bear":
            return [round(price, 2), round(price + 0.4, 2), q_ns]
        return [round(max(0.05, price - 0.2), 2), round(price + 0.2, 2), q_ns]

    def tick(self):
        self.n += 1
        ns, clock, side = time.time_ns() + self.n * 1_000_000, time.strftime("%H:%M:%S"), random.choice(["bull", "bear", "mid", "unk"])
        if self.n % 2 == 0:
            names = dark_names() or ["SPY"]
            t, size = random.choice(names), random.choice([12_000, 28_000, 140_000])
            base = self.SPOTS.get(t, 500.0)
            price = round(base * random.choice([0.985, 0.992, 1.0, 1.0, 1.006, 1.012]) + random.choice([-0.03, 0, 0.02]), 2)  # 几个价位，演示暗池关键价位
            tick = round(max(0.01, base * 0.0001), 2)
            q = {"bull": (round(price - tick, 2), price), "bear": (price, round(price + tick, 2)),
                 "mid": (round(price - tick, 2), round(price + tick, 2))}.get(side)  # unk：没有报价 → ?
            row = {"ns": ns, "time": clock, "ticker": t, "price": price, "size": size, "money": price * size, "when": "", "side": side, "q": q, "ultra": lt.ultra("dark", t, price * size)}
            self.tape.dark.add([((t, ns, price, size), row)])
            return
        t = random.choice(option_watch_names() or list(lm.OPTIONS))
        spot = self.SPOTS.get(t, 200.0)
        base_k = int(round(spot / 5.0) * 5)
        step_k = 10 if base_k >= 200 else 5
        size = random.choice([800, 2400, 6000])
        kind = self.n % 7
        how = random.choice(["SWEEP", "FLOOR", "CROSS", "", ""])
        q_mode = "normal"
        if side == "unk":
            q_mode = random.choice(["no_quote", "stale"])
        elif self.n % 11 == 0:
            q_mode = "no_ts"
        elif self.n % 13 == 0:
            how = "STOCK-TIED"

        found = []
        if kind == 0:  # Butterfly (pin)
            spec = [
                ("C", base_k - step_k, 16.0, size // 2, "bull"),
                ("C", base_k, 10.0, size, "bear"),
                ("C", base_k + step_k, 6.0, size // 2, "bull"),
            ]
            multi = True
        elif kind in (1, 2):  # Vertical Spread
            right = "C" if kind == 1 else "P"
            w1 = "bull" if side in ("bull", "mid") else "bear"
            w2 = "bear" if w1 == "bull" else "bull"
            spec = [
                (right, base_k, 25.0, size, w1),
                (right, base_k + step_k, 14.0, size, w2),
            ]
            multi = True
        else:  # Single leg
            right = random.choice(["C", "P"])
            spec = [(right, base_k, 18.0, size, side)]
            multi = False

        for right, strike, price, qty, word in spec:
            sym = f"{t}270115{right}{strike * 1000:08d}"
            q = self._quote_for(price, word, ns, q_mode)
            day_vol = qty + random.choice([500, 3200, 9500])
            prev_oi = random.choice([qty // 2, qty * 3, max(200, qty - 400)])
            self.tape.volume[sym] = day_vol
            self.tape.oi[sym] = prev_oi
            row = {
                "ns": ns, "time": clock, "ticker": t, "right": right, "strike": float(strike), "exp": "2027-01-15",
                "price": price, "size": qty, "money": price * qty * 100, "multi": multi, "symbol": sym,
                "side": word if q_mode != "no_quote" else "unk", "q": q, "deep": False, "how": how, "codes": "",
                "ultra": lt.ultra("option", t, price * qty * 100),
            }
            found.append(((sym, ns, price, qty), row))
        self.tape.options.add(found)

    def samples(self):
        """固定样本（不随机）：NVDA 买 6000 张 Call = 1200 万 → 异常大单；TSLA 买 2400 张 Call = 480 万 → 不是。"""
        for t, strike, qty in (("NVDA", 150.0, 6000), ("TSLA", 450.0, 2400)):
            self.n += 1
            ns, price = time.time_ns() + self.n * 1_000_000, 20.0
            sym = f"{t}270115C{int(strike * 1000):08d}"
            self.tape.volume[sym], self.tape.oi[sym] = qty + 3000, qty * 3
            row = {"ns": ns, "time": time.strftime("%H:%M:%S"), "ticker": t, "right": "C", "strike": strike, "exp": "2027-01-15",
                   "price": price, "size": qty, "money": price * qty * 100, "multi": False, "symbol": sym,
                   "side": "bull", "q": [price - 0.4, price, ns - 150_000_000], "deep": False, "how": "", "codes": "",
                   "ultra": lt.ultra("option", t, price * qty * 100)}
            self.tape.options.add([((sym, ns, price, qty), row)])

    def card(self, number: int) -> dict:
        return self.tape.card(number)

    def dark_ticket(self, number: int) -> str:
        return self.tape.dark_ticket(number)

    def repeats(self):
        """固定样本：TSLA 2027-01-15 440 Put 在几分钟内连打 3 笔偏空 → 「连击 x3」。"""
        base = time.time_ns()
        for i in range(3):
            self.n += 1
            ns, price, qty, strike = base - (6 - i * 3) * 60 * 1_000_000_000 + self.n, 22.0, 900 + i * 100, 440.0
            sym = f"TSLA270115P{int(strike * 1000):08d}"
            self.tape.volume[sym], self.tape.oi[sym] = qty * 4, qty * 6
            row = {"ns": ns, "time": time.strftime("%H:%M:%S", time.localtime(ns / 1e9)), "ticker": "TSLA", "right": "P", "strike": strike,
                   "exp": "2027-01-15", "price": price, "size": qty, "money": price * qty * 100, "multi": False, "symbol": sym,
                   "side": "bear", "q": [price, price + 0.4, ns - 150_000_000], "deep": False, "how": "", "codes": "",
                   "ultra": lt.ultra("option", "TSLA", price * qty * 100)}
            self.tape.options.add([((sym, ns, price, qty), row)])

    def _leg(self, t, right, strike, price, qty, side, ns, multi=False, exp="2027-01-15"):
        sym = f"{t}{exp[2:4]}{exp[5:7]}{exp[8:]}{right}{int(round(strike * 1000)):08d}"
        self.tape.volume.setdefault(sym, qty * 4)
        self.tape.oi.setdefault(sym, qty * 6)
        q = [price - 0.4, price, ns - 150_000_000] if side == "bull" else [price, price + 0.4, ns - 150_000_000]
        row = {"ns": ns, "time": time.strftime("%H:%M:%S", time.localtime(ns / 1e9)), "ticker": t, "right": right, "strike": float(strike),
               "exp": exp, "price": price, "size": qty, "money": price * qty * 100, "multi": multi, "symbol": sym,
               "side": side, "q": q, "deep": False, "how": "", "codes": "", "ultra": lt.ultra("option", t, price * qty * 100)}
        return (sym, ns, price, qty), row

    def polish(self):
        """固定样本：NVDA 150 Call 成交价一路抬高的 3 笔 → 追价连击；SPY 590 Put 成交价一路走低的 3 笔 → 砸盘连击；
        SPX 5800/6000 箱式借贷（默认藏起来）；SPY 暗池一笔 45 分钟后才上报 → 延迟上报 +45m。"""
        base = time.time_ns()
        for i, price in enumerate((8.10, 8.45, 8.90)):
            ns = base - (12 - i * 4) * 60 * 1_000_000_000 + 11 + i
            self.tape.options.add([self._leg("NVDA", "C", 155.0, price, 1500 + i * 100, "bull", ns)])
        for i, price in enumerate((9.60, 9.20, 8.75)):
            ns = base - (11 - i * 4) * 60 * 1_000_000_000 + 21 + i
            self.tape.options.add([self._leg("SPY", "P", 590.0, price, 3000 + i * 200, "bull", ns)])
        ns = base - 9 * 60 * 1_000_000_000 + 31
        box = [self._leg("SPX", "C", 5800.0, 210.0, 2000, "bull", ns, True),
               self._leg("SPX", "C", 6000.0, 95.0, 2000, "bear", ns, True),
               self._leg("SPX", "P", 6000.0, 150.0, 2000, "bull", ns, True),
               self._leg("SPX", "P", 5800.0, 60.0, 2000, "bear", ns, True)]
        self.tape.options.add(box)
        trade_ns = base - 50 * 60 * 1_000_000_000
        price, size = 594.80, 60_000
        row = {"ns": trade_ns, "time": time.strftime("%H:%M:%S", time.localtime(trade_ns / 1e9)), "ticker": "SPY", "price": price,
               "size": size, "money": price * size, "when": "", "side": "bull", "q": (594.78, 594.84), "ultra": lt.ultra("dark", "SPY", price * size),
               "report_ns": trade_ns + 45 * 60 * 1_000_000_000, "conditions": ["@", "Z"]}
        self.tape.dark.add([(("SPY", trade_ns, price, size), row)])

    def opening_rules(self):
        """固定样本（模拟录制端 meta）：
        AAPL 260 Call：prev_oi 1500、cum_vol 4200、2000 张 → 确认开仓；
        META 620 Call：盘口 9.00 / 12.00 → 宽价差 (28.6%)，cum_vol 1400 < prev_oi → 不标确认开仓；
        AMZN 230 Put：quote_source = ewma_fallback → EWMA兜底；历史 OI 缺失，用录制端 prev_oi。"""
        base = time.time_ns()
        meta = {}

        def put(t, right, strike, price, qty, side, ns, q, prev_oi, cum_vol, source, drop_hist_oi=False):
            key, row = self._leg(t, right, strike, price, qty, side, ns)
            row["q"] = q
            sym = key[0]
            if not drop_hist_oi:
                self.tape.oi[sym] = prev_oi  # 固定样本：不被前面随机样本写过的 OI 覆盖
            if drop_hist_oi:
                self.tape.oi.pop(sym, None)
                self.tape.volume.pop(sym, None)
            self.tape.options.add([(key, row)])
            meta[sides.key(sym, ns, price, qty)] = {
                "symbol": sym, "trade_ns": ns, "price": price, "size": qty, "bid": q[0], "ask": q[1],
                "quote_source": source, "quote_lag_ms": 120, "prev_oi": prev_oi, "cum_vol": cum_vol,
                "vol_oi": round(cum_vol / prev_oi, 4) if prev_oi else None,
                "size_gt_oi": bool(prev_oi and qty > prev_oi)}

        ns = base - 8 * 60 * 1_000_000_000 + 41
        put("AAPL", "C", 260.0, 6.40, 2000, "bull", ns, [6.10, 6.40, ns - 120_000_000], 1500, 4200, "live")
        ns = base - 7 * 60 * 1_000_000_000 + 42
        put("META", "C", 620.0, 11.60, 1000, "bull", ns, [9.00, 12.00, ns - 120_000_000], 5000, 1400, "snapshot")
        ns = base - 6 * 60 * 1_000_000_000 + 43
        put("AMZN", "P", 230.0, 5.20, 2500, "bear", ns, [5.20, 5.50, ns - 120_000_000], 900, 2600, "ewma_fallback", True)
        self.tape.recorded_meta = lt.index_recorded_meta(meta)

    def uw_demo(self):
        """固定演示样本：今天到期的指数/ETF 大单。权利金按现有门槛，不改录制。"""
        today = time.strftime("%Y-%m-%d")
        base = time.time_ns()
        specs = (
            ("SPX", "C", 6000.0, 18.0, 800, "bull", "SWEEP"),
            ("SPY", "P", 590.0, 4.2, 3000, "bear", "SWEEP"),
            ("QQQ", "C", 520.0, 3.6, 4000, "bull", ""),
            ("NVDA", "C", 145.0, 6.5, 2000, "bull", "SWEEP"),
        )
        for i, (t, right, strike, price, qty, side, how) in enumerate(specs):
            ns = base - (5 - i) * 60 * 1_000_000_000 + 70 + i
            key, row = self._leg(t, right, strike, price, qty, side, ns, exp=today)
            row["how"] = how
            self.tape.options.add([(key, row)])

    def state(self):
        self.tick()
        self.tape.made = (-1, 0.0)
        walls = self.tape.gex_walls() | lt.demo_gex_walls()  # 演示模式用固定的演示期权墙，保证演示里看得到翻转位
        return self.tape.state() | {"gex_walls": walls, "day": "演示", "option_day": "演示", "option_live": True, "live": True, "index": [{"ticker": x, "price": 100.0, "chg": 0.004} for x in lt.TOP],
                                    "lag": 2.1, "option_ready": True, "dark_ready": "", "stale": False}

    def stream_health(self, crypto: dict | None = None) -> dict:
        return self.tape.stream_health(crypto=crypto)

# ---------- 顶部大盘条：SPY / QQQ / IWM / VIX ----------
MARKET_BAR = [("SPY", "SPY"), ("QQQ", "QQQ"), ("IWM", "IWM"), ("VIX", "^VIX")]
MARKET_TTL = 60.0  # 行情最多每 60 秒刷新一次
MARKET_RETRY = 30.0  # 取数失败后至少等 30 秒再试
VIX_FALLBACK = {"SPY"}  # 没有本地 ATM IV 时，只有 SPY 用 VIX 估算；QQQ / IWM 没有 IV 就留空
_market = {"quotes": {}, "attempt": 0.0, "busy": False, "ok_at": 0.0, "error": ""}
_market_lock = threading.Lock()
_iv_cache: dict = {"at": 0.0, "data": {}}


def expected_move(price, iv=None, vix=None, allow_vix: bool = True) -> dict:
    """1-Day Expected Move = 年化 IV / sqrt(252)。

    iv：本地期权链的 ATM IV（小数，如 0.1158）；没有 IV 且 allow_vix 时用 VIX / 100 估算。
    两者都没有就全部返回 None，绝不编数字。expected_move_pct 单位是百分数（0.73 表示 ±0.73%）。
    """
    import math
    sigma, src = None, None
    try:
        if iv is not None and math.isfinite(float(iv)) and 0 < float(iv) < 5:
            sigma, src = float(iv), "iv"
    except (TypeError, ValueError):
        pass
    try:
        if sigma is None and allow_vix and vix is not None and math.isfinite(float(vix)) and float(vix) > 0:
            sigma, src = float(vix) / 100.0, "vix_est"
    except (TypeError, ValueError):
        pass
    if sigma is None:
        return {"expected_move_pct": None, "expected_move_low": None, "expected_move_high": None, "em_source": None}
    frac = sigma / math.sqrt(252)
    out = {"expected_move_pct": round(frac * 100, 2), "expected_move_low": None, "expected_move_high": None, "em_source": src}
    try:
        if price is not None and float(price) > 0:
            out["expected_move_low"] = round(float(price) * (1 - frac), 2)
            out["expected_move_high"] = round(float(price) * (1 + frac), 2)
    except (TypeError, ValueError):
        pass
    return out


def _csv_num(v):
    try:
        x = float(str(v).strip())
        return x if x == x else None
    except (TypeError, ValueError):
        return None


def load_atm_iv(root=ROOT) -> dict[str, dict]:
    """本地免费数据里的 ATM IV：data/options_daily 的 ATM_IV 和 data/options_chain 的 近月平值IV，同一标的取日期最新的。"""
    import csv
    best: dict[str, dict] = {}

    def put(t, day, iv, source):
        iv = _csv_num(iv)
        if not t or iv is None or not (0 < iv < 5):
            return
        old = best.get(t)
        if old is None or str(day or "") >= old["as_of"]:
            best[t] = {"iv": iv, "as_of": str(day or ""), "source": source}
    try:
        for p in sorted((Path(root) / "data" / "options_daily").glob("*.csv"))[-10:]:
            with open(p, encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    if not str(r.get("问题") or "").strip():
                        put(str(r.get("代码") or "").strip().upper(), r.get("日期") or p.stem, r.get("ATM_IV"), "options_daily")
    except Exception:  # noqa: BLE001
        pass
    for t in ("SPY", "QQQ", "IWM"):
        try:
            p = Path(root) / "data" / "options_chain" / f"{t}.csv"
            if p.is_file():
                with open(p, encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.DictReader(f))
                for r in reversed(rows[-5:]):
                    if _csv_num(r.get("近月平值IV")):
                        put(t, r.get("日期"), r.get("近月平值IV"), "options_chain")
                        break
        except Exception:  # noqa: BLE001
            pass
    return best


def atm_iv_cached() -> dict[str, dict]:
    if time.time() - _iv_cache["at"] > 300:
        try:
            _iv_cache["data"] = load_atm_iv()
        except Exception:  # noqa: BLE001
            _iv_cache["data"] = {}
        _iv_cache["at"] = time.time()
    return _iv_cache["data"]


def parse_yahoo_chart(doc: dict) -> dict | None:
    """Yahoo v8 chart（1d / 5d）→ {price, change_pct}。涨跌幅 = 现价 / 上一个交易日收盘 − 1。"""
    res = ((doc or {}).get("chart") or {}).get("result") or []
    if not res or not isinstance(res[0], dict):
        return None
    r = res[0]
    meta = r.get("meta") or {}
    closes = [c for c in (((r.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []) if isinstance(c, (int, float)) and c > 0]
    price = meta.get("regularMarketPrice")
    if not isinstance(price, (int, float)) or price <= 0:
        price = closes[-1] if closes else None
    if price is None:
        return {"price": None, "change_pct": None}
    prev = None
    if closes:
        # 最后一根日线就是当前这一天（收盘≈现价）时，上一日收盘是倒数第二根；否则最后一根就是上一日收盘
        if abs(closes[-1] - price) <= max(0.01, price * 1e-4):
            prev = closes[-2] if len(closes) >= 2 else None
        else:
            prev = closes[-1]
    if prev is None and isinstance(meta.get("chartPreviousClose"), (int, float)) and meta["chartPreviousClose"] > 0 and len(closes) < 2:
        prev = meta["chartPreviousClose"]
    chg = round((price / prev - 1) * 100, 2) if prev else None
    return {"price": round(float(price), 2), "change_pct": chg}


def fetch_yahoo_quote(yahoo_symbol: str, timeout: float = 4.0) -> dict | None:
    import urllib.parse
    import urllib.request
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + urllib.parse.quote(yahoo_symbol) + "?interval=1d&range=5d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return parse_yahoo_chart(json.loads(resp.read().decode("utf-8")))


def refresh_market_quotes(fetch=None) -> None:
    """后台线程里跑：逐个取 4 个行情；某个失败就保留它上一次的好数据。"""
    fetch = fetch or fetch_yahoo_quote
    got, errors = {}, []
    for sym, ysym in MARKET_BAR:
        try:
            q = fetch(ysym)
            if q and q.get("price") is not None:
                got[sym] = q | {"at": time.time()}
        except Exception as e:  # noqa: BLE001
            errors.append(f"{sym}:{type(e).__name__}")
    with _market_lock:
        _market["quotes"].update(got)
        if got:
            _market["ok_at"] = time.time()
        _market["error"] = ",".join(errors)
        _market["busy"] = False


def kick_market_refresh() -> None:
    """不阻塞 /data：到了刷新时间就开一个后台线程去取，页面先拿缓存。"""
    now = time.time()
    with _market_lock:
        if _market["busy"]:
            return
        age = now - _market["attempt"]
        wait = MARKET_TTL if _market["ok_at"] >= _market["attempt"] and _market["attempt"] else MARKET_RETRY
        if _market["attempt"] and age < wait:
            return
        _market["busy"], _market["attempt"] = True, now
    threading.Thread(target=refresh_market_quotes, daemon=True).start()


def build_market_bar(quotes: dict, walls: dict, ivs: dict, vix_price=None) -> list[dict]:
    out = []
    for sym, _ in MARKET_BAR:
        q = quotes.get(sym) or {}
        price = q.get("price")
        row = {"symbol": sym, "price": price, "change_pct": q.get("change_pct"),
               "gamma_regime": None, "call_wall": None, "put_wall": None, "gamma_flip": None,
               "walls_as_of": None}
        if sym != "VIX":
            w = (walls or {}).get(sym) or {}
            gex = w.get("net_gex")
            row |= {"gamma_regime": None if gex is None else ("pos" if gex >= 0 else "neg"),
                    "call_wall": w.get("call_wall"), "put_wall": w.get("put_wall"), "gamma_flip": w.get("gamma_flip"),
                    "walls_as_of": w.get("as_of") or None}
            iv = ((ivs or {}).get(sym) or {}).get("iv")
            row |= expected_move(price, iv, vix_price, allow_vix=sym in VIX_FALLBACK)
            row["iv_as_of"] = ((ivs or {}).get(sym) or {}).get("as_of") if iv is not None else None
        else:
            row |= {"expected_move_pct": None, "expected_move_low": None, "expected_move_high": None, "em_source": None}
        out.append(row)
    return out


def demo_market_bar() -> list[dict]:
    """演示数据：SPY 正Gamma、QQQ 负Gamma、IWM 正Gamma、VIX 21.4（≥20 警示样式）。"""
    quotes = {"SPY": {"price": 598.40, "change_pct": 0.42}, "QQQ": {"price": 521.15, "change_pct": -0.68},
              "IWM": {"price": 226.35, "change_pct": 0.35}, "VIX": {"price": 21.4, "change_pct": 6.85}}
    walls = {"SPY": {"net_gex": 4.1e9, "call_wall": 600.0, "put_wall": 585.0, "gamma_flip": 590.0, "as_of": "演示"},
             "QQQ": {"net_gex": -1.1e9, "call_wall": 525.0, "put_wall": 505.0, "gamma_flip": 522.0, "as_of": "演示"},
             "IWM": {"net_gex": 3.2e8, "call_wall": 230.0, "put_wall": 220.0, "gamma_flip": 223.0, "as_of": "演示"}}
    ivs = {"SPY": {"iv": 0.1302, "as_of": "演示"}, "QQQ": {"iv": 0.1715, "as_of": "演示"}, "IWM": {"iv": 0.2150, "as_of": "演示"}}
    rows = build_market_bar(quotes, walls, ivs, quotes["VIX"]["price"])
    for r in rows:
        r["demo"] = True
    return rows


def attach_smas(rows, key: str = "symbol") -> None:
    """给大盘条 / 期权墙加上本地日线 sma20 / sma50 / sma200（没有就不加，页面自动隐藏）。"""
    items = rows.values() if isinstance(rows, dict) else (rows or [])
    for r in items:
        if not isinstance(r, dict) or r.get("demo"):
            continue
        t = str(r.get(key) or "").upper()
        if not t or t == "VIX":
            continue
        try:
            for k, v in fv.daily_smas(ROOT, t).items():
                r[k] = v
        except Exception:  # noqa: BLE001
            pass


def market_bar(source, state: dict) -> list[dict]:
    try:
        if isinstance(source, Demo):
            return demo_market_bar()
        kick_market_refresh()
        with _market_lock:
            quotes = {k: dict(v) for k, v in _market["quotes"].items()}
        vix = (quotes.get("VIX") or {}).get("price")
        rows = build_market_bar(quotes, state.get("gex_walls") or {}, atm_iv_cached(), vix)
        attach_smas(rows)
        return rows
    except Exception:  # noqa: BLE001  大盘条出错绝不影响大单窗口
        return build_market_bar({}, {}, {}, None)




# ---------- 市场情绪：CNN Fear & Greed（F&G）+ NAAIM 经理人仓位（NAAIM），第 2 行末尾的小胶囊 ----------
SENTIMENT_TTL = 3600.0  # 情绪指标最多每 1 小时刷新一次
SENTIMENT_RETRY = 300.0  # 取数失败后至少等 5 分钟再试
SENTIMENT_TIMEOUT = 9.0
SENTIMENT_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
CNN_FG_URL = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
NAAIM_URL = "https://index.naaim.org/embeddable/number"
_sentiment = {"fear_greed": None, "naaim": None, "attempt": 0.0, "busy": False, "ok_at": 0.0, "error": ""}
_sentiment_lock = threading.Lock()


def _finite(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and x not in (float("inf"), float("-inf")) else None


def parse_fear_greed(doc) -> dict | None:
    """CNN graphdata JSON → {score, rating, asof}；score 不在 0–100 或缺失就返回 None。"""
    fg = doc.get("fear_and_greed") if isinstance(doc, dict) else None
    if not isinstance(fg, dict):
        return None
    score = _finite(fg.get("score"))
    if score is None or not 0 <= score <= 100:
        return None
    rating = fg.get("rating")
    ts = fg.get("timestamp")
    asof = ""
    if isinstance(ts, str):
        m = re.match(r"\s*(\d{4}-\d{2}-\d{2})", ts)
        asof = m[1] if m else ts.strip()
    elif isinstance(ts, (int, float)) and not isinstance(ts, bool):
        try:
            from datetime import datetime, timezone
            asof = datetime.fromtimestamp(ts / 1000 if ts > 1e11 else ts, tz=timezone.utc).strftime("%Y-%m-%d")
        except Exception:  # noqa: BLE001
            asof = ""
    return {"score": round(score, 1), "rating": str(rating).strip() if rating is not None else "", "asof": asof}


def parse_naaim_html(html) -> dict | None:
    """NAAIM 内嵌页：去掉 <head> 和所有标签，取 <body> 里的第一个数字（如 76.99）；超出 -200–300 视为异常。"""
    if isinstance(html, bytes):
        html = html.decode("utf-8", "replace")
    if not isinstance(html, str) or not html.strip():
        return None
    m = re.search(r"<body[^>]*>(.*?)(?:</body>|$)", html, re.I | re.S)
    body = m[1] if m else re.sub(r"<head[^>]*>.*?</head>", " ", html, flags=re.I | re.S)
    body = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", body, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", body)
    text = text.replace("&nbsp;", " ").replace(",", "")
    n = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if not n:
        return None
    val = _finite(n.group(0))
    if val is None or not -200 <= val <= 300:
        return None
    return {"value": round(val, 2)}


def fetch_fear_greed(timeout: float = SENTIMENT_TIMEOUT) -> dict | None:
    import urllib.request
    req = urllib.request.Request(CNN_FG_URL, headers={
        "User-Agent": SENTIMENT_UA, "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.cnn.com/markets/fear-and-greed", "Origin": "https://www.cnn.com"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return parse_fear_greed(json.loads(resp.read().decode("utf-8", "replace")))


def fetch_naaim(timeout: float = SENTIMENT_TIMEOUT) -> dict | None:
    import urllib.request
    req = urllib.request.Request(NAAIM_URL, headers={"User-Agent": SENTIMENT_UA, "Accept": "text/html, */*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return parse_naaim_html(resp.read().decode("utf-8", "replace"))


def refresh_market_sentiment(fetch_fg=None, fetch_nx=None) -> None:
    """后台线程里跑：两个指标各自取；某个失败或解析不出就保留它上一次的好数据。"""
    errors = []
    fg = na = None
    for name, fn, default in (("fg", fetch_fg, fetch_fear_greed), ("naaim", fetch_nx, fetch_naaim)):
        try:
            got = (fn or default)()
            if name == "fg":
                fg = got
            else:
                na = got
            if not got:
                errors.append(f"{name}:empty")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}:{type(e).__name__}")
    with _sentiment_lock:
        if fg:
            _sentiment["fear_greed"] = dict(fg)
        if na:
            _sentiment["naaim"] = dict(na)
        if fg or na:
            _sentiment["ok_at"] = time.time()
        _sentiment["error"] = ",".join(errors)
        _sentiment["busy"] = False


def kick_sentiment_refresh() -> None:
    """不阻塞 /data：到了刷新时间就开一个后台线程去取，页面先拿缓存。"""
    now = time.time()
    with _sentiment_lock:
        if _sentiment["busy"]:
            return
        age = now - _sentiment["attempt"]
        wait = SENTIMENT_TTL if _sentiment["ok_at"] >= _sentiment["attempt"] and _sentiment["attempt"] else SENTIMENT_RETRY
        if _sentiment["attempt"] and age < wait:
            return
        _sentiment["busy"], _sentiment["attempt"] = True, now
    threading.Thread(target=refresh_market_sentiment, daemon=True).start()


def market_sentiment(source) -> dict:
    """/data 的 market_sentiment：只放拿得到的项；两个都没有就是 {}。"""
    try:
        if isinstance(source, Demo):
            return {"fear_greed": {"score": 54.3, "rating": "neutral", "asof": "2026-12-24"}, "naaim": {"value": 76.99}}
        kick_sentiment_refresh()
        with _sentiment_lock:
            fg, na = _sentiment["fear_greed"], _sentiment["naaim"]
            out = {}
            if fg:
                out["fear_greed"] = dict(fg)
            if na:
                out["naaim"] = dict(na)
        return out
    except Exception:  # noqa: BLE001  情绪指标出错绝不影响大单窗口
        return {}


# ---------- 大资金流：Net Call / Net Put 潮汐、每日记录、Top 5 ----------
_flow_history: dict = {}
_dark_flow_history: dict = {}
_oi_history: dict = {}


def _history() -> fv.DailyFlowHistory:
    path = fv.history_path(ROOT)
    h = _flow_history.get(str(path))
    if h is None:
        h = _flow_history[str(path)] = fv.DailyFlowHistory(path)
    return h


def _oi_hist() -> fv.OISnapshotHistory:
    path = fv.oi_history_path(ROOT)
    h = _oi_history.get(str(path))
    if h is None:
        h = _oi_history[str(path)] = fv.OISnapshotHistory(path)
    return h


def oi_change_payload(source, orders: list[dict] | None = None) -> dict:
    """昨日达到分层门槛的期权大单次日 OI 核验（个股 ≥$250k，指数 / ETF ≥$1M）；演示模式不落盘、不核验。"""
    empty = {"prior_day": None, "today": None, "rows": []}
    if isinstance(source, Demo):
        return empty
    try:
        tape = source
        day = getattr(tape, "opt_day", None)
        orders = all_slim_orders(source) if orders is None else orders
        hist = _oi_hist()
        try:
            hist.record(day, orders)
        except Exception:  # noqa: BLE001
            pass
        today_oi = dict(getattr(tape, "oi", {}) or {})
        for sym, v in (getattr(getattr(tape, "recorded_oi", None), "items", lambda: [])() or []):
            today_oi.setdefault(sym, v)
        return fv.verify_oi_change(hist.load(), day, today_oi)
    except Exception:  # noqa: BLE001
        return empty


def _dark_history() -> fv.DailyDarkFlowHistory:
    path = fv.dark_history_path(ROOT)
    h = _dark_flow_history.get(str(path))
    if h is None:
        h = _dark_flow_history[str(path)] = fv.DailyDarkFlowHistory(path)
    return h


def _history_view(source, hist) -> list[dict]:
    """期权每日记录 = 仓库 data/option_flow CSV 底图 + 实时落盘 JSON（同一天以实时为准）。演示模式不混入任何真实记录。"""
    if isinstance(source, Demo):
        return []
    try:
        return fv.merge_daily_history(fv.repo_option_daily(ROOT), hist.recent(fv.HISTORY_KEEP))
    except Exception:  # noqa: BLE001
        return hist.recent()


def _dark_history_view(source, hist) -> list[dict]:
    """暗池每日记录 = 仓库 data/darkpool/direction_daily.csv 底图 + 实时落盘 JSON（同一天以实时为准）。演示模式不混入。"""
    if isinstance(source, Demo):
        return []
    try:
        return fv.merge_daily_history(fv.repo_dark_daily(ROOT), hist.recent(fv.DARK_HISTORY_KEEP))
    except Exception:  # noqa: BLE001
        return hist.recent()


def all_dark_rows(source) -> list[dict]:
    """全天所有暗池大单（页面列表只给最新 300 笔，暗池资金图要用全天）。"""
    tape = source.tape if isinstance(source, Demo) else source
    book = getattr(tape, "dark", None)
    if book is None:  # 离线 / 测试替身没有暗池簿
        return []
    allow = set(current_watchlist())
    floor = dark_pool_large_order_threshold()
    rows = []
    for r in book.all():
        if str(r.get("ticker") or "").upper() not in allow or float(r.get("money") or 0) < floor:
            continue
        slim = lt.slim_dark(r)
        # Split snapshots keep the quote on bid/ask. slim_dark only reads q, which would drop the direction.
        if slim.get("bid") is None and r.get("bid") is not None:
            slim["bid"] = r.get("bid")
            slim["ask"] = r.get("ask")
        if slim.get("quote_ts") is None and r.get("quote_ts") is not None:
            slim["quote_ts"] = r.get("quote_ts")
        if not slim.get("trade_id") and r.get("trade_id"):
            slim["trade_id"] = r.get("trade_id")
        rows.append(slim)
    return rows


_dark_sidecar_cache: dict = {"key": None, "rows": []}
_dark_flow_cache: dict = {"key": None, "payload": None}
_flow_payload_cache: dict = {"key": None, "payload": None}
_option_flow_view_cache: dict[int, dict] = {}
_option_flow_lock = threading.Lock()


def _iter_cached_dark_sidecar(path) -> list[dict]:
    if path is None:
        return []
    try:
        p = Path(path)
        st = p.stat()
        key = (str(p), st.st_mtime_ns, st.st_size)
    except OSError:
        return []
    if _dark_sidecar_cache.get("key") == key:
        return _dark_sidecar_cache["rows"]
    loaded: list[dict] = []
    try:
        from quant_lab.live_record_io import iter_sidecar
        for rec in iter_sidecar(p):
            if isinstance(rec, dict):
                loaded.append(rec)
    except Exception:  # noqa: BLE001
        loaded = []
    _dark_sidecar_cache["key"] = key
    _dark_sidecar_cache["rows"] = loaded
    return loaded


def dark_summary_rows(source) -> list[dict]:
    """Per-symbol dark summary from the on-disk ≥$1M index, unioned with the live large-print book.

    Streams the sidecar; does not load the raw SIP tape into memory.
    """
    tape = source.tape if isinstance(source, Demo) else source
    allow = set(current_watchlist())
    floor = dark_pool_large_order_threshold()
    seen: set[tuple] = set()
    seen_comp: dict[tuple, dict] = {}
    rows: list[dict] = []

    def _take(raw: dict) -> None:
        ticker = str(raw.get("ticker") or "").upper()
        if ticker not in allow:
            return
        money = float(raw.get("money") or 0)
        if money < floor:
            return
        key = lt.dark_print_key(ticker, raw.get("ns") or 0, raw.get("price") or 0, raw.get("size") or 0,
                                raw.get("exchange") or "", raw.get("trade_id") or "")
        composite = lt.dark_print_composite(ticker, raw.get("ns") or 0, raw.get("price") or 0, raw.get("size") or 0)
        prev = seen_comp.get(composite)
        if key in seen or (prev is not None and lt.dark_rows_match(prev, raw)):
            if prev is not None:
                lt.merge_dark_row(prev, raw)
            return
        seen.add(key)
        kept = raw if "dark" in raw or "bid" in raw else lt.slim_dark(raw)
        seen_comp[composite] = kept
        rows.append(kept)

    path = None
    if hasattr(tape, "dark_sidecar_path"):
        path = tape.dark_sidecar_path(getattr(tape, "day", None))
    if path is not None:
        for rec in _iter_cached_dark_sidecar(path):
            _take(rec)
    for raw in all_dark_rows(source):
        _take(raw)
    return rows


def dark_flow_payload(source) -> dict:
    """暗池 Dark Buy / Dark Sell 今日分时与每日记录；演示模式不落盘。"""
    try:
        tape = source.tape if isinstance(source, Demo) else source
        book = getattr(tape, "dark", None)
        day = getattr(tape, "day", None)
        wl = tuple(current_watchlist())
        cache_key = (id(source), getattr(book, "changed", 0), len(getattr(book, "rows", {}) or {}), wl, day)
        if not isinstance(source, Demo) and _dark_flow_cache.get("key") == cache_key and _dark_flow_cache.get("payload") is not None:
            return _dark_flow_cache["payload"]
        rows = all_dark_rows(source)
        hist = _dark_history()
        if not isinstance(source, Demo):
            try:
                now = time.time()
                if now - float(getattr(hist, "_sqrc_saved_at", 0.0) or 0.0) >= 2:
                    hist.record(day, rows)
                    hist._sqrc_saved_at = now
            except Exception:  # noqa: BLE001
                pass
        out = {"tide": fv.dark_tide_bundle(rows), "history": _dark_history_view(source, hist), "totals": fv.dark_daily_totals(rows)}
        if not isinstance(source, Demo):
            _dark_flow_cache["key"] = cache_key
            _dark_flow_cache["payload"] = out
        return out
    except Exception:  # noqa: BLE001
        return {"tide": {}, "history": [], "totals": {"dark_buy": 0.0, "dark_sell": 0.0, "net_flow": 0.0, "trade_count": 0, "print_count": 0}}


def all_slim_orders(source) -> list[dict]:
    """全天所有期权大单（页面列表只给最新 300 笔，资金流要用全天）。"""
    tape = source.tape if isinstance(source, Demo) else source
    today = lt.date.fromisoformat(tape.opt_day) if getattr(tape, "opt_day", None) else None
    out = []
    for o in list(getattr(tape, "orders", []) or []):
        try:
            spot = tape.context(o)[0] if tape.opt_day else None
        except Exception:  # noqa: BLE001
            spot = None
        slim = lt.slim_order(o, spot=spot, today=today, volume_map=tape.volume, oi_map=tape.oi,
                             meta_map=getattr(tape, "recorded_meta", None))
        slim["how"] = o.get("how", "")
        out.append(slim | {"flow": fv.flow_view(slim)})
    allow = set(current_watchlist())
    kept = []
    for r in out:
        ticker = str(r.get("ticker") or "").upper()
        if ticker not in allow:
            continue
        if "/" in ticker:
            if float(r.get("money") or 0) < crypto_large_order_threshold(ticker):
                continue
        elif float(r.get("money") or 0) < option_large_order_threshold(ticker):
            continue
        kept.append(r)
    return kept


def _filter_flow_orders(rows: list[dict]) -> list[dict]:
    allow = set(current_watchlist())
    kept = []
    for r in rows:
        ticker = str(r.get("ticker") or "").upper()
        if ticker not in allow:
            continue
        money = float(r.get("money") or 0)
        if "/" in ticker:
            if money < crypto_large_order_threshold(ticker):
                continue
        elif money < option_large_order_threshold(ticker):
            continue
        kept.append(r)
    return kept


def flow_payload(source, state: dict) -> dict:
    """给页面的资金流数据；任何错误都不影响大单窗口。"""
    try:
        tape = source.tape if isinstance(source, Demo) else source
        day = getattr(tape, "opt_day", None)
        opts_book = getattr(tape, "options", None)
        dark_book = getattr(tape, "dark", None)
        wl = tuple(current_watchlist())
        state_opts = state.get("options") if isinstance(state, dict) else None
        cache_key = (
            id(source),
            getattr(opts_book, "changed", 0),
            getattr(tape, "made", None),
            len(state_opts) if isinstance(state_opts, list) else len(getattr(tape, "orders", []) or []),
            getattr(dark_book, "changed", 0),
            wl,
            day,
        )
        if not isinstance(source, Demo) and _flow_payload_cache.get("key") == cache_key and _flow_payload_cache.get("payload") is not None:
            return _flow_payload_cache["payload"]
        # Reuse already-slimmed + flow-viewed orders from state['options'] instead of re-computing slim_order twice.
        if isinstance(state_opts, list) and (not state_opts or isinstance(state_opts[0], dict) and "flow" in state_opts[0]):
            orders = _filter_flow_orders(state_opts)
        else:
            orders = all_slim_orders(source)
        hist = _history()
        if not isinstance(source, Demo):
            try:
                now = time.time()
                if now - float(getattr(hist, "_sqrc_saved_at", 0.0) or 0.0) >= 2:
                    hist.record(day, orders)
                    hist._sqrc_saved_at = now
            except Exception:  # noqa: BLE001
                pass
        tops = fv.top_flows(orders)
        out = {"tide": fv.tide_bundle(orders), "history": _history_view(source, hist), "top_inflow": tops["inflow"],
               "top_outflow": tops["outflow"], "dark_top": fv.dark_top(state.get("dark_total") or []), "day": day,
               "oi_change": oi_change_payload(source, orders)}
        if not isinstance(source, Demo):
            _flow_payload_cache["key"] = cache_key
            _flow_payload_cache["payload"] = out
        return out
    except Exception:  # noqa: BLE001
        return {"tide": {}, "history": [], "top_inflow": [], "top_outflow": [], "dark_top": [], "day": None,
                "oi_change": {"prior_day": None, "today": None, "rows": []}}


def _dpim_label_folder() -> Path:
    env = os.environ.get("SQRC_DPIM_LABELS", "").strip()
    if env:
        return Path(env)
    data = os.environ.get("SQRC_KANPAN_DATA", "").strip()
    if data:
        return Path(data) / "dpim_labels"
    return Path("data/live_window/dpim_labels")


def attach_flow_views(state: dict, dark_all: list[dict] | None = None) -> dict:
    src_options = state.get("options") or []
    rows = []
    cache = _option_flow_view_cache
    with _option_flow_lock:
        for r in src_options:
            rid = id(r)
            cached = cache.get(rid)
            if cached is not None and cached.get("id") == r.get("id") and cached.get("side") == r.get("side") and cached.get("money") == r.get("money"):
                rows.append(cached)
                continue
            unusual = float(r.get("money") or 0) >= option_unusual_threshold(str(r.get("ticker") or ""))
            attached = r | {"flow": fv.flow_view(r), "unusual": unusual}
            cache[rid] = attached
            rows.append(attached)
        if len(cache) > len(src_options) + 512:
            live_ids = {id(r) for r in src_options}
            # Copy keys first. Another request may insert while this one cleans up.
            for stale_id in [k for k in list(cache) if k not in live_ids]:
                cache.pop(stale_id, None)
    # ≥$1M 全部保留，含方向不明的 ?。这一项不受 SQRC_DPIM_SHADOW 控制。
    from quant_lab.dpim_resolve import shadow_enabled
    shadow = shadow_enabled()
    dark = []
    for r in state.get("dark") or []:
        if not fv.dark_big_enough(r):
            continue
        view = fv.dark_view(r)
        side = {"buy": "bull", "sell": "bear"}.get(view.get("dir"), "unk")
        packed = r | {"dark": view, "side": side}
        packed["sequence_complete"] = packed.get("prev") is not None and packed.get("prev_ns") is not None
        dpim_attach(packed)
        if (packed.get("dpim") or {}).get("excluded"):
            packed.setdefault("dpim", {})["front"] = "?"
            packed["dpim"]["reason"] = packed["dpim"].get("reason") or "cancel_correct"
        elif not (packed.get("dpim") or {}).get("front"):
            packed.setdefault("dpim", {})["front"] = "?"
        dark.append(packed)
    labels = {}
    try:
        from quant_lab.dpim_labels import label_index, overlay_after_close, resolve_label_day
        day = resolve_label_day(
            state.get("dark_fallback_day") or state.get("option_fallback_day") or state.get("day") or state.get("option_day"),
            dark,
        )
        labels = label_index(_dpim_label_folder(), day) if day else {}
        if not labels:
            alt = resolve_label_day("", dark)
            if alt and alt != day:
                labels = label_index(_dpim_label_folder(), alt)
        for packed in dark:
            overlay_after_close(packed, labels)
    except Exception:  # noqa: BLE001 - 盘后标签读失败时保留盘中标签
        pass
    for packed in dark:
        _ensure_unknown_reason(packed)
    out = state | {"options": rows, "dark": dark, "dpim_shadow": shadow}
    if "dark_total" in state:
        full = dark_all if dark_all is not None else [r for r in state.get("dark") or []]
        labeled = []
        for raw in full:
            packed = dict(raw)
            try:
                dpim_attach(packed)
                overlay_after_close(packed, labels)
            except Exception:  # noqa: BLE001
                pass
            _ensure_unknown_reason(packed)
            labeled.append(packed)
        out["dark_total"] = fv.dark_display_totals(labeled, state.get("dark_total") or [])
        out["dark_unusual_min"] = dark_pool_unusual_threshold()
    return out


def _ensure_unknown_reason(packed: dict) -> None:
    """Every ? row carries reason and reason_zh, including split-mode rows."""
    dpim = dict(packed.get("dpim") or {})
    front = str(dpim.get("front") or packed.get("direction") or "?")
    if front != "?":
        packed["dpim"] = dpim
        return
    view = packed.get("dark") or {}
    reason = str(dpim.get("reason") or packed.get("reason") or view.get("reason") or "")
    if not reason:
        if packed.get("bid") is None or packed.get("ask") is None:
            reason = "missing_quote"
        elif view.get("label") == "Mid" or packed.get("direction") == "MID":
            reason = "mid"
        else:
            reason = "unknown"
    reason_zh = str(dpim.get("reason_zh") or packed.get("reason_zh") or "")
    if not reason_zh:
        try:
            from quant_lab.dpim_resolve import REASON_ZH
            reason_zh = REASON_ZH.get(reason, reason)
        except Exception:
            reason_zh = reason
    dpim["front"] = "?"
    dpim["reason"] = reason
    dpim["reason_zh"] = reason_zh
    packed["dpim"] = dpim
    packed["reason"] = reason
    packed["reason_zh"] = reason_zh


def ticker_spot(source, symbol: str):
    """内存里的最新正股价格（tape.paths 最后一笔），不联网。指数用代理 ETF 价格 × 比例。"""
    tape = source.tape if isinstance(source, Demo) else source
    t = str(symbol or "").upper()
    proxy, mult = lm.INDEX_PROXY.get(t, (t, 1.0))
    try:
        path = (getattr(tape, "paths", {}) or {}).get(proxy)
        if path is None or not len(path):
            return None
        if t in lm.INDEX_PROXY:
            mult = (getattr(tape, "ratio", {}) or {}).get(t)
            if mult is None:
                return None
        return float(path.iloc[-1]) * float(mult)
    except Exception:  # noqa: BLE001
        return None


def chart_spot_ratio(source, symbol: str) -> tuple[float | None, float | None]:
    tape = source.tape if isinstance(source, Demo) else source
    t = str(symbol or "").upper()
    spot = ticker_spot(source, t)
    ratio = None
    if t in ("BTC", "ETH", "BTCUSD", "ETHUSD", "BTCUSDT", "ETHUSDT"):
        try:
            books = (crypto_payload().get("books") or {})
            key = "BTCUSDT" if t.startswith("BTC") else "ETHUSDT"
            book = books.get(key) or books.get(t) or {}
            mid = book.get("mid") if isinstance(book, dict) else None
            if mid:
                spot = float(mid)
        except Exception:  # noqa: BLE001
            pass
        if spot is None and isinstance(source, Demo):
            spot = 65000.0 if t.startswith("BTC") else 3500.0
        return spot, None
    if t in lm.INDEX_PROXY:
        try:
            ratio = float((getattr(tape, "ratio", {}) or {}).get(t) or 0) or None
        except (TypeError, ValueError):
            ratio = None
        if spot is None and isinstance(source, Demo):
            spot = Demo.SPOTS.get(t)
    elif spot is None and isinstance(source, Demo):
        spot = Demo.SPOTS.get(t)
    return spot, ratio


def chart_bars_payload(source, symbol: str, interval: str, day: str = "", last_only: bool = False) -> dict:
    """价格图 K 线。演示用假数据；实盘优先 Alpaca，日线可退回本地 kline。不改 /data。"""
    spot, ratio = chart_spot_ratio(source, symbol)
    return lchart.bars_payload(ROOT, symbol, interval, demo=isinstance(source, Demo),
                               spot=spot, ratio=ratio, day=day, last_only=last_only)


def ticker_overview_payload(source, symbol: str) -> dict:
    """单票透视卡：复用内存里的期权大单、暗池大单、期权墙、本地 SMA 和本地 ATM IV，零额外外部接口。"""
    try:
        t = fv._sym_ok(symbol)
        if not t:
            return {"error": "bad symbol"}
        tape = source.tape if isinstance(source, Demo) else source
        if not getattr(tape, "orders", None):  # 还没合成过（页面尚未拉过 /data）时先合成一次内存数据
            try:
                source.state()
            except Exception:  # noqa: BLE001
                pass
        walls = tape.gex_walls() | (lt.demo_gex_walls() if isinstance(source, Demo) else {})
        walls = fv.sanitize_walls(walls or {})
        spot = ticker_spot(source, t)
        wall = walls.get(t) if isinstance(walls.get(t), dict) else {}
        ref = spot if spot else (wall or {}).get("spot")
        iv = None if isinstance(source, Demo) else ((atm_iv_cached() or {}).get(t) or {}).get("iv")
        em = expected_move(ref, iv, None, allow_vix=False)
        return fv.ticker_overview(ROOT, t, all_slim_orders(source), all_dark_rows(source), walls, spot, em)
    except Exception:  # noqa: BLE001  透视卡出错绝不影响大单窗口
        return {"symbol": str(symbol or "").upper(), "error": "unavailable"}


DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_hist_lock = threading.Lock()
_hist_build_lock = threading.Lock()
_hist_days: dict = {"at": 0.0, "days": None}
_hist_payload: dict[str, dict] = {}
_hist_bytes: dict = {"stamp": None, "at": 0.0, "day": "", "body": None}
_hist_byte_cache: dict[str, dict] = {}
HIST_DAYS_TTL = 60.0


def _tape_of(source):
    return source.tape if isinstance(source, Demo) else source


def local_archive_bytes(box: str, day: str) -> bytes | None:
    for folder in (ROOT / "data" / box, ROOT / box):
        path = folder / f"{day}.csv"
        if path.is_file():
            return path.read_bytes()
    return None


def local_archive_days(box: str) -> list[str]:
    days = []
    for folder in (ROOT / "data" / box, ROOT / box):
        if folder.is_dir():
            days.extend(p.stem for p in folder.glob("20*.csv") if DAY_RE.fullmatch(p.stem))
    return days


def attach_private_archive(tape) -> None:
    """Same private-archive readers the old window used before tape.sync()."""
    if os.environ.get("SQRC_KANPAN_REPLAY", "").strip() != "1":
        try:
            connect_github(tape)
        except Exception:
            pass
    attach_local_archive(tape)


def attach_local_archive(tape) -> None:
    """没有 GitHub 时仍可读仓库或本机已有的派生 CSV；不克隆私库。"""
    prev = getattr(tape, "archive", None)
    prev_list = getattr(tape, "archive_list", None)

    def archive(box, day):
        got = None
        if prev:
            try:
                got = prev(box, day)
            except Exception:
                got = None
        return got if got is not None else local_archive_bytes(box, day)

    def archive_list(box):
        days = []
        if prev_list:
            try:
                days.extend(prev_list(box) or [])
            except Exception:  # noqa: BLE001
                pass
        days.extend(local_archive_days(box))
        return sorted({str(d)[:10] for d in days if DAY_RE.fullmatch(str(d)[:10])}, reverse=True)

    tape.archive = archive
    tape.archive_list = archive_list


def list_history_days(source) -> list[str]:
    now = time.time()
    with _hist_lock:
        if _hist_days["days"] is not None and now - _hist_days["at"] < HIST_DAYS_TTL:
            return list(_hist_days["days"])
    tape = _tape_of(source)
    days: set[str] = set()
    if isinstance(source, Demo):
        days.add(time.strftime("%Y-%m-%d"))
    for box in ("option_trades", "darkpool_trades"):
        if getattr(tape, "archive_list", None):
            try:
                days.update(str(d)[:10] for d in (tape.archive_list(box) or []) if DAY_RE.fullmatch(str(d)[:10]))
            except Exception:  # noqa: BLE001
                pass
        days.update(local_archive_days(box))
    data = Path(os.environ["SQRC_KANPAN_DATA"]) if os.environ.get("SQRC_KANPAN_DATA", "").strip() else (ROOT / "data" / "live_window")
    for folder_name in ("dark", "nbbo", "dpim_labels", "index"):
        folder = data / folder_name
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            name = path.name[:10]
            if DAY_RE.fullmatch(name):
                days.add(name)
            elif path.is_dir() and DAY_RE.fullmatch(path.name):
                days.add(path.name)
        if getattr(tape, "archive", None):
            for guess in (getattr(tape, "opt_day", None), getattr(tape, "day", None)):
                if guess and DAY_RE.fullmatch(str(guess)[:10]):
                    try:
                        if tape.archive(box, str(guess)[:10]):
                            days.add(str(guess)[:10])
                    except Exception:  # noqa: BLE001
                        pass
    out = sorted(days, reverse=True)
    with _hist_lock:
        _hist_days.update(at=now, days=out)
    return list(out)


def reset_history_cache() -> None:
    with _hist_lock:
        _hist_days.update(at=0.0, days=None)
        _hist_payload.clear()
        _hist_bytes.update(stamp=None, at=0.0, day="", body=None)
        _hist_byte_cache.clear()
    _SAVED_INDEX_CACHE.clear()
    global _hist_fill_gen, _data_fallback_bytes, _data_fallback_gzip, _data_fallback_day, _data_fallback_ready
    _hist_fill_gen += 1
    _data_fallback_bytes = None
    _data_fallback_gzip = None
    _data_fallback_day = ""
    _data_fallback_ready = False
    try:
        from quant_lab.kanpan_ui import reset_dark_daily_net_cache
        reset_dark_daily_net_cache()
    except Exception:  # noqa: BLE001
        pass


def _history_bounds(day: str):
    try:
        tape = lt.Tape([])
        return tape.bounds_for_day(day)
    except Exception:  # noqa: BLE001
        return (lt.pd.Timestamp(f"{day} 09:30", tz=lt.ad.NY), lt.pd.Timestamp(f"{day} 16:00", tz=lt.ad.NY))


def _scratch_history_tape(source, day: str):
    src = _tape_of(source)
    tape = lt.Tape(list(getattr(src, "dark_names", None) or dark_names()))
    tape.set_watchlist(current_watchlist())
    bounds = _history_bounds(day)
    tape.replay_history = True  # 历史回看只用当天存档和 sidecar，不用此刻的实时快照
    tape._allow_rest_snapshot = False
    data = Path(os.environ["SQRC_KANPAN_DATA"]) if os.environ.get("SQRC_KANPAN_DATA", "").strip() else (ROOT / "data" / "live_window")
    # Set sidecar folders before reset. reset_stock loads dark/*.jsonl immediately.
    tape.nbbo_dir = getattr(src, "nbbo_dir", None) or (data / "nbbo")
    # Split UI has no tape dirs. Quotes and OCIM live under the data root, not the app root.
    tape.nbbo_tape_dir = getattr(src, "nbbo_tape_dir", None) or (data / "nbbo_quotes")
    tape.dark_dir = getattr(src, "dark_dir", None) or (data / "dark")
    tape.dark_dir_cache = getattr(src, "dark_dir_cache", None) or lt.dsr.DirCache(data / "dark_dir")
    tape.ocim01_dir = getattr(src, "ocim01_dir", None) or (data / "ocim01")
    if getattr(src, "archive", None):
        tape.archive = src.archive
        tape.archive_list = getattr(src, "archive_list", None)
    else:
        attach_private_archive(tape)
    tape.multi, tape.void = set(getattr(src, "multi", ()) or ()), set(getattr(src, "void", ()) or ())
    tape.how = dict(getattr(src, "how", {}) or {})
    tape.reset_stock(day, bounds)
    tape.reset_option(day, bounds)
    tape.load_ocim01_sidecar(day)
    tape.load_nbbo_sidecar(day)
    tape.restore_option_prints_from_nbbo(day)
    tape.reconcile("option", day, bounds)
    tape.reconcile("dark", day, bounds)
    tape.apply_persisted_nbbo()
    tape.hydrate_ocim01_quotes()
    _restore_saved_option_quotes(tape, day)
    _restore_saved_option_labels(tape, day)
    _collapse_second_twins(tape)
    tape.combine()
    tape.persist_reconciled()
    class _Sync:
        def map(self, fn, rows):
            return [fn(r) for r in rows]
    tape.resolve_dark_dirs(_Sync())
    return tape


def _history_file_stamp(day: str) -> tuple:
    """Past-day cache key: archive and index mtimes. A changed file rebuilds."""
    parts = []
    roots = [ROOT / "data" / "live_window" / "index"]
    data = os.environ.get("SQRC_KANPAN_DATA", "").strip()
    if data:
        roots.append(Path(data) / "index")
    for folder in roots:
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.sqlite")):
            try:
                st = path.stat()
                parts.append((str(path), st.st_mtime_ns, st.st_size))
            except OSError:
                pass
    for box in ("option_trades", "darkpool_trades"):
        for folder in (ROOT / "data" / box, ROOT / box):
            path = folder / f"{day}.csv"
            try:
                st = path.stat()
                parts.append((str(path), st.st_mtime_ns, st.st_size))
            except OSError:
                pass
    data_root = Path(data) if data else (ROOT / "data" / "live_window")
    for folder_name in ("dark", "nbbo"):
        path = data_root / folder_name / f"{day}.jsonl"
        try:
            st = path.stat()
            parts.append((str(path), st.st_mtime_ns, st.st_size))
        except OSError:
            pass
    snap = data_root / "compute" / "snapshot.json"
    try:
        st = snap.stat()
        parts.append((str(snap), st.st_mtime_ns, st.st_size))
    except OSError:
        pass
    parts.append(("labels", _HISTORY_LABEL_CACHE))
    return tuple(parts)


_hist_fill_lock = threading.Lock()
_hist_filling: set[str] = set()
_hist_fill_gen = 0


def _history_partial(day: str) -> dict:
    return {
        "history": True, "history_day": day, "day": day, "filling": True,
        "options": [], "dark": [], "option_count": 0, "dark_count": 0,
        "status": "正在后台补齐这一天，先返回已有缓存",
    }


def _history_log(message: str) -> None:
    try:
        data = os.environ.get("SQRC_KANPAN_DATA", "").strip()
        folder = Path(data) / "health" if data else (ROOT / "data" / "live_window" / "health")
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "history-fill.log").open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")
    except Exception:
        pass


_data_fallback_bytes: bytes | None = None
_data_fallback_gzip: bytes | None = None
_data_fallback_day = ""
_data_fallback_ready = False
_data_snapshot_gzip: bytes | None = None
_gzip_lock = threading.Lock()
_gzip_cache: dict[int, tuple[bytes, bytes]] = {}


def _gzip_bytes(body: bytes) -> bytes:
    """Compress once. Concurrent /data readers share the same packed bytes."""
    key = id(body)
    hit = _gzip_cache.get(key)
    if hit is not None and hit[0] is body:
        return hit[1]
    with _gzip_lock:
        hit = _gzip_cache.get(key)
        if hit is not None and hit[0] is body:
            return hit[1]
        packed = gzip.compress(body, 1)
        if len(_gzip_cache) > 8:
            _gzip_cache.clear()
        _gzip_cache[key] = (body, packed)
        return packed


def _order_dup_key(row: dict) -> tuple:
    """Same print only when contract, nanosecond, price, and size all match."""
    legs = row.get("legs") or []
    ns = row.get("ns")
    key = tuple(
        (
            str(leg.get("symbol") or ""),
            ns,
            leg.get("price"),
            int(float(leg.get("size") or 0)),
        )
        for leg in legs
    )
    return key or (str(row.get("ticker") or ""), ns, row.get("money"))


def _duplicate_order_count(orders: list) -> int:
    seen = set()
    dup = 0
    for row in orders or []:
        if not isinstance(row, dict):
            continue
        key = _order_dup_key(row)
        if key in seen:
            dup += 1
        else:
            seen.add(key)
    return dup


_HISTORY_LABEL_CACHE = "saved-labels-3"
_RESOLVED_OPTION_LABELS = {"BULL", "BEAR", "NEUT"}
_LABEL_MATCH_NS = 1_000_000_000
_SAVED_COVER_NS = 2_000_000_000
_SAVED_INDEX_CACHE: dict = {}


def _kanpan_data_root() -> Path:
    env = os.environ.get("SQRC_KANPAN_DATA", "").strip()
    return Path(env) if env else (ROOT / "data" / "live_window")


def _option_label_badge(row: dict) -> str:
    flow = row.get("flow") if isinstance(row.get("flow"), dict) else {}
    for raw in (flow.get("badge"), row.get("direction"), row.get("ocim_direction")):
        text = str(raw or "").upper()
        if text in _RESOLVED_OPTION_LABELS:
            return text
    return "?"


def _norm_option_symbol(value) -> str:
    text = str(value or "").strip().upper().replace(" ", "")
    if text.startswith("O:"):
        text = text[2:]
    return text


def _as_trade_ns(value) -> int:
    """Accept ns, µs, ms, or seconds. History and the saved index do not share one unit."""
    try:
        if isinstance(value, bool):
            return 0
        if isinstance(value, int):
            raw = value
        elif isinstance(value, str) and value.strip().lstrip("-").isdigit():
            raw = int(value.strip())
        else:
            # Float loses nanoseconds above 2^53. Only use it for non-integer stamps.
            raw = int(value)
    except (TypeError, ValueError):
        return 0
    if raw <= 0:
        return 0
    if raw < 10**11:
        return raw * 1_000_000_000
    if raw < 10**14:
        return raw * 1_000_000
    if raw < 10**17:
        return raw * 1_000
    return raw


def _trade_day_of(ns: int) -> str:
    if not ns:
        return ""
    try:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        return datetime.fromtimestamp(ns / 1_000_000_000, ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    except (OverflowError, OSError, ValueError):
        return ""


def _option_trade_id(row: dict, leg: dict | None = None) -> str:
    leg = leg or {}
    for raw in (row.get("trade_id"), row.get("i"), leg.get("trade_id"), row.get("event_key")):
        text = str(raw or "").strip()
        if text and text not in {"0", "None"}:
            # event_key is only a trade id when it is the bare id, not a joined key.
            if raw is row.get("event_key") and "|" in text:
                continue
            return text
    return ""


def _normalize_saved_option(row: dict, day: str = "") -> dict | None:
    """One already-seen large order. Display rows keep the contract on the leg."""
    if not isinstance(row, dict):
        return None
    leg = {}
    legs = row.get("legs")
    if isinstance(legs, list) and legs and isinstance(legs[0], dict):
        leg = legs[0]
    symbol = _norm_option_symbol(
        row.get("symbol") or row.get("contract") or leg.get("symbol") or row.get("name_en") or ""
    )
    ns = _as_trade_ns(row.get("ns") or row.get("ts_ns") or row.get("execution_ts") or leg.get("ns") or 0)
    if not ns and day and row.get("time"):
        ns = _as_trade_ns(0)
        try:
            from datetime import datetime
            from zoneinfo import ZoneInfo
            stamp = datetime.strptime(f"{day[:10]} {str(row.get('time'))[:8]}", "%Y-%m-%d %H:%M:%S")
            ns = int(stamp.replace(tzinfo=ZoneInfo("America/New_York")).timestamp() * 1_000_000_000)
        except ValueError:
            ns = 0
    try:
        price_raw = row.get("price") if row.get("price") is not None else leg.get("price")
        size_raw = row.get("size") if row.get("size") is not None else leg.get("size")
        if size_raw is None:
            size_raw = row.get("qty") if row.get("qty") is not None else leg.get("qty")
        price = round(float(price_raw or 0), 2)
        size = int(float(size_raw or 0))
    except (TypeError, ValueError):
        return None
    if not symbol or not ns or size <= 0:
        return None
    bid = row.get("bid") if row.get("bid") is not None else leg.get("bid")
    ask = row.get("ask") if row.get("ask") is not None else leg.get("ask")
    quote_ts = row.get("quote_ts") if row.get("quote_ts") is not None else leg.get("quote_ts")
    quote_ns = _as_trade_ns(quote_ts) if quote_ts not in (None, "") else None
    quote_ok = False
    try:
        quote_ok = bool(lt.nbbo.quote_valid_for_direction(bid, ask, quote_ns, ns))
    except Exception:
        quote_ok = False
    flow = row.get("flow") if isinstance(row.get("flow"), dict) else {}
    return {
        "symbol": symbol,
        "ns": ns,
        "price": price,
        "size": size,
        "bid": bid,
        "ask": ask,
        "quote_ts": quote_ns,
        "quote_ok": quote_ok,
        "badge": _option_label_badge(row),
        "side": row.get("side") or "",
        "reason": row.get("reason") or row.get("ocim_reason") or "",
        "nbbo_pos": flow.get("nbbo_pos", row.get("nbbo_pos")),
        "right": row.get("right") or leg.get("right") or "",
        "trade_id": _option_trade_id(row, leg),
        "day": _trade_day_of(ns),
    }


def _prefer_saved_option(old: dict | None, new: dict) -> dict:
    if old is None:
        return new
    old_ok = old.get("badge") in _RESOLVED_OPTION_LABELS
    new_ok = new.get("badge") in _RESOLVED_OPTION_LABELS
    if new_ok and not old_ok:
        return new
    if old_ok and not new_ok:
        return old
    if new.get("quote_ok") and not old.get("quote_ok"):
        return new
    return old


def _saved_option_label_index(day: str) -> dict:
    """Labels the live window already resolved.

    On the PC the 12/31 labels were carried into the Saturday process index
    index/2027-01-02.sqlite and the compute snapshot. index/2026-12-31.sqlite
    can hold the same prints with every direction still ?.
    """
    day = str(day or "")[:10]
    stamp = _history_file_stamp(day)
    cached = _SAVED_INDEX_CACHE.get(day)
    if cached and cached[0] == stamp:
        return cached[1]
    data = _kanpan_data_root()
    rows: list[dict] = []
    by_id: dict[str, dict] = {}

    def add(row: dict | None) -> None:
        item = _normalize_saved_option(row, day) if row else None
        if item is None or item.get("day") != day:
            return
        rows.append(item)
        tid = item.get("trade_id") or ""
        if tid:
            by_id[tid] = _prefer_saved_option(by_id.get(tid), item)

    try:
        tape_nbbo = data / "nbbo"
        from quant_lab.live_nbbo import load_records
        for rec in load_records(tape_nbbo / f"{day}.jsonl").values():
            add(rec)
    except Exception:
        pass
    spool = data / "spool" / day / "events.jsonl"
    if spool.is_file():
        try:
            for line in spool.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if isinstance(rec, dict) and rec.get("kind") != "dark":
                    add(rec)
        except Exception:
            pass
    snap_path = data / "compute" / "snapshot.json"
    if snap_path.is_file():
        try:
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
        except Exception:
            snap = {}
        for rec in snap.get("options") or []:
            add(rec)
    index_dir = data / "index"
    if index_dir.is_dir():
        from quant_lab.kanpan_store import connect
        for path in sorted(index_dir.glob("*.sqlite")):
            conn = None
            try:
                conn = connect(path.stem, data)
                for payload, bid, ask, quote_ts, direction in conn.execute(
                    "SELECT payload, bid, ask, quote_ts, direction FROM option_large"
                ):
                    rec = json.loads(payload)
                    if not isinstance(rec, dict):
                        continue
                    if rec.get("bid") is None and bid is not None:
                        rec["bid"] = bid
                    if rec.get("ask") is None and ask is not None:
                        rec["ask"] = ask
                    if rec.get("quote_ts") is None and quote_ts is not None:
                        rec["quote_ts"] = quote_ts
                    if _option_label_badge(rec) == "?" and str(direction or "").upper() in _RESOLVED_OPTION_LABELS:
                        rec["direction"] = direction
                    add(rec)
            except Exception:
                pass
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
    by_symbol: dict[str, list] = {}
    for item in rows:
        by_symbol.setdefault(item["symbol"], []).append(item)
    for symbol, group in by_symbol.items():
        group.sort(key=lambda item: int(item.get("ns") or 0))
        by_symbol[symbol] = group
    built = {"rows": rows, "by_id": by_id, "by_symbol": by_symbol}
    _SAVED_INDEX_CACHE[day] = (stamp, built)
    return built


def _match_saved_option(index: dict, symbol: str, ns: int, price: float, size: int, trade_id: str = "") -> dict | None:
    """Trade id first, then symbol + size + cent price + time within one second."""
    if not isinstance(index, dict):
        return None
    tid = str(trade_id or "").strip()
    if tid:
        hit = (index.get("by_id") or {}).get(tid)
        if hit is not None:
            return hit
    want_symbol = _norm_option_symbol(symbol)
    want_ns = _as_trade_ns(ns)
    try:
        want_price = round(float(price), 2)
        want_size = int(float(size))
    except (TypeError, ValueError):
        return None
    if not want_symbol or not want_ns or want_size <= 0:
        return None
    best = None
    best_delta = None
    group = (index.get("by_symbol") or {}).get(want_symbol) or []
    stamps = [int(item.get("ns") or 0) for item in group]
    left = bisect.bisect_left(stamps, want_ns - _LABEL_MATCH_NS)
    right = bisect.bisect_right(stamps, want_ns + _LABEL_MATCH_NS)
    for item in group[left:right]:
        if item.get("size") != want_size or item.get("price") != want_price:
            continue
        delta = abs(int(item.get("ns") or 0) - want_ns)
        if best is None:
            best, best_delta = item, delta
            continue
        item_ok = item.get("badge") in _RESOLVED_OPTION_LABELS
        best_ok = best.get("badge") in _RESOLVED_OPTION_LABELS
        if item_ok and not best_ok:
            best, best_delta = item, delta
        elif item_ok == best_ok and delta < best_delta:
            best, best_delta = item, delta
        elif item_ok == best_ok and delta == best_delta:
            best = _prefer_saved_option(best, item)
    return best


def _restore_saved_option_labels(tape, day: str) -> int:
    """Put a previously resolved label back on the history print before recompute."""
    index = _saved_option_label_index(day)
    if not index:
        return 0
    restored = 0
    for row in tape.options.all():
        try:
            symbol = str(row.get("symbol") or "")
            ns = int(row.get("ns") or 0)
            price = round(float(row.get("price") or 0), 2)
            size = int(float(row.get("size") or 0))
        except (TypeError, ValueError):
            continue
        saved = _match_saved_option(index, symbol, ns, price, size, str(row.get("trade_id") or ""))
        if not saved:
            continue
        if saved.get("quote_ok"):
            saved_ns = int(saved["ns"])
            if saved_ns != ns and ns % 1_000_000_000 == 0:
                row["ns"] = saved_ns
            row["q"] = [float(saved["bid"]), float(saved["ask"]), int(saved["quote_ts"])]
            row["quote_ts"] = int(saved["quote_ts"])
            tape.judge(row)
        if saved.get("badge") in _RESOLVED_OPTION_LABELS:
            row["saved_direction"] = saved["badge"]
            row["saved_reason"] = saved.get("reason") or ""
            row["saved_nbbo_pos"] = saved.get("nbbo_pos")
            if saved.get("side"):
                row["side"] = saved["side"]
            restored += 1
    if restored:
        tape.options.changed += 1
    return restored


def _apply_saved_option_labels(orders: list[dict], day: str) -> list[dict]:
    """History badges follow the saved label. Unseen backfill stays ?."""
    index = _saved_option_label_index(day)
    out = []
    for row in orders:
        item = dict(row)
        leg = (item.get("legs") or [{}])[0] if item.get("legs") else {}
        if not isinstance(leg, dict):
            leg = {}
        try:
            symbol = str(leg.get("symbol") or item.get("symbol") or "")
            ns = int(item.get("ns") or leg.get("ns") or 0)
            price = round(float(leg.get("price") if leg.get("price") is not None else item.get("price") or 0), 2)
            size = int(float(leg.get("size") if leg.get("size") is not None else item.get("size") or 0))
        except (TypeError, ValueError):
            if _option_label_badge(item) not in _RESOLVED_OPTION_LABELS and not item.get("reason"):
                item["reason"] = "盘后补录，无报价"
            out.append(item)
            continue
        trade_id = str(item.get("trade_id") or leg.get("trade_id") or "")
        saved = _match_saved_option(index, symbol, ns, price, size, trade_id) if symbol and ns else None
        badge = _option_label_badge(item)
        if saved and saved.get("badge") in _RESOLVED_OPTION_LABELS:
            item = _stamp_saved_option_label(item, saved)
        elif badge not in _RESOLVED_OPTION_LABELS:
            if saved is None:
                item["reason"] = "盘后补录，无报价"
            elif not item.get("reason"):
                item["reason"] = saved.get("reason") or "没有成交当时的报价"
        if _option_label_badge(item) not in _RESOLVED_OPTION_LABELS and not item.get("reason"):
            item["reason"] = "没有成交当时的报价"
        out.append(item)
    return out


def _stamp_saved_option_label(row: dict, saved: dict) -> dict:
    item = dict(row)
    legs = [dict(leg) if isinstance(leg, dict) else leg for leg in (item.get("legs") or [])]
    if saved.get("quote_ok") and legs and isinstance(legs[0], dict):
        legs[0]["bid"] = saved.get("bid")
        legs[0]["ask"] = saved.get("ask")
        legs[0]["quote_ts"] = saved.get("quote_ts")
        if int(saved.get("ns") or 0):
            legs[0]["ns"] = int(saved["ns"])
            item["ns"] = int(saved["ns"])
        item["bid"] = saved.get("bid")
        item["ask"] = saved.get("ask")
        item["quote_ts"] = saved.get("quote_ts")
    item["legs"] = legs
    badge = saved["badge"]
    item["direction"] = badge
    item["ocim_direction"] = badge
    item["side"] = saved.get("side") or {"BULL": "bull", "BEAR": "bear", "NEUT": "pin"}.get(badge, item.get("side"))
    if saved.get("reason"):
        item["reason"] = saved["reason"]
    flow = dict(item.get("flow") or {})
    flow["badge"] = badge
    flow["tier"] = {"BULL": "bull", "BEAR": "bear", "NEUT": "neut"}.get(badge, "unk")
    if saved.get("nbbo_pos") is not None:
        flow["nbbo_pos"] = saved.get("nbbo_pos")
    item["flow"] = flow
    item["label_source"] = "saved"
    if saved.get("trade_id"):
        item["trade_id"] = saved["trade_id"]
    return item


def _saved_window(index: dict, symbol: str, ns: int, window_ns: int) -> list[dict]:
    group = (index.get("by_symbol") or {}).get(_norm_option_symbol(symbol)) or []
    if not group:
        return []
    stamps = [int(item.get("ns") or 0) for item in group]
    left = bisect.bisect_left(stamps, ns - window_ns)
    right = bisect.bisect_right(stamps, ns + window_ns)
    return group[left:right]


def _collapse_saved_rows(rows: list[dict]) -> list[dict]:
    """One saved print per trade. A labeled copy wins over a ? copy."""
    chosen: dict[tuple, dict] = {}
    order: list[tuple] = []
    for item in rows:
        tid = str(item.get("trade_id") or "")
        key = ("id", tid) if tid else ("leg", item["symbol"], item["ns"], item["price"], item["size"])
        if key not in chosen:
            order.append(key)
            chosen[key] = item
        else:
            chosen[key] = _prefer_saved_option(chosen[key], item)
    collapsed = [chosen[key] for key in order]
    # A whole-second copy of a millisecond print is the same trade.
    groups: dict[tuple, list] = {}
    for item in collapsed:
        groups.setdefault((item["symbol"], item["ns"] // 1_000_000_000, item["price"], item["size"]), []).append(item)
    drop = set()
    for group in groups.values():
        precise = [item for item in group if int(item["ns"]) % 1_000_000_000]
        whole = [item for item in group if int(item["ns"]) % 1_000_000_000 == 0]
        if precise and whole:
            for item in whole:
                drop.add(id(item))
    return [item for item in collapsed if id(item) not in drop]


def _display_saved_option(item: dict, seq: int) -> dict:
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from quant_lab.kanpan_direction import classify_option
    from quant_lab.live_monitor import option_underlying
    from quant_lab.live_nbbo import parse_occ_contract

    symbol = item["symbol"]
    parsed = parse_occ_contract(symbol) or {}
    ns = int(item["ns"])
    price = float(item["price"])
    size = int(item["size"])
    badge = item.get("badge") or "?"
    if badge not in _RESOLVED_OPTION_LABELS and item.get("quote_ok"):
        got = classify_option({
            "symbol": symbol, "right": item.get("right") or parsed.get("right") or "",
            "price": price, "size": size, "bid": item.get("bid"), "ask": item.get("ask"),
            "quote_ts": item.get("quote_ts"), "ns": ns,
        })
        badge = got.get("direction") or "?"
        item = item | {"side": got.get("side") or item.get("side"), "nbbo_pos": got.get("nbbo_pos")}
    when = datetime.fromtimestamp(ns / 1_000_000_000, ZoneInfo("America/New_York")).strftime("%H:%M:%S")
    expiry = parsed.get("expiry")
    exp = expiry.isoformat() if expiry else ""
    leg = {
        "symbol": symbol,
        "right": item.get("right") or parsed.get("right") or "",
        "strike": parsed.get("strike"),
        "exp": exp,
        "price": price,
        "size": size,
        "bid": item.get("bid"),
        "ask": item.get("ask"),
        "quote_ts": item.get("quote_ts"),
        "ns": ns,
    }
    reason = ""
    if badge not in _RESOLVED_OPTION_LABELS:
        reason = item.get("reason") or "没有成交当时的报价"
    ticker = option_underlying(symbol) or symbol
    return {
        "id": seq,
        "ns": ns,
        "time": when,
        "ticker": ticker,
        "name": symbol,
        "name_en": symbol,
        "lean": "",
        "side": item.get("side") or "",
        "multi": False,
        "money": round(price * size * 100.0, 2),
        "ultra": 1 if price * size * 100.0 >= 10_000_000 else 0,
        "legs": [leg],
        "bid": item.get("bid"),
        "ask": item.get("ask"),
        "quote_ts": item.get("quote_ts"),
        "direction": badge,
        "ocim_direction": badge if badge in _RESOLVED_OPTION_LABELS else "UNKNOWN",
        "flow": {
            "tier": {"BULL": "bull", "BEAR": "bear", "NEUT": "neut"}.get(badge, "unk"),
            "badge": badge if badge in _RESOLVED_OPTION_LABELS else "?",
            "nbbo_pos": item.get("nbbo_pos"),
        },
        "reason": reason,
        "trade_id": item.get("trade_id") or "",
        "label_source": "saved",
        "line": symbol,
    }


def _archive_order_fields(order: dict) -> tuple[str, int, float, int] | None:
    leg = (order.get("legs") or [{}])[0] if order.get("legs") else {}
    if not isinstance(leg, dict):
        leg = {}
    try:
        symbol = _norm_option_symbol(leg.get("symbol") or order.get("symbol") or order.get("name_en") or "")
        ns = _as_trade_ns(order.get("ns") or leg.get("ns") or 0)
        price = round(float(leg.get("price") if leg.get("price") is not None else order.get("price") or 0), 2)
        size = int(float(leg.get("size") if leg.get("size") is not None else order.get("size") or 0))
    except (TypeError, ValueError):
        return None
    if not symbol or not ns or size <= 0:
        return None
    return symbol, ns, price, size


def _archive_has_saved_counterpart(index: dict, order: dict) -> bool:
    fields = _archive_order_fields(order)
    if fields is None:
        return False
    symbol, ns, price, size = fields
    window = _saved_window(index, symbol, ns, _SAVED_COVER_NS)
    if not window:
        return False
    if any(int(item.get("size") or 0) == size for item in window):
        return True
    if sum(int(item.get("size") or 0) for item in window) == size:
        return True
    if any(item.get("price") == price for item in window):
        return True
    return False


def _dedupe_option_legs(orders: list[dict]) -> list[dict]:
    """A leg identity may appear in only one displayed order."""
    seen = set()
    out = []
    for order in orders:
        legs = []
        for leg in order.get("legs") or []:
            if not isinstance(leg, dict):
                continue
            try:
                key = (
                    _norm_option_symbol(leg.get("symbol") or ""),
                    _as_trade_ns(leg.get("ns") or order.get("ns") or 0),
                    round(float(leg.get("price") or 0), 2),
                    int(float(leg.get("size") or 0)),
                )
            except (TypeError, ValueError):
                continue
            if key in seen:
                continue
            seen.add(key)
            legs.append(leg)
        if not legs:
            continue
        item = dict(order)
        item["legs"] = legs
        out.append(item)
    return out


def _history_orders_from_saved(archive_orders: list[dict], day: str) -> list[dict]:
    """Show saved live orders for the covered part of the day. Archive only fills gaps."""
    index = _saved_option_label_index(day)
    saved_rows = _collapse_saved_rows(list(index.get("rows") or []))
    if not saved_rows:
        filled = []
        for order in archive_orders:
            item = dict(order)
            if _option_label_badge(item) not in _RESOLVED_OPTION_LABELS and not item.get("reason"):
                item["reason"] = "盘后补录，无报价"
            filled.append(item)
        return _dedupe_option_legs(filled)
    # Rebuild the lookup from the collapsed rows so a ? duplicate cannot hide a label.
    by_symbol: dict[str, list] = {}
    for item in saved_rows:
        by_symbol.setdefault(item["symbol"], []).append(item)
    for group in by_symbol.values():
        group.sort(key=lambda item: int(item.get("ns") or 0))
    cover = {"rows": saved_rows, "by_symbol": by_symbol, "by_id": index.get("by_id") or {}}
    last_saved = max(int(item["ns"]) for item in saved_rows)
    shown = [_display_saved_option(item, seq) for seq, item in enumerate(saved_rows, start=1)]
    next_id = len(shown) + 1
    for order in archive_orders:
        fields = _archive_order_fields(order)
        if fields is None:
            continue
        _symbol, ns, _price, _size = fields
        if ns <= last_saved and _archive_has_saved_counterpart(cover, order):
            continue
        item = dict(order)
        item["id"] = next_id
        next_id += 1
        if _option_label_badge(item) not in _RESOLVED_OPTION_LABELS:
            item["reason"] = "盘后补录，无报价"
        shown.append(item)
    shown = _dedupe_option_legs(shown)
    shown.sort(key=lambda row: (-int(row.get("ns") or 0), -int(row.get("id") or 0)))
    return shown


def _restore_saved_option_quotes(tape, day: str) -> int:
    """Copy causal quotes from the saved nbbo sidecars onto history prints.

    Archive rows are often stamped to the whole second. The saved large-order
    row keeps the millisecond time and the quote that the compute snapshot used.
    """
    saved = list((getattr(tape, "persisted_nbbo", None) or {}).values())
    if not saved:
        try:
            tape.load_nbbo_sidecar(day)
        except Exception:
            saved = []
        else:
            saved = list((getattr(tape, "persisted_nbbo", None) or {}).values())
    # The live label store still has the quote the snapshot used, even when the
    # raw nbbo sidecar was deleted.
    seen_saved = set()
    for rec in (_saved_option_label_index(day).get("rows") or []):
        if not isinstance(rec, dict) or not rec.get("quote_ok"):
            continue
        mark = (rec.get("symbol"), rec.get("ns"), rec.get("price"), rec.get("size"))
        if mark in seen_saved:
            continue
        seen_saved.add(mark)
        saved.append(rec)
    by_exact = {}
    by_second = {}
    for rec in saved:
        try:
            symbol = str(rec.get("symbol") or "")
            ns = int(rec.get("ns") or 0)
            price = round(float(rec.get("price") or 0), 4)
            size = int(float(rec.get("size") or 0))
        except (TypeError, ValueError):
            continue
        if not symbol or not ns:
            continue
        by_exact[(symbol, ns, price, size)] = rec
        by_second.setdefault((symbol, ns // 1_000_000_000, price, size), []).append(rec)
    restored = 0
    for row in tape.options.all():
        try:
            symbol = str(row.get("symbol") or "")
            ns = int(row.get("ns") or 0)
            price = round(float(row.get("price") or 0), 4)
            size = int(float(row.get("size") or 0))
        except (TypeError, ValueError):
            continue
        if lt.nbbo.quote_valid_for_direction((row.get("q") or [None, None, None])[0], (row.get("q") or [None, None])[1], (row.get("q") or [None, None, None])[2] if len(row.get("q") or []) > 2 else None, ns):
            continue
        rec = by_exact.get((symbol, ns, price, size))
        if rec is None:
            group = by_second.get((symbol, ns // 1_000_000_000, price, size)) or []
            rec = group[0] if len(group) == 1 else None
        if not rec:
            continue
        try:
            bid, ask, q_ns = float(rec["bid"]), float(rec["ask"]), int(rec["quote_ts"])
            saved_ns = int(rec.get("ns") or ns)
        except (KeyError, TypeError, ValueError):
            continue
        trade_ns = saved_ns if lt.nbbo.quote_valid_for_direction(bid, ask, q_ns, saved_ns) else ns
        if not lt.nbbo.quote_valid_for_direction(bid, ask, q_ns, trade_ns):
            continue
        if trade_ns != ns and ns % 1_000_000_000 == 0:
            row["ns"] = trade_ns
        row["q"] = [bid, ask, q_ns]
        row["quote_ts"] = q_ns
        if rec.get("quote_source"):
            row["quote_source"] = rec.get("quote_source")
        tape.judge(row)
        restored += 1
    if restored:
        tape.options.changed += 1
    return restored


def _collapse_second_twins(tape) -> int:
    """Drop a whole-second archive twin when the same print already has milliseconds."""
    groups: dict[tuple, list] = {}
    for row in tape.options.all():
        try:
            ns = int(row.get("ns") or 0)
            key = (
                str(row.get("symbol") or ""),
                ns // 1_000_000_000,
                round(float(row.get("price") or 0), 4),
                int(float(row.get("size") or 0)),
            )
        except (TypeError, ValueError):
            continue
        groups.setdefault(key, []).append(row)
    drop_ids = set()
    for group in groups.values():
        precise = [row for row in group if int(row.get("ns") or 0) % 1_000_000_000]
        whole = [row for row in group if int(row.get("ns") or 0) % 1_000_000_000 == 0]
        if not precise or not whole:
            continue
        precise_ids = {str(row.get("trade_id") or "") for row in precise if row.get("trade_id")}
        for row in whole:
            trade_id = str(row.get("trade_id") or "")
            # Distinct trade ids are separate prints, even in the same second.
            if trade_id and precise_ids and trade_id not in precise_ids:
                continue
            drop_ids.add(row.get("id"))
    if not drop_ids:
        return 0
    return tape.options.drop_matching(lambda row: row.get("id") in drop_ids)


def _kanpan_now():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York"))


def _kanpan_calendar_today() -> str:
    return _kanpan_now().strftime("%Y-%m-%d")


def _last_completed_trading_day() -> str:
    """Last NYSE session that has already closed. Skips weekends and holidays such as 2027-01-01."""
    from quant_lab.m01_m02_report import last_completed_trading_day
    return last_completed_trading_day(_kanpan_now()).isoformat()


def _is_trading_day(day: str) -> bool:
    from datetime import datetime
    from quant_lab.m01_m02_report import _is_trading_day as trading
    try:
        return bool(trading(datetime.strptime(day, "%Y-%m-%d").date()))
    except Exception:
        return False


def _kanpan_session_open(day: str) -> bool:
    try:
        from quant_lab.kanpan_compute import _session_closed
        return not _session_closed(day)
    except Exception:
        return False


def _local_data_days() -> list[str]:
    data = Path(os.environ["SQRC_KANPAN_DATA"]) if os.environ.get("SQRC_KANPAN_DATA", "").strip() else (ROOT / "data" / "live_window")
    found: set[str] = set()
    for name in ("index", "dark", "nbbo"):
        folder = data / name
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            stamp = path.stem[:10] if path.suffix else path.name[:10]
            if DAY_RE.fullmatch(stamp):
                found.add(stamp)
    return sorted(found, reverse=True)


def _display_history_day(source) -> str:
    """Closed-day page day. Does not require compute to have written option_fallback_day."""
    # Replay and the monolith keep serving the process day. A Saturday clock
    # must not replace a live replay or a demo page with yesterday's history.
    if not getattr(source, "split_snapshot", False):
        return ""
    if os.environ.get("SQRC_KANPAN_REPLAY", "").strip() == "1":
        return ""
    if os.environ.get("SQRC_KANPAN_DEMO", "").strip() == "1":
        return ""
    proc = str(getattr(source, "day", "") or "")[:10]
    cal = _kanpan_calendar_today()
    snap = getattr(source, "_snap", None) or {}
    if proc and proc == cal and _kanpan_session_open(proc):
        return ""
    # Weekends and holidays, including 2027-01-01, are not a completed session.
    # The default page must use the same day as /api/history for that session.
    if not _is_trading_day(cal) or (proc and proc == cal and not _kanpan_session_open(proc)):
        return _last_completed_trading_day()
    marked = _source_fallback_day(source)
    if marked and _is_trading_day(marked):
        return marked
    if proc and _is_trading_day(proc) and not _kanpan_session_open(proc):
        return proc
    return ""


def _source_fallback_day(source) -> str:
    refresh = getattr(source, "refresh", None)
    if callable(refresh):
        try:
            refresh()
        except Exception:
            pass
    snap = getattr(source, "_snap", None) or {}
    day = str(snap.get("option_fallback_day") or snap.get("dark_fallback_day") or "")[:10]
    if DAY_RE.fullmatch(day or ""):
        return day
    body = _data_snapshot or b""
    for marker in (b'"option_fallback_day":"', b'"dark_fallback_day":"'):
        at = body.find(marker)
        if at < 0:
            continue
        start = at + len(marker)
        got = body[start:start + 10].decode("ascii", "ignore")
        if DAY_RE.fullmatch(got):
            return got
    return ""


def _publish_fallback_data(day: str, payload: dict) -> None:
    """Prebuild the closed-day /data body so requests do not parse or gzip-rebuild JSON."""
    global _data_fallback_bytes, _data_fallback_gzip, _data_fallback_day, _data_fallback_ready
    served = dict(payload)
    served["option_fallback_day"] = day
    served["dark_fallback_day"] = day
    served["history"] = False
    served["option_count"] = len(served.get("options") or [])
    served["dark_count"] = len(served.get("dark") or [])
    body = json.dumps(served, ensure_ascii=False, separators=(",", ":")).encode()
    _data_fallback_bytes = body
    _data_fallback_gzip = _gzip_bytes(body)
    _data_fallback_day = day
    _data_fallback_ready = bool(served.get("options") or served.get("dark"))


def _history_cache_dir() -> Path:
    data = Path(os.environ["SQRC_KANPAN_DATA"]) if os.environ.get("SQRC_KANPAN_DATA", "").strip() else (ROOT / "data" / "live_window")
    folder = data / "health" / "history-cache"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _adopt_history_files(day: str) -> bool:
    """Load bytes the fill process already wrote. HTTP threads only read the result."""
    global _data_fallback_bytes, _data_fallback_gzip, _data_fallback_day, _data_fallback_ready
    folder = _history_cache_dir()
    done = folder / f"{day}.done"
    hist = folder / f"{day}.json"
    data_path = folder / f"{day}.data.json"
    if not done.is_file() or not hist.is_file():
        return False
    try:
        if done.read_text(encoding="utf-8").strip() != _HISTORY_LABEL_CACHE:
            return False
        body = hist.read_bytes()
        data_body = data_path.read_bytes() if data_path.is_file() else b""
    except OSError:
        return False
    with _hist_lock:
        _hist_byte_cache[day] = {"stamp": ("file",), "at": time.time(), "code": 200, "body": body, "ready": True}
    if data_body:
        try:
            filled = json.loads(data_body.decode("utf-8"))
        except Exception:
            filled = {}
        # An empty history day must not replace a page that is already showing rows.
        if filled.get("options") or filled.get("dark"):
            _data_fallback_bytes = data_body
            _data_fallback_gzip = _gzip_bytes(data_body)
            _data_fallback_day = day
            _data_fallback_ready = True
    return True


def closed_day_data_bytes(source) -> bytes | None:
    """Serve the finished backfill for the closed-day fallback. Other history days do not replace it."""
    if not getattr(source, "split_snapshot", False):
        return None
    day = _display_history_day(source)
    if not day:
        return None
    if _data_fallback_ready and _data_fallback_bytes and _data_fallback_day == day:
        return _data_fallback_bytes
    if _adopt_history_files(day) and _data_fallback_day == day:
        return _data_fallback_bytes
    payload = _hist_payload.get(day)
    if isinstance(payload, dict) and not payload.get("filling") and (payload.get("options") or payload.get("dark")):
        _publish_fallback_data(day, payload)
        return _data_fallback_bytes
    kick_history_fill(source, day)
    return None


def _write_history_files(day: str, body: bytes, payload: dict, folder: Path | None = None) -> None:
    folder = folder or _history_cache_dir()
    served = dict(payload)
    served["option_fallback_day"] = day
    served["dark_fallback_day"] = day
    served["history"] = False
    served["option_count"] = len(served.get("options") or [])
    served["dark_count"] = len(served.get("dark") or [])
    data_body = json.dumps(served, ensure_ascii=False, separators=(",", ":")).encode()
    for name, raw in ((f"{day}.json", body), (f"{day}.data.json", data_body)):
        path = folder / name
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(raw)
        tmp.replace(path)
    (folder / f"{day}.done").write_text(_HISTORY_LABEL_CACHE, encoding="utf-8")


def _history_fill_process() -> bool:
    return os.environ.get("SQRC_HISTORY_FILL_PROCESS", "").strip() == "1"


def _watch_history_file(source, day: str, folder: Path | None = None) -> None:
    global _data_fallback_bytes, _data_fallback_gzip, _data_fallback_day
    deadline = time.time() + 180
    while time.time() < deadline:
        if _adopt_history_files(day):
            fallback = _display_history_day(source)
            if fallback == day and _data_fallback_day != day:
                data_path = _history_cache_dir() / f"{day}.data.json"
                if data_path.is_file():
                    _adopt_history_files(day)
            _history_log(f"ready {day}")
            break
        time.sleep(0.2)
    with _hist_fill_lock:
        _hist_filling.discard(day)


def kick_history_fill(source, day: str) -> None:
    """Build one history day off the HTTP thread. Private-archive sync stays here."""
    day = str(day or "")[:10]
    with _hist_fill_lock:
        if day in _hist_filling:
            return
        _hist_filling.add(day)
    if _history_fill_process():
        data = os.environ.get("SQRC_KANPAN_DATA", "").strip()
        cmd = [sys.executable, str(ROOT / "scripts" / "live_window.py"), "--history-fill", day]
        if data:
            cmd += ["--root", data]
        log_path = _history_cache_dir() / f"{day}.log"
        log_fh = log_path.open("ab")
        subprocess.Popen(cmd, cwd=str(ROOT), stdout=log_fh, stderr=log_fh)
        _history_log(f"start {day}")
        threading.Thread(target=_watch_history_file, args=(source, day, _history_cache_dir()), name=f"kanpan-history-watch-{day}", daemon=True).start()
        return

    gen = _hist_fill_gen
    cache_folder = _history_cache_dir()

    def run():
        _history_log(f"start {day}")
        try:
            payload = history_payload(source, day)
            if gen != _hist_fill_gen:
                _history_log(f"stale {day}")
                return
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
            code = 400 if payload.get("error") else 200
            stamp = _history_file_stamp(day)
            with _hist_lock:
                _hist_byte_cache[day] = {"stamp": stamp, "at": time.time(), "code": code, "body": body, "ready": True}
                _hist_payload[day] = payload
            options = payload.get("options") or []
            _history_log(
                f"done {day} options={len(options)} dark={len(payload.get('dark') or [])} "
                f"dup_orders={_duplicate_order_count(options)}"
            )
            if gen != _hist_fill_gen:
                _history_log(f"stale {day}")
                return
            fallback = _display_history_day(source)
            if fallback == day and (options or payload.get("dark")):
                _publish_fallback_data(day, payload)
            _write_history_files(day, body, payload, cache_folder)
        except Exception as exc:
            _history_log(f"error {day} {type(exc).__name__}: {exc}")
        finally:
            with _hist_fill_lock:
                _hist_filling.discard(day)

    threading.Thread(target=run, name=f"kanpan-history-{day}", daemon=True).start()


def history_response_bytes(source, day: str) -> tuple[int, bytes]:
    """Return a cached history day. A miss starts a background fill and does not wait."""
    day = str(day or "")[:10]
    if not DAY_RE.fullmatch(day):
        body = json.dumps({"error": "bad day", "day": day}, ensure_ascii=False).encode()
        return 400, body
    split_today = (
        getattr(source, "split_snapshot", False)
        and day == str(getattr(source, "day", "") or "")[:10]
        and _display_history_day(source) != day
    )
    stamp = getattr(source, "_mtime", None) if split_today else _history_file_stamp(day)
    fresh_for = 1.0 if split_today else 3600.0

    def cached():
        hit = _hist_byte_cache.get(day)
        if not hit:
            return None
        if not split_today and hit.get("ready"):
            return hit["code"], hit["body"]
        if hit["stamp"] == stamp and time.time() - float(hit["at"] or 0) < fresh_for:
            return hit["code"], hit["body"]
        return None

    with _hist_lock:
        got = cached()
        if got is not None:
            return got
    if split_today:
        payload = history_payload(source, day)
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        code = 400 if payload.get("error") else 200
        with _hist_lock:
            _hist_byte_cache[day] = {"stamp": stamp, "at": time.time(), "code": code, "body": body, "ready": True}
        return code, body
    with _hist_lock:
        ready = _hist_byte_cache.get(day)
        if ready and ready.get("ready"):
            return ready["code"], ready["body"]
    if _adopt_history_files(day):
        hit = _hist_byte_cache.get(day)
        if hit and hit.get("ready"):
            return hit["code"], hit["body"]
    kick_history_fill(source, day)
    body = json.dumps(_history_partial(day), ensure_ascii=False, separators=(",", ":")).encode()
    return 200, body


def _index_dark_rows(day: str) -> list[dict]:
    """Split-mode dark prints live in the sqlite index. History tape only reads jsonl."""
    from quant_lab.kanpan_store import all_dark_payloads, connect, store_path

    env = os.environ.get("SQRC_KANPAN_DATA", "").strip()
    data = Path(env) if env else (ROOT / "data" / "live_window")
    path = data / "index" / f"{str(day)[:10]}.sqlite"
    if not path.is_file():
        return []
    conn = None
    try:
        conn = connect(day, None)
        rows = []
        for row in all_dark_payloads(conn):
            item = dict(row)
            if not item.get("ticker"):
                item["ticker"] = item.get("symbol") or ""
            if item.get("ns") is None and item.get("ts_ns") is not None:
                item["ns"] = item.get("ts_ns")
            rows.append(item)
        return rows
    except Exception:
        return []
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def history_payload(source, day: str) -> dict:
    day = str(day or "")[:10]
    if not DAY_RE.fullmatch(day):
        return {"error": "bad day", "day": day}
    split_today = (
        getattr(source, "split_snapshot", False)
        and day == str(getattr(source, "day", "") or "")[:10]
        and _display_history_day(source) != day
    )
    stamp = getattr(source, "_mtime", None) if split_today else None
    with _hist_lock:
        cached = _hist_payload.get(day)
        if cached is not None and not split_today:
            return dict(cached)
        if split_today and isinstance(cached, dict) and cached.get("_stamp") == stamp and time.time() - float(cached.get("_at") or 0) < 1.0:
            return dict(cached["payload"])
    if (isinstance(source, Demo) and day == time.strftime("%Y-%m-%d")) or split_today:
        state = None
        if split_today and _data_snapshot:
            try:
                state = json.loads(_data_snapshot.decode("utf-8"))
            except Exception:  # noqa: BLE001
                state = None
        if not isinstance(state, dict):
            state = live_state_payload(source)
        state = state | {"history": True, "history_day": day, "live": False, "option_live": False}
        with _hist_lock:
            _hist_payload[day] = {"_stamp": stamp, "_at": time.time(), "payload": state} if split_today else state
        return dict(state)
    tape = _scratch_history_tape(source, day)
    base = filter_watchlist_state(tape.state())
    allow_dark = set(current_watchlist())
    dark_rows = list(tape.dark.all())
    # Holiday /data uses the history cache. Prints that exist only in the sqlite
    # index must not disappear after that cache is written.
    if not dark_rows:
        dark_rows = _index_dark_rows(day)
        if dark_rows and not (base.get("dark") or []):
            base = dict(base)
            base["dark"] = [r for r in dark_rows if str(r.get("ticker") or "").upper() in allow_dark]
    dark_all = [lt.slim_dark(r) for r in dark_rows if str(r.get("ticker") or "").upper() in allow_dark]
    walls = fv.sanitize_walls(base.get("gex_walls") or {})
    base = attach_flow_views(base | {"gex_walls": walls}, dark_all)
    orders = []
    today = lt.date.fromisoformat(day)
    for o in list(tape.orders or []):
        slim = lt.slim_order(o, spot=None, today=today, volume_map=tape.volume, oi_map=tape.oi, meta_map=tape.recorded_meta)
        packed = slim | {"flow": fv.flow_view(slim)}
        trade_id = str(o.get("trade_id") or "")
        if not trade_id:
            for leg in o.get("legs") or []:
                if isinstance(leg, dict) and leg.get("trade_id"):
                    trade_id = str(leg.get("trade_id"))
                    break
        if trade_id:
            packed["trade_id"] = trade_id
        orders.append(packed)
    orders = _history_orders_from_saved(orders, day)
    allow = set(current_watchlist())
    orders = [r for r in orders if str(r.get("ticker") or "").upper() in allow]
    tops = fv.top_flows(orders)
    state = base | {
        "version": "",
        "history": True,
        "history_day": day,
        "live": False,
        "option_live": False,
        "day": day,
        "option_day": day,
        "options": orders,
        "option_count": len(orders),
        "dark_count": len(dark_all),
        "watchlist": current_watchlist(),
        "flow": {"tide": fv.tide_bundle(orders), "history": [], "top_inflow": tops["inflow"],
                 "top_outflow": tops["outflow"], "dark_top": fv.dark_top(base.get("dark_total") or []), "day": day,
                 "oi_change": {"prior_day": None, "today": None, "rows": []}},
        "dark_flow": {"tide": fv.dark_tide_bundle(dark_all), "history": [], "totals": fv.dark_daily_totals(dark_all)},
        "market_bar": [],
        "market_sentiment": {},
        "oi_walls": oi_walls_payload(),
    }
    with _hist_lock:
        _hist_payload[day] = state
    return dict(state)


_data_lock = threading.Lock()
_data_cache: dict = {"stamp": None, "at": 0.0, "payload": None}
_data_snapshot: bytes | None = None  # latest serialized /data body; HTTP only reads this
_data_source = None
_data_stop: threading.Event | None = None
_data_thread: threading.Thread | None = None
_data_wake = threading.Event()
_data_ready = threading.Event()
_data_build_lock = threading.Lock()
_data_gen = 0
DATA_SNAPSHOT_INTERVAL = 0.75  # background rebuild cadence; HTTP never waits on this
DATA_SNAPSHOT_WAIT = 1.5  # tests / first paint: wait briefly for the first real snapshot


def _data_stamp(source) -> tuple:
    tape = source.tape if isinstance(source, Demo) else source
    options = getattr(tape, "options", None)
    dark = getattr(tape, "dark", None)
    return (
        getattr(options, "changed", 0),
        getattr(dark, "changed", 0),
        int(getattr(tape, "_unk_quote_gen", 0) or 0),
        len(getattr(tape, "orders", []) or []),
        len(getattr(dark, "rows", {}) or {}),
        tuple(current_watchlist()),
        getattr(tape, "day", None),
        getattr(tape, "opt_day", None),
        _dpim_label_mtime(tape),
    )


def _dpim_label_mtime(tape) -> float:
    try:
        from quant_lab.dpim_labels import label_mtime, resolve_label_day
        day = resolve_label_day(getattr(tape, "day", None) or getattr(tape, "opt_day", None))
        return label_mtime(_dpim_label_folder(), day) if day else -1.0
    except Exception:
        return -1.0


_crypto_day_cache: dict = {"at": 0.0, "day": "", "files": {}, "agg": {}, "large_agg": {}, "large": []}


def _crypto_symbol(row: dict) -> str:
    token = str(row.get("symbol") or "").upper().replace("-", "").replace("/", "")
    if token.startswith("BTC"):
        return "BTCUSDT"
    if token.startswith("ETH"):
        return "ETHUSDT"
    return ""


def _crypto_bucket() -> dict:
    return {"buy": 0.0, "sell": 0.0, "buy_n": 0, "sell_n": 0}


def _crypto_flow_view(agg: dict) -> dict:
    out = {}
    for key in ("BTCUSDT", "ETHUSDT", "ALL"):
        bucket = agg.get(key) or _crypto_bucket()
        buy, sell = float(bucket["buy"]), float(bucket["sell"])
        out[key] = {
            "buy": round(buy, 2),
            "sell": round(sell, 2),
            "net": round(buy - sell, 2),
            "buy_n": int(bucket["buy_n"]),
            "sell_n": int(bucket["sell_n"]),
        }
    return out


def _crypto_add(agg: dict, row: dict) -> None:
    side = row.get("side")
    if side not in ("BUY", "SELL"):
        return
    symbol = _crypto_symbol(row)
    if not symbol:
        return
    try:
        money = float(row.get("notional_usd") or row.get("notional") or 0)
    except (TypeError, ValueError):
        return
    if money <= 0:
        return
    for key in (symbol, "ALL"):
        bucket = agg.setdefault(key, _crypto_bucket())
        if side == "BUY":
            bucket["buy"] += money
            bucket["buy_n"] += 1
        else:
            bucket["sell"] += money
            bucket["sell_n"] += 1


def crypto_scan_today() -> dict:
    """Scan today's Binance trade files. Keep running BUY/SELL totals and ≥$100K rows only."""
    from quant_lab.crypto_live import CRYPTO_MIN, default_crypto_dir, iter_jsonl_zst, utc_day

    day = utc_day()
    now = time.time()
    if _crypto_day_cache["day"] == day and now - float(_crypto_day_cache["at"] or 0) < 8:
        return _crypto_day_cache
    if _crypto_day_cache["day"] != day:
        _crypto_day_cache.update(day=day, files={}, agg={}, large_agg={}, large=[])
    folder = default_crypto_dir(ROOT) / day
    files = _crypto_day_cache["files"]
    agg = _crypto_day_cache["agg"]
    large_agg = _crypto_day_cache.setdefault("large_agg", {})
    large = _crypto_day_cache["large"]
    if folder.is_dir():
        try:
            paths = sorted(folder.glob("trades-*.jsonl.zst"))
            rebuild = False
            for path in paths:
                size = path.stat().st_size
                prev = files.get(str(path)) or {}
                if prev and size < int(prev.get("size") or 0):
                    rebuild = True
                    break
            if rebuild:
                files.clear()
                agg.clear()
                large_agg.clear()
                large.clear()
            for path in paths:
                size = path.stat().st_size
                prev = files.get(str(path)) or {"size": 0, "seen": 0}
                if int(prev.get("size") or 0) == size and int(prev.get("seen") or 0) > 0:
                    continue
                seen = int(prev.get("seen") or 0) if size >= int(prev.get("size") or 0) else 0
                n = 0
                for row in iter_jsonl_zst(path):
                    n += 1
                    if n <= seen or not isinstance(row, dict):
                        continue
                    _crypto_add(agg, row)
                    if row.get("side") in ("BUY", "SELL") and float(row.get("notional_usd") or row.get("notional") or 0) >= float(CRYPTO_MIN):
                        _crypto_add(large_agg, row)
                        large.append(row)
                files[str(path)] = {"size": size, "seen": n}
        except Exception:  # noqa: BLE001
            pass
    large.sort(key=lambda r: float(r.get("exchange_ts") or r.get("receive_ts") or 0), reverse=True)
    _crypto_day_cache["at"] = now
    return _crypto_day_cache


def crypto_today_large_trades() -> list[dict]:
    """今天已落盘的 ≥$100K 大单。只读 recorder 文件，不改录制；读失败就退回 latest.json 里的最近一截。"""
    return list(crypto_scan_today().get("large") or [])


def seed_demo_crypto_day() -> None:
    """演示页用：把一小段假成交写进 latest.json 的实时合计，不落原始成交文件。"""
    from quant_lab.crypto_live import default_crypto_dir, et_day, flow_view

    folder = default_crypto_dir(ROOT)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "latest.json"
    try:
        current = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except Exception:  # noqa: BLE001
        current = {}
    if isinstance(current, dict) and current.get("flow_source") == "demo-live" and "structure" not in current:
        return
    now = time.time()
    samples = [
        ("BTCUSDT", "BUY", 97240.0, 0.40, now - 80),
        ("ETHUSDT", "SELL", 3412.0, 8.0, now - 70),
        ("BTCUSDT", "SELL", 97210.0, 1.10, now - 60),
        ("ETHUSDT", "BUY", 3414.0, 12.0, now - 50),
        ("BTCUSDT", "BUY", 97210.0, 4.40, now - 40),
        ("ETHUSDT", "SELL", 3410.2, 54.3, now - 30),
        ("BTCUSDT", "SELL", 97180.5, 2.68, now - 20),
        ("ETHUSDT", "BUY", 3415.0, 38.7, now - 10),
    ]
    agg: dict = {}
    large = []
    for symbol, side, price, size, ts in samples:
        money = round(price * size, 2)
        row = {"symbol": symbol, "side": side, "price": price, "size": size, "notional_usd": money, "exchange_ts": ts, "receive_ts": ts, "exchange": "BINANCE"}
        for key in (symbol, "ALL"):
            bucket = agg.setdefault(key, {"buy": 0.0, "sell": 0.0, "buy_n": 0, "sell_n": 0})
            if side == "BUY":
                bucket["buy"] += money
                bucket["buy_n"] += 1
            else:
                bucket["sell"] += money
                bucket["sell_n"] += 1
        if money >= 100_000:
            large.append(row)
    large.sort(key=lambda r: float(r["exchange_ts"]), reverse=True)
    payload = dict(current) if isinstance(current, dict) else {}
    payload.update({
        "ok": True, "source": "binance", "status": payload.get("status") or "live",
        "updated_at": now, "flow": flow_view(agg), "flow_day": et_day(now),
        "flow_tz": "America/New_York", "flow_source": "demo-live",
        "large_trades": large, "persist": False,
    })
    payload.pop("structure", None)
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def stream_health_payload(source) -> dict:
    """Watchdog snapshot. Reads in-memory counters plus one crypto latest.json."""
    crypto = crypto_payload()
    if hasattr(source, "stream_health"):
        try:
            return source.stream_health(crypto=crypto)
        except TypeError:
            got = source.stream_health()
            if isinstance(got, dict):
                streams = dict(got.get("streams") or {})
                from quant_lab.stream_health import crypto_stream_snapshot
                streams["crypto"] = crypto_stream_snapshot(crypto)
                return got | {"streams": streams}
    from quant_lab.stream_health import empty_payload
    got = empty_payload()
    from quant_lab.stream_health import crypto_stream_snapshot
    got["streams"]["crypto"] = crypto_stream_snapshot(crypto)
    return got


_crypto_live_cache: dict = {"dir": "", "payload": None, "at": 0.0, "stat": None, "result": None}


def _crypto_fresh_at(payload: dict) -> float | None:
    stamps = []
    for key in ("last_trade_at", "last_book_at", "fresh_at", "updated_at"):
        try:
            value = payload.get(key)
            if value is None or value == "":
                continue
            stamps.append(float(value))
        except (TypeError, ValueError):
            continue
    return max(stamps) if stamps else None


def crypto_payload() -> dict:
    """Latest Binance BTC/ETH snapshot written by the separate recorder. Never talks to Alpaca."""
    from quant_lab.crypto_live import default_crypto_dir

    folder_path = default_crypto_dir(ROOT)
    folder = str(folder_path)
    if _crypto_live_cache.get("dir") != folder:
        _crypto_live_cache.update(dir=folder, payload=None, at=0.0, stat=None, result=None)
    latest_path = folder_path / "latest.json"
    try:
        st = latest_path.stat()
        stat_key = (st.st_mtime_ns, st.st_size)
    except OSError:
        stat_key = None
    now = time.time()
    if (
        _crypto_live_cache.get("result") is not None
        and _crypto_live_cache.get("stat") == stat_key
        and now - float(_crypto_live_cache.get("at") or 0.0) < 0.5
    ):
        return dict(_crypto_live_cache["result"])
    try:
        payload = read_latest_payload(ROOT)
    except Exception:  # noqa: BLE001
        payload = empty_crypto_payload()
    payload = dict(payload)
    status = str(payload.get("status") or "")
    readable = payload.get("ok") is True and status not in {"missing", "unreadable"}
    if readable:
        _crypto_live_cache["payload"] = dict(payload)
    elif _crypto_live_cache.get("payload") and recorder_running(ROOT):
        # File write/read glitch: keep the last good in-memory snapshot while the recorder is alive.
        payload = dict(_crypto_live_cache["payload"])
        payload["cached"] = True
    fresh = _crypto_fresh_at(payload)
    if fresh is not None:
        payload["fresh_at"] = fresh
        if payload.get("status") == "live" and payload.get("updated_at") is None:
            payload["updated_at"] = fresh
    rows = payload.get("large_trades") if isinstance(payload.get("large_trades"), list) else []
    payload["large_count"] = len(rows)
    if isinstance(payload.get("flow"), dict):
        payload["flow_source"] = payload.get("flow_source") or "binance-live"
    _crypto_live_cache["stat"] = stat_key
    _crypto_live_cache["at"] = now
    _crypto_live_cache["result"] = dict(payload)
    return payload


def ensure_crypto_recorder() -> None:
    """Start the detached crypto recorder if it is not already running. Failures stay local."""
    if os.environ.get("CRYPTO_RECORDER", "0").strip().lower() not in {"1", "true", "yes", "on"}:
        return
    try:
        if recorder_running(ROOT):
            return
        script = ROOT / "scripts" / "crypto_recorder.py"
        if not script.is_file():
            return
        flags = 0
        kwargs = {}
        if os.name == "nt":
            flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
            kwargs["creationflags"] = flags
        else:
            kwargs["start_new_session"] = True
        log_dir = ROOT / "data" / "live_window" / "crypto"
        log_dir.mkdir(parents=True, exist_ok=True)
        out = open(log_dir / "recorder-out.log", "ab")  # noqa: SIM115 - child keeps the handle
        err = open(log_dir / "recorder-error.log", "ab")  # noqa: SIM115
        subprocess.Popen(  # noqa: S603
            [crypto_recorder_python(), str(script)],
            cwd=str(ROOT),
            stdout=out,
            stderr=err,
            stdin=subprocess.DEVNULL,
            **kwargs,
        )
    except Exception:  # noqa: BLE001
        return


WALL_REFRESH_S = 1800.0  # 未平仓一天才变一次，墙随现价慢慢移动，半小时一次足够
WALL_RETRY_S = 300.0


def refresh_walls_once() -> bool:
    """在单独进程里算墙：一条 SPX 期权链上万合约，放在看盘里算会卡住收数据。"""
    try:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("America/New_York"))
        hm = now.hour * 60 + now.minute
        scripts_dir = str(ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.append(scripts_dir)
        from window_watchdog import market_hours
        if not market_hours(now):
            return True
    except Exception:
        pass
    flag = {"creationflags": 0x08000000} if os.name == "nt" else {}
    names = [t for t in current_watchlist() if TICKER_RE.fullmatch(t)]
    try:
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "refresh_gex_walls.py"), "--tickers", *names],
                           capture_output=True, timeout=600, cwd=str(ROOT), **flag)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def start_wall_refresher(stop: threading.Event) -> None:
    def run():
        stop.wait(20.0)  # 让出启动时最忙的一段
        while not stop.is_set():
            stop.wait(WALL_REFRESH_S if refresh_walls_once() else WALL_RETRY_S)

    threading.Thread(target=run, name="sqrc-walls", daemon=True).start()


_oi_cache: dict[str, tuple] = {}


def oi_detail_payload(ticker: str) -> dict:
    """一只股票各到期日、各价位的 Put / Call 未平仓（refresh_gex_walls.py 算好的小文件）。没有就写明，不补造。"""
    t = str(ticker or "").strip().upper()
    if not TICKER_RE.fullmatch(t):
        return {"error": "股票代码不对"}
    path = ROOT / "data" / "live_window" / "oi" / f"{t}.json"
    try:
        stamp = (str(path), path.stat().st_mtime_ns)
        hit = _oi_cache.get(t)
        if hit and hit[0] == stamp:
            return hit[1]
        got = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(got, dict) or not isinstance(got.get("expiries"), list):
            raise ValueError
    except (OSError, ValueError):
        return {"ticker": t, "ok": False, "note": "没有数据", "expiries": []}
    got = got | {"ok": True, "note": "未平仓是上一交易日收盘的数，今天新开的单还没算进去"}
    _oi_cache[t] = (stamp, got)
    return got


def oi_missing_day(oi_date: str, now=None) -> str:
    """持仓早该包含却没有的那个交易日；不算旧就返回空。未平仓隔天早上才公布，所以只要求到倒数第二个已收盘日。"""
    try:
        import pandas as pd
        from pandas.tseries.holiday import (GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr, USMemorialDay,
                                            USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday)
        now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="America/New_York")
        today = pd.Timestamp(now.date())
        start = today - pd.Timedelta(days=20)
        rules = [Holiday("NewYear", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay,
                 GoodFriday, USMemorialDay, Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
                 Holiday("July4", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
                 Holiday("Christmas", month=12, day=25, observance=nearest_workday)]
        closed = {d for r in rules for d in r.dates(start, today)}
        done = [d for d in pd.bdate_range(start, today) if d not in closed and (d < today or now.hour >= 16)]
        want = done[-2].strftime("%Y-%m-%d")
        return want if oi_date and oi_date < want else ""
    except Exception:  # noqa: BLE001 - 算不出来就不提醒，不乱猜
        return ""


def oi_calendar_payload(symbols: list[str] | None = None) -> dict:
    """多空日历：自选股各到期日的 Put / Call 未平仓合计，不带逐价位明细。没有数据的股票不列。"""
    out = []
    for t in symbols or current_watchlist():
        got = oi_detail_payload(t)
        if got.get("ok") and got.get("expiries"):
            prev = got.get("prev") or {}
            before = prev.get("totals") or {}
            rows = []
            for e in got["expiries"]:
                row = {k: e.get(k) for k in ("exp", "put_oi", "call_oi", "put_wall", "call_wall")}
                if e.get("exp") in before:  # 前一天没有这个到期日就不写变化，不当成 0
                    row |= {"put_chg": e["put_oi"] - before[e["exp"]][0], "call_chg": e["call_oi"] - before[e["exp"]][1]}
                rows.append(row)
            out.append({k: got.get(k) for k in ("ticker", "as_of", "oi_date", "spot")} | {"prev_date": prev.get("oi_date"), "expiries": rows})
    days = [t["oi_date"] for t in out if t.get("oi_date")]
    return {"tickers": out, "oi_missing": oi_missing_day(min(days)) if days else ""}


def oi_walls_payload(symbols: list[str] | None = None) -> dict:
    """Call/Put Wall。先用 gex_levels.json（持仓 × Gamma 最大，看盘自己定时算）；没有的股票退回仓库
    options_chain 的“近 60 天未平仓最多的行权价”。缺文件或缺字段就留空，不补造。"""
    import csv

    names = [str(t).upper() for t in (symbols or current_watchlist())]
    walls: dict[str, dict] = {}
    as_ofs: list[str] = []
    folder = ROOT / "data" / "options_chain"
    try:
        fresh = json.loads((ROOT / "data" / lt.GEX_JSON).read_text(encoding="utf-8-sig")).get("walls") or {}
    except Exception:  # noqa: BLE001
        fresh = {}
    for t in names:
        near = fresh.get(t) if isinstance(fresh, dict) else None
        if isinstance(near, dict) and near.get("source") in ("alpaca", "yahoo") and (near.get("call_wall") or near.get("put_wall")):
            day = str(near.get("as_of") or "")
            walls[t] = {"call_wall": near.get("call_wall"), "put_wall": near.get("put_wall"), "spot": near.get("spot"),
                        "as_of": day, "scope": "gamma_45d"}
            if day:
                as_ofs.append(day)
            continue
        row = {"call_wall": None, "put_wall": None, "spot": None, "as_of": "", "scope": "nearest_60d"}
        path = folder / f"{t}.csv"
        if path.is_file():
            try:
                with path.open(encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.DictReader(f))
                last = rows[-1] if rows else {}
                def _num(v):
                    try:
                        x = float(v)
                    except (TypeError, ValueError):
                        return None
                    return x if x > 0 else None
                row["call_wall"] = _num(last.get("Call墙"))
                row["put_wall"] = _num(last.get("Put墙"))
                row["spot"] = _num(last.get("现价"))
                row["as_of"] = str(last.get("日期") or "")
                if row["as_of"]:
                    as_ofs.append(row["as_of"])
            except Exception:  # noqa: BLE001
                pass
        walls[t] = row
    return {"scope": "nearest_60d", "as_of": max(as_ofs) if as_ofs else "", "walls": walls}


def live_state_payload(source) -> dict:
    base = filter_watchlist_state(source.state())
    walls = fv.sanitize_walls(base.get("gex_walls") or {})
    if not isinstance(source, Demo):
        allow = set(current_watchlist()) | {sym for sym, _ in MARKET_BAR}
        attach_smas({k: v for k, v in walls.items() if str(k).upper() in allow}, "ticker")
    base = attach_flow_views(base | {"gex_walls": walls}, dark_summary_rows(source))
    return base | {"version": page_version(), "market_bar": market_bar(source, base),
                   "market_sentiment": market_sentiment(source),
                   "flow": flow_payload(source, base),
                   "dark_flow": dark_flow_payload(source),
                   "watchlist": current_watchlist(),
                   "crypto": crypto_payload(),
                   "oi_walls": oi_walls_payload()}


def warming_state_payload() -> dict:
    """Cold-start /data body: valid JSON the page can draw while backfill is still warming."""
    version = page_version()
    empty_flow = {"tide": {}, "history": [], "top_inflow": [], "top_outflow": [], "dark_top": [], "day": None,
                  "oi_change": {"prior_day": None, "today": None, "rows": []}}
    empty_dark = {"tide": {}, "history": [], "totals": {"dark_buy": 0.0, "dark_sell": 0.0, "net_flow": 0.0,
                                                       "trade_count": 0, "print_count": 0}}
    return {
        "day": "", "option_day": "", "now": time.strftime("%H:%M:%S"), "top": list(lt.TOP),
        "live": False, "index": [], "options": [], "dark": [], "option_total": [], "dark_total": [],
        "errors": [], "lag": None, "option_live": False, "option_sync": None, "dark_sync": None,
        "option_ready": False, "gex_walls": {}, "dark_ready": "", "stale": False,
        "option_fallback_day": None, "dark_fallback_day": None, "option_count": 0, "dark_count": 0,
        "version": version, "market_bar": [], "market_sentiment": {},
        "flow": empty_flow, "dark_flow": empty_dark, "watchlist": current_watchlist(), "warming": True,
        "crypto": crypto_payload(),
    }


def warming_state_bytes() -> bytes:
    return json.dumps(warming_state_payload(), ensure_ascii=False, separators=(",", ":")).encode()


def _publish_data_snapshot(body: bytes) -> None:
    """Atomically swap the ready /data bytes. Readers never take the builder lock."""
    global _data_snapshot, _data_snapshot_gzip
    _data_snapshot = body
    _data_snapshot_gzip = _gzip_bytes(body) if len(body) > 2000 else None
    with _data_lock:
        _data_cache.update(stamp=None, at=time.time(), payload=body)


_snapshot_worker = None
_snapshot_worker_lock = threading.Lock()


def _get_snapshot_worker():
    global _snapshot_worker
    from quant_lab.snapshot_worker import SnapshotWorkerClient, snapshot_proc_enabled
    if not snapshot_proc_enabled():
        return None
    with _snapshot_worker_lock:
        if _snapshot_worker is None:
            _snapshot_worker = SnapshotWorkerClient()
        return _snapshot_worker


def _close_snapshot_worker() -> None:
    global _snapshot_worker
    with _snapshot_worker_lock:
        worker = _snapshot_worker
        _snapshot_worker = None
    if worker is not None:
        try:
            worker.close()
        except Exception:  # noqa: BLE001
            pass


_history_view_cache: dict[int, tuple[dict, dict]] = {}
_history_view_lock = threading.Lock()


def _record_daily_history(tape, slim_cache: dict) -> list[dict]:
    """每日资金流、暗池记录和次日 OI 核验用的大单。画面改由子进程算以后，这一步仍要在主进程做。"""
    orders: list[dict] = []
    cache, seen = _history_view_cache, set()
    try:
        views = []
        with _history_view_lock:
            for o in tape.orders:
                packed = (slim_cache.get(id(o)) or (None, None))[1]
                if packed is None:
                    continue
                key = id(packed)
                seen.add(key)
                hit = cache.get(key)
                if hit is None or hit[0] is not packed:
                    view = packed | {"how": o.get("how", "")}
                    hit = cache[key] = (packed, view | {"flow": fv.flow_view(view)})
                views.append(hit[1])
            for stale in [k for k in list(cache) if k not in seen]:
                cache.pop(stale, None)
        orders = _filter_flow_orders(views)
        hist = _history()
        if _history_due(hist):
            hist.record(getattr(tape, "opt_day", None), orders)
            hist._sqrc_saved_at = time.time()
        dark_hist = _dark_history()
        if _history_due(dark_hist):
            dark_hist.record(getattr(tape, "day", None), all_dark_rows(tape))
            dark_hist._sqrc_saved_at = time.time()
    except Exception:  # noqa: BLE001
        pass
    return orders


def _history_due(hist) -> bool:
    return time.time() - float(getattr(hist, "_sqrc_saved_at", 0.0) or 0.0) >= 30.0


def _build_state_bytes_via_worker(source) -> bytes | None:
    """Send only delta options + metadata to persistent snapshot_worker subprocess."""
    if isinstance(source, Demo) or not isinstance(source, lt.Tape):
        return None
    worker = _get_snapshot_worker()
    if worker is None:
        return None
    tape = source
    tape.adopt_live_option_session()
    tape.combine()

    now = lt.pd.Timestamp.now(tz=lt.ad.NY)
    today = lt.date.fromisoformat(tape.opt_day) if tape.opt_day else lt.date.today()
    watchlist = current_watchlist()
    allow = set(watchlist) | {sym for sym, _ in MARKET_BAR}

    src_id = id(tape)
    # 子进程换过（卡死重开）也要整份重发，否则它只认得新单
    with worker._lock:
        try:
            worker._start_unlocked()
        except Exception:  # noqa: BLE001
            return None
    need_reset = worker.synced_source_id != src_id
    sweep_due = need_reset or time.monotonic() - float(getattr(worker, "synced_sweep_at", 0.0) or 0.0) >= 5.0
    synced_revs = {} if need_reset else worker.synced_revs

    # Pack ONLY orders whose revision changed since the worker last saw them!
    order_ids: list[int] = []
    delta_options: list[dict] = []
    slim_cache = tape._slim_option_cache
    vol_map = tape.volume
    oi_map = tape.oi
    paths = tape.paths
    ratio = tape.ratio
    rec_meta_len = len(tape.recorded_meta)
    opt_day = tape.opt_day
    order_revs = getattr(tape, "_order_rev", {})

    for o in tape.orders:
        oid = o["id"]
        order_ids.append(oid)
        rev = int(order_revs.get(oid, 0))
        unchanged = not need_reset and synced_revs.get(oid) == rev and rev > 0
        if unchanged and not sweep_due:
            continue
        obj_id = id(o)
        legs = o.get("legs") or ()
        vol_oi = tuple((vol_map.get(x["symbol"]), oi_map.get(x["symbol"])) for x in legs)
        tk = o["ticker"]
        proxy = lm.INDEX_PROXY.get(tk, (tk, 1.0))[0]
        path = paths.get(proxy)
        path_sig = (len(path), ratio.get(tk)) if path is not None else (0, None)
        sig = (
            oid, o.get("side"), o.get("money"),
            o.get("repeat"), o.get("repeat_count"), o.get("repeat_label"), o.get("repeat_trend"),
            o.get("how"), o.get("reason"), o.get("ocim_direction"), o.get("ocim_reason"),
            today, vol_oi, path_sig, rec_meta_len,
        )
        cached = slim_cache.get(obj_id)
        if cached is not None and cached[0] == sig:
            if unchanged:
                continue  # 每 5 秒扫一遍：未平仓、成交量、现价晚到时单子本身没变，也要更新画面
            packed = cached[1]
        else:
            try:
                spot = tape.context(o)[0] if opt_day else None
                packed = lt.slim_order(o, spot=spot, today=today, volume_map=vol_map, oi_map=oi_map, meta_map=tape.recorded_meta) | {"line": tape.line(o)}
            except Exception as exc:  # noqa: BLE001 - 坏一张只少一张，画面照常更新
                tape.note_bad_order(o, exc)
                continue
            slim_cache[obj_id] = (sig, packed)
        delta_options.append(packed)

    dark = tape.dark.all()
    dark_sig = (tape.dark.changed, len(dark), getattr(tape, "day", None))
    dark_changed = need_reset or worker.synced_dark_key != dark_sig
    dark_payload_rows = []
    dark_total_rows = []
    dark_summary = []
    dark_history_rows = []
    if dark_changed:
        dark_payload_rows = [lt.slim_dark(r) for r in dark]
        out_dt: dict[str, dict] = {}
        by_dark: dict[str, list[dict]] = lt.defaultdict(list)
        for r in dark:
            tk = r["ticker"]
            b = out_dt.setdefault(tk, {"ticker": tk, "n": 0, "money": 0.0, "bull": 0.0, "bear": 0.0, "pin": 0.0, "unk": 0.0, "mid": 0.0, "combo": 0.0, "ultra": 0})
            b["n"] += 1
            b["money"] += r["money"]
            side = r["side"]
            if side in ("bull", "bear", "pin", "mid", "unk", "combo"):
                b[side] += r["money"]
            else:
                b["unk"] += r["money"]
            b["ultra"] += r["ultra"]
            by_dark[tk].append(r)
        for b in out_dt.values():
            prints = by_dark[b["ticker"]]
            spot = tape.latest_spot(b["ticker"])
            if spot is None and prints:
                spot = float(max(prints, key=lambda r: r["ns"])["price"])
            b["top_levels"] = lt.dark_top_levels(prints, spot)
            b["spot"] = round(spot, 2) if spot else None
        dark_total_rows = sorted(out_dt.values(), key=lambda b: -b["money"])
        dark_summary = dark_summary_rows(tape)
        dark_history_rows = _dark_history_view(tape, _dark_history())

    now_mono = time.monotonic()
    last_static_at = float(getattr(worker, "synced_static_at", 0.0) or 0.0)
    last_static_wl = getattr(worker, "synced_static_wl", None)
    static_meta = None
    if need_reset or last_static_wl != tuple(watchlist) or (now_mono - last_static_at) >= 5.0:
        walls = fv.sanitize_walls(tape.gex_walls() or {})
        attach_smas({k: v for k, v in walls.items() if str(k).upper() in allow}, "ticker")
        base_stub = {"gex_walls": walls}
        static_meta = {
            "base_meta": {
                "top": lt.TOP,
                "gex_walls": walls,
                "version": page_version(),
                "market_bar": market_bar(tape, base_stub),
                "market_sentiment": market_sentiment(tape),
                "oi_walls": oi_walls_payload(),
            },
            "flow_history": _history_view(tape, _history()),
            "oi_change": oi_change_payload(tape, _record_daily_history(tape, slim_cache)),
        }
        worker.synced_static_at = now_mono
        worker.synced_static_wl = tuple(watchlist)

    lag = sorted(tape.lag)
    live_today = bool(tape.option_live() and tape.opt_day and tape.orders)
    option_fallback = None if live_today else tape.option_fallback_day
    dark_fallback = None if (tape.active() and dark and not tape.dark_fallback_day) else (
        None if (tape.active() and tape.dark_fallback_day and str(tape.dark_fallback_day)[:10] != str(tape.day or "")[:10] and dark) else tape.dark_fallback_day
    )
    if live_today and tape.option_fallback_day:
        option_fallback = None
    dark_ok = tape.ok.get("暗池", 0)
    stale = bool(tape.active() and tape.ok and time.time() - dark_ok > 30 and not dark)
    meta = {
        "day": tape.day,
        "option_day": tape.opt_day,
        "now": now.strftime("%H:%M:%S"),
        "live": tape.active(),
        "index": tape.index,
        "errors": sorted(tape.err),
        "lag": round(lag[len(lag) // 2], 1) if lag else None,
        "option_live": tape.option_live(),
        "option_sync": tape.option_sync,
        "dark_sync": tape.dark_sync,
        "option_ready": not bool(getattr(tape, "_opt_load_day", None)),
        "dark_ready": tape.dark_ready_text() if hasattr(tape, "dark_ready_text") else (f"{len(tape.dark_done)}/{len(tape.snapshot_names()[0])}" if len(tape.dark_done) < len(tape.snapshot_names()[0]) else ""),
        "stale": stale,
        "option_fallback_day": option_fallback,
        "dark_fallback_day": dark_fallback,
        "option_count": len(tape.orders),
        "dark_count": len(dark),
        "option_rows": len(getattr(getattr(tape, "options", None), "rows", {}) or {}),
        "option_index_ok": bool(getattr(tape, "_option_index_ok", True)),
        "feed_status": tape.feed_status_text() if hasattr(tape, "feed_status_text") else "",
        "crypto": crypto_payload(),
    }
    req = {
        "reset": need_reset,
        "delta_options": delta_options,
        "order_ids": order_ids,
        "options_sig": (tape.options.changed, tape.made, len(order_ids)),
        "day": tape.day,
        "option_day": tape.opt_day,
        "watchlist": watchlist,
        "dark_changed": dark_changed,
        "dark_sig": dark_sig,
        "dark": dark_payload_rows,
        "dark_total": dark_total_rows,
        "dark_summary": dark_summary,
        "dark_history": dark_history_rows,
        "static_meta": static_meta,
        "meta": meta,
    }
    body = worker.build_bytes(req)
    worker.synced_source_id = src_id
    if sweep_due:
        worker.synced_sweep_at = now_mono
    worker.synced_dark_key = dark_sig
    if need_reset:
        worker.synced_revs = {oid: int(order_revs.get(oid, 0)) for oid in order_ids}
    else:
        for r in delta_options:
            oid = r.get("id")
            if oid is not None:
                worker.synced_revs[oid] = int(order_revs.get(oid, 0))
    return body


_page_state: dict = {"built_at": 0.0, "error": "", "error_at": 0.0}


def _note_page_error(where: str, exc: Exception) -> None:
    """画面没做出来必须留下原因：写状态，并最多每分钟往日志写一次。"""
    import traceback

    now = time.time()
    loud = now - _page_state["error_at"] > 60
    _page_state.update(error=f"{where} {type(exc).__name__}: {str(exc)[:120]}", error_at=now)
    if loud:
        print(f"[看盘] 画面没更新：{_page_state['error']}", file=sys.stderr, flush=True)
        traceback.print_exception(exc, limit=-3, file=sys.stderr)


def page_health(source) -> dict:
    """画面自己的状态：多久没更新、最近的错误、处理不了的单子数。"""
    built, now = _page_state["built_at"], time.time()
    return {"page_age_s": round(now - built, 1) if built else None,
            "page_error": _page_state["error"] if _page_state["error_at"] > built else "",
            "bad_orders": len(getattr(source, "bad_orders", None) or {})}


def rebuild_live_state(source) -> bytes | None:
    """Build the next /data snapshot off the HTTP thread. Failures keep the last good bytes."""
    gen = _data_gen
    with _data_build_lock:
        if source is not _data_source and _data_source is not None:
            return None
        body = None
        try:
            body = _build_state_bytes_via_worker(source)
        except Exception as exc:  # noqa: BLE001
            _note_page_error("子进程", exc)
        if body is None:
            try:
                payload = live_state_payload(source)
                body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
            except Exception as exc:  # noqa: BLE001
                _note_page_error("主进程", exc)
                return None
        if gen != _data_gen:
            return None
        _publish_data_snapshot(body)
        _page_state["built_at"] = time.time()
        _data_ready.set()
        return body


def kick_data_snapshot() -> None:
    """Ask the publisher to rebuild soon (watchlist change, etc.). Never blocks the caller."""
    _data_wake.set()


def refresh_data_snapshot_now() -> None:
    """Rebuild after a watchlist change so the next /data read already has the new list."""
    src = _data_source
    if src is not None:
        rebuild_live_state(src)
    else:
        kick_data_snapshot()


def stop_data_publisher() -> None:
    global _data_stop, _data_thread, _data_source, _data_gen
    stop = _data_stop
    thread = _data_thread
    prev_source = _data_source
    _data_gen += 1
    _data_stop = None
    _data_thread = None
    _data_source = None
    if prev_source is not None:
        tape = prev_source.tape if isinstance(prev_source, Demo) else prev_source
        if getattr(tape, "_on_display_update", None) is kick_data_snapshot:
            tape._on_display_update = None
    if stop is not None:
        stop.set()
    _data_wake.set()
    if thread is not None and thread.is_alive() and thread is not threading.current_thread():
        thread.join(timeout=1.0)
    _close_snapshot_worker()
    _data_wake.clear()
    _data_ready.clear()


def start_data_publisher(source, wait: float = DATA_SNAPSHOT_WAIT) -> None:
    """Publish a warming snapshot immediately, then rebuild in the background."""
    global _data_stop, _data_thread, _data_source, _data_gen
    stop_data_publisher()
    _data_gen += 1
    gen = _data_gen
    _publish_data_snapshot(warming_state_bytes())
    stop = threading.Event()
    _data_stop = stop
    _data_source = source
    tape = source.tape if isinstance(source, Demo) else source
    if hasattr(tape, "_on_display_update"):
        tape._on_display_update = kick_data_snapshot

    def run():
        last_stamp = None
        last_built_at = 0.0
        while not stop.is_set() and gen == _data_gen:
            now = time.monotonic()
            stamp = None if isinstance(source, Demo) else _data_stamp(source)
            should_build = (
                last_built_at == 0.0
                or isinstance(source, Demo)
                or stamp != last_stamp
                or (now - last_built_at) >= 3.0
            )
            if should_build:
                if rebuild_live_state(source) is not None:
                    last_stamp = None if isinstance(source, Demo) else _data_stamp(source)
                    last_built_at = time.monotonic()
            _data_wake.wait(DATA_SNAPSHOT_INTERVAL)
            _data_wake.clear()

    thread = threading.Thread(target=run, name="sqrc-data-snapshot", daemon=True)
    _data_thread = thread
    thread.start()
    if wait and wait > 0:
        _data_ready.wait(wait)


def live_state_bytes(source) -> bytes:
    """Return the latest ready /data snapshot. Never rebuilds, polls, or waits on ingestion locks."""
    body = _data_snapshot
    if body:
        return body
    body = warming_state_bytes()
    _publish_data_snapshot(body)
    return body


BOT_ORIGIN = "http://127.0.0.1:8767"
BOT_TIMEOUT = 8.0
BOT_CHAT_TIMEOUT = 180.0
KANPAN_API_PATHS = (
    "/api/watchlist", "/api/oi", "/api/oi_calendar", "/api/state", "/api/crypto", "/api/history", "/api/history/days",
    "/api/oi_change", "/api/dark_flow_history", "/api/ticker_overview", "/api/flow_history",
    "/api/quote_coverage", "/api/stream_health", "/api/oi", "/api/bars", "/api/shutdown",
    "/api/dpim/prints", "/api/dpim/agg", "/api/dark/daily_net",
)


def bot_forward_path(path0: str) -> str | None:
    """看盘 /bot/* 转到 BOT。BOT 页面里的 /static 和它自己的 /api 也转过去，避免 iframe 打到 8765 根路径。"""
    if path0 == "/bot" or path0.startswith("/bot/"):
        return path0[4:] or "/"
    if path0 == "/desktop" or path0.startswith("/static/"):
        return path0
    if path0.startswith("/api/") and path0 not in KANPAN_API_PATHS and not path0.startswith("/api/watchlist"):
        return path0
    return None


def rewrite_bot_bytes(kind: str, raw: bytes) -> bytes:
    """BOT 页面用根路径 /api 和 /static。嵌在看盘里时改成 /bot/api 和 /bot/static。"""
    low = (kind or "").lower()
    if not raw or not any(tag in low for tag in ("html", "javascript", "css", "json", "text/plain")):
        return raw
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw
    text = text.replace("/bot/api/", "/api/").replace("/bot/static/", "/static/")
    text = text.replace('"/api/', '"/bot/api/').replace("'/api/", "'/bot/api/")
    text = text.replace("`/api/", "`/bot/api/")
    text = text.replace('"/static/', '"/bot/static/').replace("'/static/", "'/bot/static/")
    text = text.replace("`/static/", "`/bot/static/")
    text = text.replace('"/desktop', '"/bot/desktop').replace("'/desktop", "'/bot/desktop")
    return text.encode("utf-8")


def bot_proxy(method: str, path: str, body: bytes | None = None, content_type: str = "") -> tuple[int, str, bytes]:
    """把 /bot/* 转到本机 SQRC BOT。超时或连不上只返回未连接，绝不拖住 8765。"""
    import urllib.error
    import urllib.request

    dest = BOT_ORIGIN + path
    timeout = BOT_CHAT_TIMEOUT if path.startswith("/api/chat") else BOT_TIMEOUT
    req = urllib.request.Request(dest, data=body, method=method)
    if content_type:
        req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            kind = resp.headers.get("Content-Type") or "application/json"
            return resp.status, kind, rewrite_bot_bytes(kind, raw)
    except urllib.error.HTTPError as e:
        raw = e.read() or b""
        kind = (e.headers.get("Content-Type") if e.headers else None) or "application/json"
        return e.code, kind, rewrite_bot_bytes(kind, raw)
    except Exception:  # noqa: BLE001
        payload = json.dumps({"ok": False, "error": "SQRC BOT 未连接"}, ensure_ascii=False).encode()
        return 502, "application/json", payload


def hosts(port: int) -> set[str]:
    """允许的网址：本机，加上用户自己 Tailscale 网络里的这台电脑（手机用，WINDOW_HOST 由 window.ps1 给）。

    每个名字都接受不带端口、:443、:80 和 :端口 四种写法；其他域名一律不认。
    """
    mine = os.environ.get("WINDOW_HOST", "").strip(". ").lower()
    names = {"127.0.0.1", "localhost"} | ({mine, mine.split(".")[0]} if mine else set())
    # 本机直连带 :端口；经 Tailscale Serve 的 HTTPS 不带端口（或带 :443），HTTP 可能带 :80
    return {n if p is None else f"{n}:{p}" for n in names for p in (None, port, 443, 80)}


def server(source, port: int) -> ThreadingHTTPServer:
    try:
        if sys.getswitchinterval() > 0.001:
            sys.setswitchinterval(0.001)
    except Exception:  # noqa: BLE001
        pass
    page = ROOT / "scripts" / "live_window.html"  # 每次重读：更新页面不用重启程序
    bind_watchlist_source(source)
    start_data_publisher(source)

    class Handler(BaseHTTPRequestHandler):
        def _host_ok(self) -> bool:
            return (self.headers.get("Host") or "").strip().lower() in hosts(self.server.server_port)

        def _read_json(self) -> dict:
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = 0
            if n <= 0 or n > 4096:
                return {}
            try:
                doc = json.loads(self.rfile.read(n).decode("utf-8"))
            except Exception:  # noqa: BLE001
                return {}
            return doc if isinstance(doc, dict) else {}

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            self.server.last = time.time()
            if not self._host_ok():
                return self.reply(403, "text/plain", b"")  # 防止别的网页借域名读到
            path0 = self.path.split("?", 1)[0]
            if path0 in ("/", "/new"):  # 用户 2026-12-29 定：首页用新画面；旧画面留在 /old
                return self.reply(200, "text/html; charset=utf-8", (ROOT / "scripts" / "live_window_new.html").read_bytes())
            if path0 == "/old":
                return self.reply(200, "text/html; charset=utf-8", page.read_bytes())
            bot_dest = bot_forward_path(path0)
            if bot_dest is not None:
                if self.path.find("?") >= 0:
                    bot_dest += self.path[self.path.find("?"):]
                if bot_dest.startswith("/api/chat/stream"):
                    return self.proxy_bot_stream("GET", bot_dest)
                code, kind, body = bot_proxy("GET", bot_dest)
                return self.reply(code, kind, body, frame=True)
            asset = perspective_asset(self.path)
            if asset:
                kind, body = asset
                cache = "public, max-age=86400"
                return self.reply(200, kind, body, cache=cache, gzip_ok=kind != "application/wasm")
            chart_asset = lchart.asset_bytes(ROOT, path0)
            if chart_asset:
                return self.reply(200, chart_asset[0], chart_asset[1])
            if self.path.split("?", 1)[0] == "/api/watchlist":
                return self.reply(200, "application/json", json.dumps(watchlist_payload(), ensure_ascii=False).encode())
            if path0 in ("/data", "/api/state"):
                body = closed_day_data_bytes(source)
                packed = None
                if body is not None and body is _data_fallback_bytes:
                    packed = _data_fallback_gzip
                if body is None:
                    body = live_state_bytes(source)
                    if body is _data_snapshot:
                        packed = _data_snapshot_gzip
                return self.reply(200, "application/json", body, packed=packed)  # 只读已缓存快照，不在请求里解析或重算
            if self.path.split("?", 1)[0] == "/api/crypto":
                return self.reply(200, "application/json", json.dumps(crypto_payload(), ensure_ascii=False, separators=(",", ":")).encode())
            if self.path.split("?", 1)[0] in ("/api/dpim/prints", "/api/dpim/agg"):
                from urllib.parse import parse_qs, urlsplit
                from quant_lab import dpim_store
                try:
                    q = parse_qs(urlsplit(self.path).query)
                    day = (q.get("day") or [""])[0]
                    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day or ""):
                        body = {"error": "day must be YYYY-MM-DD", "day": day}
                        return self.reply(400, "application/json", json.dumps(body, ensure_ascii=False).encode())
                    folder = Path(os.environ.get("SQRC_DPIM_STORE", "data/live_window/dpim_store"))
                    if self.path.split("?", 1)[0] == "/api/dpim/agg":
                        body = {"day": day, "rows": dpim_store.aggregates(folder, day), "weight": 0.0}
                    else:
                        body = dpim_store.page_prints(
                            folder, day, (q.get("symbol") or [""])[0],
                            offset=int((q.get("offset") or ["0"])[0] or 0),
                            limit=int((q.get("limit") or ["100"])[0] or 100),
                        )
                    return self.reply(200, "application/json", json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode())
                except (ValueError, TypeError) as exc:
                    body = {"error": str(exc) or "bad request"}
                    return self.reply(400, "application/json", json.dumps(body, ensure_ascii=False).encode())
                except Exception as exc:  # noqa: BLE001 - 坏库不能把看盘进程打崩
                    body = {"error": type(exc).__name__}
                    return self.reply(500, "application/json", json.dumps(body, ensure_ascii=False).encode())
            if self.path.split("?", 1)[0] == "/api/dark/daily_net":
                from urllib.parse import parse_qs, urlsplit
                from quant_lab.kanpan_ui import dark_daily_net_payload
                raw = (parse_qs(urlsplit(self.path).query).get("days") or ["5"])[0]
                try:
                    n = int(raw)
                except (TypeError, ValueError):
                    return self.reply(400, "application/json", json.dumps({"error": "days must be 1-10"}, ensure_ascii=False).encode())
                if n < 1 or n > 10:
                    return self.reply(400, "application/json", json.dumps({"error": "days must be 1-10"}, ensure_ascii=False).encode())
                got = dark_daily_net_payload(source, n)
                return self.reply(200, "application/json", json.dumps(got, ensure_ascii=False, separators=(",", ":")).encode())
            if self.path.split("?", 1)[0] == "/api/history/days":
                return self.reply(200, "application/json", json.dumps({"days": list_history_days(source)}, ensure_ascii=False).encode())
            if self.path.split("?", 1)[0] == "/api/history":
                from urllib.parse import parse_qs, urlsplit
                day = (parse_qs(urlsplit(self.path).query).get("day") or [""])[0]
                code, body = history_response_bytes(source, day)
                return self.reply(code, "application/json", body)
            if path0 == "/api/oi_calendar":
                return self.reply(200, "application/json", json.dumps(oi_calendar_payload(), ensure_ascii=False, separators=(",", ":")).encode())
            if path0 == "/api/oi":
                from urllib.parse import parse_qs, urlsplit
                got = oi_detail_payload((parse_qs(urlsplit(self.path).query).get("ticker") or [""])[0])
                return self.reply(400 if got.get("error") else 200, "application/json", json.dumps(got, ensure_ascii=False, separators=(",", ":")).encode())
            if self.path == "/api/oi_change":
                return self.reply(200, "application/json", json.dumps(oi_change_payload(source), ensure_ascii=False).encode())
            if self.path == "/api/dark_flow_history":
                return self.reply(200, "application/json", json.dumps({"history": _dark_history_view(source, _dark_history())}, ensure_ascii=False).encode())
            if self.path.split("?", 1)[0] == "/api/ticker_overview":
                from urllib.parse import parse_qs, urlsplit
                sym = (parse_qs(urlsplit(self.path).query).get("symbol") or [""])[0]
                got = ticker_overview_payload(source, sym)
                return self.reply(400 if got.get("error") == "bad symbol" else 200, "application/json", json.dumps(got, ensure_ascii=False).encode())
            if self.path == "/api/flow_history":
                return self.reply(200, "application/json", json.dumps({"history": _history_view(source, _history())}, ensure_ascii=False).encode())
            if path0 == "/api/quote_coverage":
                got = source.quote_coverage() if hasattr(source, "quote_coverage") else {"n": 0, "covered": 0, "pct": None, "alert": False}
                return self.reply(200, "application/json", json.dumps(got, ensure_ascii=False, separators=(",", ":")).encode())
            if path0 == "/api/stream_health":
                got = stream_health_payload(source) | page_health(source)
                return self.reply(200, "application/json", json.dumps(got, ensure_ascii=False, separators=(",", ":")).encode())
            if path0 == "/api/bars":
                from urllib.parse import parse_qs, urlsplit
                q = parse_qs(urlsplit(self.path).query)
                got = chart_bars_payload(source, (q.get("symbol") or [""])[0], (q.get("interval") or ["5m"])[0],
                                         (q.get("day") or [""])[0], (q.get("last") or [""])[0] in ("1", "true", "yes"))
                code = 400 if got.get("error") in ("bad symbol", "bad interval") else 200
                return self.reply(code, "application/json", json.dumps(got, ensure_ascii=False, separators=(",", ":")).encode())
            if got := re.fullmatch(r"/card/(\d{1,9})", self.path):
                card = source.card(int(got[1]))
                if isinstance(card, dict) and "error" not in card and "legs" in card:
                    try:  # 明细卡片的方向徽章与列表同一套四档规则（单腿 Lee-Ready）
                        card = card | {"flow": fv.flow_view(card)}
                    except Exception:  # noqa: BLE001
                        pass
                return self.reply(200, "application/json", json.dumps(card, ensure_ascii=False).encode())
            if got := re.fullmatch(r"/dark/(\d{1,9})", self.path):
                return self.reply(200, "text/plain; charset=utf-8", source.dark_ticket(int(got[1])).encode())
            return self.reply(404, "text/plain", b"")

        def do_POST(self):
            self.server.last = time.time()
            if not self._host_ok():
                return self.reply(403, "text/plain", b"")
            path = self.path.split("?", 1)[0]
            bot_dest = bot_forward_path(path)
            if bot_dest is not None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b""
                if bot_dest.startswith("/api/chat/stream"):
                    return self.proxy_bot_stream("POST", bot_dest, raw, self.headers.get("Content-Type") or "application/json")
                code, kind, body = bot_proxy("POST", bot_dest, raw, self.headers.get("Content-Type") or "application/json")
                return self.reply(code, kind, body, frame=True)
            body = self._read_json()
            if path == "/api/watchlist/add":
                code, got = add_watch_symbol(body.get("symbol") or body.get("ticker"))
                return self.reply(code, "application/json", json.dumps(got, ensure_ascii=False).encode())
            if path == "/api/watchlist/remove":
                code, got = remove_watch_symbol(body.get("symbol") or body.get("ticker"))
                return self.reply(code, "application/json", json.dumps(got, ensure_ascii=False).encode())
            if path == "/api/watchlist/reset":
                return self.reply(200, "application/json", json.dumps(reset_watchlist(), ensure_ascii=False).encode())
            if path == "/api/shutdown":
                peer = (self.client_address or ("", 0))[0]
                if peer not in {"127.0.0.1", "::1", "localhost"}:
                    return self.reply(403, "text/plain", b"")
                _HALT.set()
                httpd = _HTTPD
                if httpd is not None:
                    threading.Thread(target=httpd.shutdown, daemon=True).start()
                return self.reply(200, "application/json", b'{"ok":true,"stopping":true}')
            return self.reply(404, "text/plain", b"")

        def do_DELETE(self):
            self.server.last = time.time()
            if not self._host_ok():
                return self.reply(403, "text/plain", b"")
            path = self.path.split("?", 1)[0]
            bot_dest = bot_forward_path(path)
            if bot_dest is not None:
                code, kind, body = bot_proxy("DELETE", bot_dest)
                return self.reply(code, kind, body, frame=True)
            return self.reply(404, "text/plain", b"")

        def proxy_bot_stream(self, method, dest, body=None, content_type=""):
            import urllib.error
            import urllib.request

            req = urllib.request.Request(BOT_ORIGIN + dest, data=body, method=method)
            if content_type:
                req.add_header("Content-Type", content_type)
            try:
                resp = urllib.request.urlopen(req, timeout=BOT_CHAT_TIMEOUT)
            except urllib.error.HTTPError as e:
                raw = rewrite_bot_bytes(e.headers.get("Content-Type") if e.headers else "application/json", e.read() or b"")
                return self.reply(e.code, "application/json", raw, frame=True)
            except Exception:  # noqa: BLE001
                payload = json.dumps({"ok": False, "error": "SQRC BOT 未连接"}, ensure_ascii=False).encode()
                return self.reply(502, "application/json", payload, frame=True)
            kind = resp.headers.get("Content-Type") or "text/event-stream"
            self.send_response(resp.status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.end_headers()
            try:
                while True:
                    chunk = resp.read(4096)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                return
            finally:
                resp.close()

        def reply(self, code, kind, body, cache="no-store", gzip_ok=True, frame=False, packed=None):
            self.send_response(code)
            if gzip_ok and len(body) > 2000 and "gzip" in (self.headers.get("Accept-Encoding") or ""):  # 手机用流量看时省一大半
                body = packed if packed is not None else _gzip_bytes(body)
                self.send_header("Content-Encoding", "gzip")
            for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": cache, "X-Frame-Options": "SAMEORIGIN" if frame else "DENY",
                         "X-Content-Type-Options": "nosniff", "Cross-Origin-Resource-Policy": "same-origin"}.items():
                self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                return

        def log_message(self, *a):
            pass
    class KanpanServer(ThreadingHTTPServer):
        # Set before bind. The default listen backlog of 5 makes 30 clients wait past 2 s.
        request_queue_size = 128
        daemon_threads = True

    s = KanpanServer(("127.0.0.1", port), Handler)
    s.last = time.time()
    orig_shutdown, orig_close = s.shutdown, s.server_close

    def shutdown():
        stop_data_publisher()
        orig_shutdown()

    def server_close():
        stop_data_publisher()
        orig_close()

    s.shutdown, s.server_close = shutdown, server_close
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
        unpacked = u.update(plain) + u.finalize()
    except ValueError:
        raise ValueError("这台电脑的 Alpaca 钥匙和 GitHub 上的不同，盘中方向用窗口自己记的") from None
    return sides.decode_plain(unpacked)


def connect_github(tape) -> None:
    """用电脑上已登录的 GitHub 工具读私库存档和盘中录制；没有登录也能用，只是不对账。"""
    exe = next((p for p in (r"C:\Program Files\GitHub CLI\gh.exe",) if Path(p).is_file()), shutil.which("gh"))
    if not exe:
        return
    flag = {"creationflags": 0x08000000} if os.name == "nt" else {}

    def call(*args) -> bytes | None:
        try:
            r = subprocess.run([exe, "api", *args], capture_output=True, timeout=45, **flag)
        except subprocess.TimeoutExpired:
            return None
        if r.returncode == 0:
            return r.stdout
        # A failed private-archive read must not abort the local history build.
        return None

    opened: dict[int, dict] = {}  # 下载过的不再下载

    def snapshots(day: str) -> dict:
        out, done = {"quotes": {}, "meta": {}}, set()  # 同一次录制的同一班，最新一份已包含前面的，只下载最新的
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
                        opened[a["id"]] = open_sealed(f.read("sides.enc"))
                done.add(shift)
                out["quotes"] = (opened[a["id"]].get("quotes") or {}) | out["quotes"]
                out["meta"] = dict(opened[a["id"]].get("meta") or {}) | out["meta"]  # 旧的 sides.enc 没有 meta
        return out
    tape.archive = lambda box, day: call(f"{DATA}/contents/{box}/{day}.csv", "-H", "Accept: application/vnd.github.raw")
    tape.snapshots = snapshots

    def archive_list(box: str) -> list[str]:
        days, page_no = [], 1
        while page_no <= 20:
            raw = call(f"{DATA}/contents/{box}?per_page=100&page={page_no}")
            if not raw:
                break
            try:
                items = json.loads(raw)
            except Exception:  # noqa: BLE001
                break
            if not isinstance(items, list) or not items:
                break
            for item in items:
                name = str((item or {}).get("name") or "")
                if name.endswith(".csv") and DAY_RE.fullmatch(name[:10]):
                    days.append(name[:10])
            if len(items) < 100:
                break
            page_no += 1
        return days

    tape.archive_list = archive_list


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


def _share_rate_budget() -> None:
    home = os.environ.get("SQRC_HOME") or str(Path.home() / "sqrc")
    os.environ.setdefault("SQRC_RATE_BUDGET_PATH", str(Path(home) / "logs" / "alpaca-rate-budget.json"))
    os.environ.setdefault("APCA_REST_PER_MIN", "180")


def main() -> int:
    _share_rate_budget()
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--check", type=float, default=0, metavar="分钟")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--monolith", action="store_true", help="旧的单进程路径，只作退回")
    ap.add_argument("--role", default="", choices=["", "collector", "compute", "ui"])
    ap.add_argument("--day", default="")
    ap.add_argument("--feed", default="")
    ap.add_argument("--root", default="")
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--history-fill", default="")
    a = ap.parse_args()
    if a.history_fill:
        if a.root:
            os.environ["SQRC_KANPAN_DATA"] = a.root
        from quant_lab.kanpan_ui import SnapshotSource
        day = str(a.history_fill)[:10]
        source = SnapshotSource(Path(a.root) if a.root else None, day)
        payload = history_payload(source, day)
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        _write_history_files(day, body, payload)
        print(f"history-fill {day} options={len(payload.get('options') or [])}", flush=True)
        return 0
    split = os.environ.get("SQRC_KANPAN_SPLIT", "1").strip().lower() not in {"0", "false", "no", "off"}
    if a.role or (split and not a.check and not a.monolith):
        from kanpan_launcher import main as launch_main
        argv = ["--port", str(a.port)]
        if a.role:
            argv += ["--role", a.role]
        if a.day:
            argv += ["--day", a.day]
        if a.feed:
            argv += ["--feed", a.feed]
        elif a.demo:
            argv += ["--demo"]
        if a.root:
            argv += ["--root", a.root]
        if a.stop_file:
            argv += ["--stop-file", a.stop_file]
        return launch_main(argv)
    if a.demo:
        source = Demo()
        seed_demo_crypto_day()
    else:
        source = lt.Tape(dark_names())
        source.set_watchlist(current_watchlist())
        source.nbbo_dir = lt.nbbo.default_nbbo_dir(ROOT)
        source.nbbo_tape_dir = lt.nbbo.default_quote_tape_dir(ROOT)
        source.dark_dir = ROOT / "data" / "live_window" / "dark"
        source.dark_dir_cache = lt.dsr.DirCache(ROOT / "data" / "live_window" / "dark_dir")
        source.enable_rest_snapshot_fallback()  # 远月 / 未订阅合约缺盘口时，盘中用 OPRA REST snapshot 补报价和 Greeks
        try:
            from quant_lab.ocim_v3.recording import default_ocim01_dir
            source.ocim01_dir = default_ocim01_dir(ROOT)
        except Exception:
            source.ocim01_dir = None
        # Load locally recorded OCIM-01 bid/ask before REST backfill so a restart
        # after the close does not drop causal quotes or direction labels.
        try:
            from quant_lab.live_record_io import sweep_recording_dirs, wait_compress
            sweep_recording_dirs(ROOT / "data" / "live_window")
            wait_compress(timeout=2.0)
        except Exception:
            pass
        if source.opt_day:
            source.load_ocim01_sidecar(source.opt_day)
            source.hydrate_ocim01_quotes()
        source.load_nbbo_sidecar(source.opt_day)
        connect_github(source)
        attach_local_archive(source)
        if a.check:
            source.start(threading.Event())
            return check(source, a.check)
    global _HTTPD
    s = server(source, a.port)  # 先占端口：已经开着一个就直接退出，不重复取数
    _HTTPD = s
    stop = threading.Event()
    if not a.demo:
        source.start(stop)
        start_wall_refresher(stop)
        ensure_crypto_recorder()  # separate process; a crypto crash must not stop 8765
    threading.Thread(target=s.serve_forever, daemon=True).start()
    print(f"窗口地址 http://127.0.0.1:{s.server_port}", flush=True)
    phone = bool(os.environ.get("WINDOW_HOST")) and not a.demo  # 手机也要看：盘中一直开着
    keep = os.environ.get("LIVE_WINDOW_KEEP", "").strip().lower() in {"1", "true", "yes"}
    while not _HALT.is_set() and (keep or time.time() - s.last < IDLE or (phone and source.active())):
        time.sleep(0.5 if _HALT.is_set() else 5)
    stop.set()
    try:
        if hasattr(source, "persist_ocim01_sidecar"):
            source.persist_ocim01_sidecar(force=True)
        if hasattr(source, "persist_nbbo_sidecar"):
            source.persist_nbbo_sidecar(force=True)
        if hasattr(source, "persist_dark_sidecar"):
            source.persist_dark_sidecar(force=True)
    except Exception:
        pass
    try:
        s.shutdown()
        s.server_close()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
