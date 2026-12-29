"""盘中录期权大单成交时的买卖价（option-sides.yml 里跑）。

python scripts/option_side_recorder.py --until 12:50 --out sides.enc   录制
python scripts/option_side_recorder.py --wait 10:12                    等到这个时刻（美东）
python scripts/option_side_recorder.py --gate                          今天是否开市
python scripts/option_side_recorder.py --check                         只测连接：登录并订阅，收到确认就退出
python scripts/option_side_recorder.py --handoff 12:35                 等上午班结束（或到这个时刻）再放行下午班

订阅全市场期权成交；名单内单笔 ≥20 万美元、名单以外个股 ≥25 万、指数 / ETF ≥100 万的一出现，马上记下该合约的买卖价。只读行情，不碰账户。
更准：活跃合约每秒记一次报价；如果成交后取到的报价已经变了，就改用成交之前的那个。
盘口缓存：每秒报价和按需快照都进每个合约的缓存，并维护 EWMA 平滑盘口；实时和快照都没有时，用 60 秒内的 EWMA 兜底，
并记下 quote_source（live / snapshot / ewma_fallback / missing）和 quote_lag_ms。没有盘口就记 missing，不编造（SPX 等指数期权免费源没有盘口）。
prev_oi：启动时在后台读前一日未平仓量；每笔记下 prev_oi 和当日累计成交张数 cum_vol。明细另写一份 JSONL（--jsonl，默认与 --out 同名 .jsonl）。
开始、断线超过 1 分钟、恢复、结束会发一句到用户自己的 Discord（只有状态和笔数，没有行情）。
断线也不漏：报价走另一条线路，断线时照记；每分钟回头查一遍最近的成交，漏掉的用成交前的报价补上。
日志公开：只写状态和条数，不写代码、价格。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import live_monitor as lm  # noqa: E402
from quant_lab import live_nbbo as live_nbbo  # noqa: E402
from quant_lab import option_flow as of  # noqa: E402
from quant_lab import option_sides as sides  # noqa: E402
from quant_lab import recorder_nbbo as nbbo  # noqa: E402
from quant_lab import sip_sessions as ss  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.ocim_v3.recording import OccurrenceIndex, RecordBook, build_record, parse_condition_flags, write_jsonl  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0

URL = "wss://stream.data.alpaca.markets/v1beta1/opra"
_FOCUS = [x.strip() for x in (ROOT / "focus.txt").read_text(encoding="utf-8").splitlines()] if (ROOT / "focus.txt").is_file() else []
ROOTS = {r for t in dict.fromkeys(lm.OPTIONS + [x for x in _FOCUS if x and not x.startswith("#")]) for r in lm.ROOTS.get(t, (t,))}


POLL_TOP = 2000  # 每秒记报价的合约数：20 次请求，远低于每分钟 1 万次的上限
QUOTE_WS_BUDGET = live_nbbo.QUOTE_WS_BUDGET  # 同一条 OPRA 流上的报价订阅上限（Algo Trader Plus = 1000）
WATCH = 200_000  # 名单内：单笔这么大就录方向（组合小腿也要），合约也加进每秒名单
MARKET = 1_000_000  # 名单以外指数 / ETF：全市场单笔这么大就录；个股改走 option_large_order_threshold（$250k）


def capture_floor(root: str, *, watched: bool) -> float:
    """录制门槛：名单内仍 ≥20 万以便组合小腿；名单外按分层大单门槛。"""
    if watched:
        return float(WATCH)
    return float(lm.option_large_order_threshold(root))
CURB = pd.Timedelta(hours=1)  # SPX 收盘后还能交易到 17:00；这之前机器坏了都要重启
KEEP = 150  # 每个合约留最近多少次报价（约 150 秒），给补漏用
SWEEP, REACH = 60, 130  # 每 60 秒补漏一次，往回查 130 秒
PRIOR_NS = 2_000_000_000  # 成交前的报价最多用 2 秒内记下的
RECONNECT_MIN_BACKOFF = 1.0
RECONNECT_MAX_BACKOFF = 30.0


def reconnect_delay(
    retries: int,
    min_backoff: float = RECONNECT_MIN_BACKOFF,
    max_backoff: float = RECONNECT_MAX_BACKOFF,
) -> float:
    """Exponential backoff with equal jitter, matching alpaca-py DataStream.

    retries is the number of consecutive failed attempts (>= 1). The wait is in
    [capped/2, capped] so a single-connection slot is not hammered into HTTP 429.
    """
    capped = float(min_backoff)
    for _ in range(max(0, int(retries) - 1)):
        if capped >= max_backoff / 2:
            capped = float(max_backoff)
            break
        capped *= 2
    capped = min(float(max_backoff), capped)
    return capped / 2 + random.uniform(0, capped / 2)


def notify(text: str) -> None:
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        return
    try:
        import requests

        requests.post(url, json={"content": text, "username": "SQRC 录制", "allowed_mentions": {"parse": []}}, timeout=15)
    except Exception as exc:
        print(f"通知失败 {type(exc).__name__}", flush=True)


def at(hhmm: str) -> pd.Timestamp:
    return pd.Timestamp.now(tz=ad.NY).normalize() + pd.Timedelta(f"{hhmm}:00")


def wanted(msg: dict) -> bool:
    if msg.get("T") != "t":
        return False
    m = of.OCC.match(msg["S"])
    if not m:
        return False
    watched = m[1] in ROOTS
    return bool(msg["p"] * msg["s"] * 100 >= capture_floor(m[1], watched=watched))


def codes_text(codes) -> str:
    """OPRA 条件码 → 逗号分隔字符串，保留大小写。"""
    if codes is None:
        return ""
    if isinstance(codes, str):
        return codes.strip()
    try:
        return ",".join(str(c).strip() for c in codes if str(c).strip())
    except TypeError:
        return str(codes)


def algo_fields(symbol: str, price: float, bid, ask, codes: str) -> dict:
    """与实时窗口同一套：NBBO 位置连续打分 + 带股票（Stock-Tied）标记。"""
    sc = nbbo.nbbo_score(price, bid, ask)
    right = ""
    m = of.OCC.match(symbol or "")
    if m:
        right = m[3]
    lab = sc["side_label"]
    stock = nbbo.is_stock_contingent(codes)
    lean = ""
    if not stock and right in ("C", "P"):
        if lab in ("Ask", "Near Ask"):
            lean = "bull" if right == "C" else "bear"
        elif lab in ("Bid", "Near Bid"):
            lean = "bear" if right == "C" else "bull"
        elif lab == "Mid":
            lean = "mid"
    if stock:
        lean = "neut"
    return {"nbbo_pos": sc["nbbo_pos"], "near_side": lab, "side_label": lab, "spread_pct": sc["spread_pct"],
            "wide_spread": sc["wide_spread"], "codes": codes, "stock_contingent": stock, "nbbo_lean": lean}


class Recorder:
    def __init__(self, out: Path):
        self.out, self.quotes, self.spans, self.lock = out, {}, [], threading.Lock()
        self.pool = ThreadPoolExecutor(16)
        self.missed = 0
        self.how, self.drops = Counter(), 0  # 报价来源；断线次数
        self.seen: dict[str, deque] = defaultdict(lambda: deque(maxlen=KEEP))
        self.top: list[str] = []
        self.extra: set[str] = set()
        self.market: set[str] = set()  # 名单以外、出现过 ≥100 万单子的合约
        self.down, self.warned, self.started = None, False, False
        self.gaps: list[dict] = []
        self._open_gap: dict | None = None
        self._reconnect_retries = 0
        self.last_trade_execution_ts: int | None = None
        self.last_trade_received_at: int | None = None
        self.trade_recv: dict[str, int] = {}
        self.cache = nbbo.QuoteCache()  # 实时盘口缓存 + EWMA
        self.oi = nbbo.PrevOI()  # 前一日未平仓量
        self.meta: dict[str, dict] = {}  # 每笔的 quote_source / quote_lag_ms / prev_oi / cum_vol（GB42 起另存 nbbo_pos / near_side / codes / stock_contingent）
        self.codes: dict[str, str] = {}  # 成交 key → OPRA 条件码（原样字母，区分大小写：s = TFSL 带股票，S = ISO 扫单）
        self.cum_vol: dict[str, int] = defaultdict(int)  # 当日累计成交张数（按实时成交流水累加）
        self.jsonl: Path | None = out.with_suffix(".jsonl")
        self.ocim01_path: Path | None = out.with_name(out.stem + ".ocim01.jsonl")
        self.ocim01 = RecordBook()
        self.quote_events: list[dict] = []
        self._last_quote_event: dict[str, dict] = {}
        self.leg_buffer: dict[str, list] = {}
        self.occurrences = OccurrenceIndex()
        self.coverage = {"seen": 0, "ocim_recorded": 0, "dropped_single_below": 0, "small_multileg_kept": 0,
                         "collisions": 0, "missing_companion": 0, "snapshot_fail": 0, "http_429": 0}
        self._prewarm_i = 0
        self._quote_lru = live_nbbo.QuoteLru()
        self._prewarmed_leaps: set[str] = set()
        self._quote_subs: set[str] = set()
        self._ws = None
        self._ws_lock = threading.Lock()
        self.spots: dict[str, float] = {}
        if out.exists():  # 程序中途退出后重启：接着已录的往下录
            old = sides.unseal(out.read_bytes())
            self.quotes, self.spans = old["quotes"], old["spans"]
            self.market = set(old.get("market", []))
            self.meta = dict(old.get("meta", {}))
            self.codes = {k: str(v) for k, v in dict(old.get("codes", {})).items()}
            for k, v in self.meta.items():  # 旧文件没有 codes 表：从 meta 里补
                if isinstance(v, dict) and v.get("codes") and k not in self.codes:
                    self.codes[k] = str(v["codes"])
            self.cum_vol.update({k: int(v) for k, v in old.get("cum_vol", {}).items()})
            self.gaps = [dict(g) for g in (old.get("gaps") or []) if isinstance(g, dict)]

    def before(self, symbol: str, ns: int) -> list | None:
        """成交前最后一个报价：报价时间不晚于成交，并且是成交前 2 秒以内（或之后）记下的。没有有效盘口（如 0 / 0）的跳过。"""
        for row, got in reversed(list(self.seen.get(symbol, ()))):
            if row[2] <= ns:
                if not nbbo.valid_quote(row[0], row[1]):
                    continue
                return row if got >= ns - PRIOR_NS else None
        return None

    def quote_recv_before(self, symbol: str, trade_ns: int, quote_ns: int | None = None) -> int | None:
        """Local receive timestamp of the causal quote in ``seen``. Never invents a time."""
        for row, got in reversed(list(self.seen.get(symbol, ()))):
            if row[2] is None or int(row[2]) > int(trade_ns):
                continue
            if not nbbo.valid_quote(row[0], row[1]):
                continue
            if quote_ns is not None and int(row[2]) != int(quote_ns):
                continue
            try:
                return int(got)
            except (TypeError, ValueError):
                return None
        return None

    def _store(self, symbol: str, ns: int, price: float, size: float, row: list, how: str, source: str,
               sizes: tuple = (None, None)) -> None:
        k = sides.key(symbol, ns, price, size)
        q_ns = int(row[2]) if len(row) > 2 and row[2] is not None else None
        prev_oi = self.oi.get(symbol)
        with self.lock:
            cum = int(self.cum_vol.get(symbol, 0))
            if k in self.quotes:
                self.coverage["collisions"] = int(self.coverage.get("collisions", 0)) + 1
            else:
                self.quotes[k] = [row[0], row[1], row[2]]
            self.how[how] += 1
            self.meta[k] = {"symbol": symbol, "trade_ns": int(ns), "price": float(price), "size": int(size),
                            "bid": row[0], "ask": row[1], "bid_size": sizes[0], "ask_size": sizes[1], "quote_ns": q_ns,
                            "quote_source": source, "quote_lag_ms": nbbo.lag_ms(ns, q_ns), "how": how,
                            "prev_oi": prev_oi, "cum_vol": cum,
                            "vol_oi": round(cum / prev_oi, 4) if prev_oi else None,
                            "size_gt_oi": bool(prev_oi is not None and size > prev_oi),
                            "quote_quality": nbbo.quote_quality(ns, row[0], row[1], q_ns),
                            "quote_received_at": self.quote_recv_before(symbol, ns, q_ns)}
            self.meta[k].update(algo_fields(symbol, price, self.meta[k]["bid"], self.meta[k]["ask"], self.codes.get(k, "")))
        self._ocim01_refresh_quote(symbol, ns, price, size)

    def _store_missing(self, symbol: str, ns: int, price: float, size: float) -> None:
        k = sides.key(symbol, ns, price, size)
        prev_oi = self.oi.get(symbol)
        with self.lock:
            if k in self.quotes:
                return
            cum = int(self.cum_vol.get(symbol, 0))
            self.missed += 1
            self.meta[k] = {"symbol": symbol, "trade_ns": int(ns), "price": float(price), "size": int(size),
                            "bid": None, "ask": None, "bid_size": None, "ask_size": None, "quote_ns": None,
                            "quote_source": "missing", "quote_lag_ms": None, "how": "",
                            "prev_oi": prev_oi, "cum_vol": cum,
                            "vol_oi": round(cum / prev_oi, 4) if prev_oi else None,
                            "size_gt_oi": bool(prev_oi is not None and size > prev_oi),
                            "quote_quality": "MISSING"}
            self.meta[k].update(algo_fields(symbol, price, self.meta[k]["bid"], self.meta[k]["ask"], self.codes.get(k, "")))
        self._ocim01_refresh_quote(symbol, ns, price, size)

    def _fallback(self, symbol: str, ns: int, price: float, size: float) -> bool:
        """EWMA stays diagnostic only; never written into raw causal bid/ask/quote_ts."""
        ew = self.cache.ewma_before(symbol, ns)
        if not ew:
            return False
        k = sides.key(symbol, ns, price, size)
        prev_oi = self.oi.get(symbol)
        with self.lock:
            if k in self.quotes:
                return True
            cum = int(self.cum_vol.get(symbol, 0))
            self.missed += 1
            self.meta[k] = {"symbol": symbol, "trade_ns": int(ns), "price": float(price), "size": int(size),
                            "bid": None, "ask": None, "bid_size": None, "ask_size": None, "quote_ns": None,
                            "quote_source": "ewma_fallback", "quote_lag_ms": None, "how": "平滑",
                            "ewma_bid": ew["bid"], "ewma_ask": ew["ask"], "ewma_quote_ns": ew["quote_ns"],
                            "prev_oi": prev_oi, "cum_vol": cum,
                            "vol_oi": round(cum / prev_oi, 4) if prev_oi else None,
                            "size_gt_oi": bool(prev_oi is not None and size > prev_oi),
                            "quote_quality": "MISSING"}
            self.meta[k].update(algo_fields(symbol, price, None, None, self.codes.get(k, "")))
        self._ocim01_refresh_quote(symbol, ns, price, size)
        return True

    def quote(self, symbol: str, ns: int, price: float, size: float) -> None:
        row, how, source, sizes = None, "", "", (None, None)
        floor = lm.option_large_order_threshold(symbol)
        if price * size * 100 < floor and (prior := self.before(symbol, ns)):  # 小一些的单子多，有现成报价就不再请求
            self._store(symbol, ns, price, size, prior, "成交前", "live")
            return
        asked = False
        if self.cache.allow_snapshot(symbol, time.time_ns()):
            asked = True
            try:
                r = lm.session().get(f"{of.BASE}/quotes/latest", params={"symbols": symbol, "feed": "opra"}, headers=ad._headers(), timeout=5)
                r.raise_for_status()
                q = r.json()["quotes"][symbol]
                row = [q["bp"], q["ap"], sides.trade_ns(q["t"])]
                sizes = (q.get("bs"), q.get("as"))
                if nbbo.valid_quote(row[0], row[1]):
                    self.cache.update(symbol, row[0], row[1], row[2], *sizes)
                    how = "成交时" if row[2] <= ns else "成交后"
                    source = "snapshot"
                else:  # 0 / 0：这个合约没有盘口（如 SPX），不当报价
                    row = None
                    self.cache.note_snapshot_miss(symbol, time.time_ns())
            except Exception as exc:  # 取不到：试试成交前记下的
                row = None
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status == 429:
                    self.coverage["http_429"] = int(self.coverage.get("http_429", 0)) + 1
                else:
                    self.coverage["snapshot_fail"] = int(self.coverage.get("snapshot_fail", 0)) + 1
        post_trade = None
        if how == "成交后" and row is not None:
            post_trade = {"bid": row[0], "ask": row[1], "quote_ts": row[2], "bid_size": sizes[0], "ask_size": sizes[1]}
            row, how, source = None, "", ""
        if how != "成交时" and (prior := self.before(symbol, ns)):
            row, how, source, sizes = prior, "成交前", "live", (None, None)
        elif how != "成交时" and (live := self.cache.live_before(symbol, ns)):
            row, how, source = [live["bid"], live["ask"], live["quote_ns"]], "缓存", "live"
            sizes = (live["bid_size"], live["ask_size"])
        if post_trade is not None:
            k = sides.key(symbol, ns, price, size)
            with self.lock:
                self.meta.setdefault(k, {})
                self.meta[k]["post_trade_quote"] = post_trade
        if row is None and not asked:  # 限频没请求：用缓存里成交前最近的实时报价
            if live := self.cache.live_before(symbol, ns):
                row, how, source = [live["bid"], live["ask"], live["quote_ns"]], "缓存", "live"
                sizes = (live["bid_size"], live["ask_size"])
        if row is not None and sides.causal_quote_reason(ns, row):
            # Stale / locked / crossed / future quotes stay out of raw NBBO.
            if row[2] is not None and int(row[2]) > int(ns):
                k = sides.key(symbol, ns, price, size)
                with self.lock:
                    self.meta.setdefault(k, {})
                    self.meta[k]["post_trade_quote"] = {"bid": row[0], "ask": row[1], "quote_ts": row[2]}
            row = None
        if row is None or not nbbo.valid_quote(row[0], row[1]):
            if self._fallback(symbol, ns, price, size):
                return
            self._store_missing(symbol, ns, price, size)  # 都没有就留空，图上是 ❓
            return
        self._store(symbol, ns, price, size, row, how, source, sizes)

    def _msg_ns(self, t) -> int | None:
        if t is None:
            return None
        if hasattr(t, "to_unix_nano"):
            try:
                return int(t.to_unix_nano())
            except Exception:
                return None
        try:
            return int(sides.trade_ns(t))
        except Exception:
            return None

    def _ocim01_refresh_quote(self, symbol: str, ns: int, price: float, size: float) -> None:
        k = sides.key(symbol, ns, price, size)
        meta = self.meta.get(k) or {}
        self._ocim01_capture(
            {
                "S": symbol,
                "p": price,
                "s": size,
                "t": ns,
                "c": self.codes.get(k, ""),
                "x": meta.get("exchange"),
                "i": meta.get("trade_id"),
            },
            received_at=self.trade_recv.get(k) or meta.get("received_at") or meta.get("trade_received_at") or time.time_ns(),
            quote=meta,
        )

    def _ocim01_capture(self, msg: dict, *, received_at: int, quote: dict | None = None) -> None:
        symbol = msg.get("S")
        if not symbol:
            return
        code = of.OCC.match(str(symbol))
        watched = bool(code and code[1] in ROOTS)
        root = code[1] if code else ""
        display_min = capture_floor(root, watched=watched)
        try:
            premium = float(msg["p"]) * float(msg["s"]) * 100
        except Exception:
            return
        codes = codes_text(msg.get("c"))
        flags = parse_condition_flags(codes)
        ns = msg.get("t") if isinstance(msg.get("t"), int) else self._msg_ns(msg.get("t"))
        if ns is None:
            return
        self.coverage["seen"] = int(self.coverage.get("seen", 0)) + 1
        buf = self.leg_buffer.setdefault(root, [])
        buf.append({"msg": dict(msg), "ns": ns, "premium": premium, "codes": codes, "received_at": received_at})
        cutoff = ns - 1_000_000_000
        self.leg_buffer[root] = [x for x in buf if x["ns"] >= cutoff][-400:]
        companion = False
        if watched and (flags["multi_leg"] or flags["stock_tied"] or premium >= display_min):
            companion = True
        elif watched:
            companion = any(
                parse_condition_flags(x["codes"])["multi_leg"] or parse_condition_flags(x["codes"])["stock_tied"]
                for x in self.leg_buffer[root]
                if abs(int(x["ns"]) - int(ns)) <= 1_000_000_000
            )
        keep = bool(
            premium >= display_min
            or (watched and (flags["multi_leg"] or flags["stock_tied"] or companion))
        )
        # Keep large orders, multi-leg / stock-tied legs, and nearby companion prints.
        # Small single-leg prints are not stored; their quotes are not needed for direction.
        if not keep:
            self.coverage["dropped_single_below"] = int(self.coverage.get("dropped_single_below", 0)) + 1
            return
        if watched and premium < display_min:
            self.coverage["small_multileg_kept"] = int(self.coverage.get("small_multileg_kept", 0)) + 1
        causal = nbbo.choose_causal_quote(self.cache, symbol, ns)
        prior = self.before(symbol, ns)
        bid = ask = q_ns = bid_size = ask_size = None
        if prior:
            bid, ask, q_ns = prior[0], prior[1], prior[2]
        elif causal.get("quote_quality") not in {None, "MISSING"} and causal.get("quote_ns") is not None:
            bid, ask, q_ns = causal.get("bid"), causal.get("ask"), causal.get("quote_ns")
            bid_size, ask_size = causal.get("bid_size"), causal.get("ask_size")
        stored = quote or {}
        stored_quality = stored.get("quote_quality")
        post_trade = stored.get("post_trade_quote")
        ewma = None
        if stored.get("ewma_bid") is not None:
            ewma = {"bid": stored.get("ewma_bid"), "ask": stored.get("ewma_ask"), "quote_ts": stored.get("ewma_quote_ns")}
        if stored.get("quote_ns") is not None and stored.get("bid") is not None:
            stored_q = nbbo.quote_quality(ns, stored.get("bid"), stored.get("ask"), stored.get("quote_ns"))
            if stored_q == "FUTURE":
                post_trade = post_trade or {"bid": stored.get("bid"), "ask": stored.get("ask"), "quote_ts": stored.get("quote_ns")}
            elif stored_q == "CAUSAL_OK" and q_ns is None:
                bid, ask, q_ns = stored.get("bid"), stored.get("ask"), stored.get("quote_ns")
                bid_size, ask_size = stored.get("bid_size"), stored.get("ask_size")
        pit = self.cache.pit_before(symbol, ns) or {}
        oi_meta = self.oi.meta(symbol) if hasattr(self.oi, "meta") else {"oi": self.oi.get(symbol), "oi_asof": None, "oi_available_at": None}
        rec = build_record(
            source="cloud_recorder",
            symbol=symbol,
            price=msg.get("p"),
            size=msg.get("s"),
            execution_ts=ns,
            received_at=received_at,
            condition=codes,
            exchange=msg.get("x"),
            trade_id=msg.get("i"),
            report_ts=msg.get("r"),
            bid=bid,
            ask=ask,
            bid_size=bid_size if bid_size is not None else stored.get("bid_size"),
            ask_size=ask_size if ask_size is not None else stored.get("ask_size"),
            quote_ts=q_ns,
            underlying=code[1] if code else None,
            underlying_price=pit.get("underlying_price"),
            iv=pit.get("iv"),
            delta=pit.get("delta"),
            gamma=pit.get("gamma"),
            vega=pit.get("vega"),
            theta=pit.get("theta"),
            greeks_asof=pit.get("greeks_asof"),
            oi=oi_meta.get("oi"),
            oi_asof=oi_meta.get("oi_asof"),
            oi_available_at=oi_meta.get("oi_available_at"),
            display_min=display_min,
            quote_received_at=stored.get("quote_received_at") if stored.get("quote_received_at") is not None else self.quote_recv_before(symbol, ns, q_ns),
            trade_received_at=received_at,
            post_trade_quote=post_trade,
            ewma_quote=ewma,
            sequence=msg.get("q") or msg.get("sequence"),
        )
        if post_trade and rec["quote_quality"] != "CAUSAL_OK":
            rec["data_quality"] = list(dict.fromkeys([*(rec.get("data_quality") or []), "POST_TRADE_SNAPSHOT_IGNORED"]))
        self.ocim01.upsert(rec)
        self.coverage["ocim_recorded"] = int(self.coverage.get("ocim_recorded", 0)) + 1

    def handle(self, messages: list[dict]) -> None:
        for m in messages:
            if m.get("T") == "q":
                self._ingest_stream_quote(m)
                continue
            if m.get("T") == "t":
                recv_ns = time.time_ns()
                try:
                    with self.lock:
                        self.cum_vol[m["S"]] += int(m["s"])
                except Exception:  # 成交格式异常不影响录制
                    pass
                exec_ns = self._msg_ns(m.get("t"))
                if exec_ns is not None:
                    self.last_trade_execution_ts = int(exec_ns)
                    self.last_trade_received_at = int(recv_ns)
                    try:
                        self.trade_recv[sides.key(m["S"], exec_ns, m["p"], m["s"])] = int(recv_ns)
                    except Exception:
                        pass
                try:
                    self._ocim01_capture(m, received_at=recv_ns)
                except Exception:
                    pass
            flags = parse_condition_flags(m.get("c"))
            code = of.OCC.match(m.get("S") or "")
            watched_root = bool(code and code[1] in ROOTS)
            small_multileg = watched_root and (flags["multi_leg"] or flags["stock_tied"])
            if m.get("T") != "t":
                continue
            if m["p"] * m["s"] * 100 < WATCH and not small_multileg:
                continue
            if small_multileg and m["p"] * m["s"] * 100 < WATCH:
                ns_ = self._msg_ns(m.get("t"))
                if ns_ is not None:
                    with self.lock:
                        self.extra.add(m["S"])
                        self._quote_lru.touch(m["S"], ns_, traded=True)
                continue
            if wanted(m):
                ns_ = m["t"].to_unix_nano()
                if (c_ := codes_text(m.get("c"))):
                    with self.lock:
                        self.codes[sides.key(m["S"], ns_, m["p"], m["s"])] = c_
                self.pool.submit(self.quote, m["S"], ns_, m["p"], m["s"])
            code = of.OCC.match(m["S"])
            if code and code[1] not in ROOTS:
                if wanted(m):
                    with self.lock:
                        self.market.add(m["S"])
                        self._quote_lru.touch(m["S"], ns_, traded=True)
                    self.sync_quote_subscriptions()
            elif code and len(self.extra) < POLL_TOP:
                # Live prints subscribe on demand even when DTE>60 or strike>±15%.
                if live_nbbo.allow_dynamic_quote_contract(m["S"]):
                    self.extra.add(m["S"])
                    self._quote_lru.touch(m["S"], self._msg_ns(m.get("t")), traded=True)
                    self.sync_quote_subscriptions()

    def _ingest_stream_quote(self, msg: dict) -> None:
        symbol = msg.get("S")
        if not symbol:
            return
        try:
            q_ns = sides.trade_ns(msg["t"]) if not hasattr(msg.get("t"), "to_unix_nano") else msg["t"].to_unix_nano()
        except Exception:
            q_ns = live_nbbo.parse_quote_ns(msg.get("t"))
        if q_ns is None:
            return
        bid, ask = msg.get("bp"), msg.get("ap")
        if not nbbo.valid_quote(bid, ask):
            return
        now = time.time_ns()
        self.seen[symbol].append(([bid, ask, q_ns], now))
        self.cache.update(symbol, bid, ask, q_ns, msg.get("bs"), msg.get("as"))
        self._remember_quote_event({
            "symbol": symbol, "bid": bid, "ask": ask, "quote_ts": q_ns,
            "bid_size": msg.get("bs"), "ask_size": msg.get("as"), "received_at": now,
            "source": "opra_ws", "feed": "opra",
        })

    def _remember_quote_event(self, event: dict) -> None:
        """Keep a quote only when bid/ask/size changed. Cache still updates every tick."""
        try:
            from quant_lab.live_record_io import quote_unchanged
        except Exception:
            quote_unchanged = None
        symbol = str(event.get("symbol") or "")
        prev = self._last_quote_event.get(symbol)
        if quote_unchanged and quote_unchanged(prev, event):
            self.coverage["quote_deduped"] = int(self.coverage.get("quote_deduped", 0)) + 1
            return
        self._last_quote_event[symbol] = event
        self.quote_events.append(event)
        if len(self.quote_events) > 20000:
            self.quote_events = self.quote_events[-12000:]

    def reserved_quote_symbols(self, budget: int) -> list[str]:
        with self.lock:
            extra = list(self.extra)
            market = list(self.market)
        traded = {"_": {c: float(i) for i, c in enumerate(reversed(self.top))}}
        root_of = {r: t for t, roots in getattr(lm, "ROOTS", {}).items() for r in roots}
        for t in ROOTS:
            root_of.setdefault(t, t)
        day = str(pd.Timestamp.now(tz=ad.NY).date())
        return live_nbbo.select_quote_contracts(
            traded,
            extra=extra + market,
            watch=extra,
            prewarmed=self.top[:],
            root_of=root_of,
            budget=budget,
            per_ticker=live_nbbo.PER_TICKER_RESERVE,
            spx_cap=live_nbbo.SPX_WS_CAP if budget <= QUOTE_WS_BUDGET else live_nbbo.SPX_POLL_CAP,
            hot=self._quote_lru.hot_symbols(),
            leaps=self._prewarmed_leaps,
            last_seen=self._quote_lru.last_seen,
            last_trade=self._quote_lru.last_trade,
            day=day,
            spots=self.spots,
        )

    def watched(self) -> list[str]:
        return self.reserved_quote_symbols(POLL_TOP)

    def sync_quote_subscriptions(self) -> None:
        """Subscribe quotes on the existing OPRA socket. Never opens a second connection."""
        ws = self._ws
        if ws is None:
            return
        wanted = set(self.reserved_quote_symbols(QUOTE_WS_BUDGET))
        add = sorted(wanted - self._quote_subs)
        drop = sorted(self._quote_subs - wanted)
        if not add and not drop:
            return
        try:
            import msgpack
            with self._ws_lock:
                if drop:
                    ws.send_binary(msgpack.packb({"action": "unsubscribe", "quotes": drop}))
                if add:
                    ws.send_binary(msgpack.packb({"action": "subscribe", "quotes": add}))
            self._quote_subs = wanted
        except Exception as exc:
            print(f"报价订阅失败 {type(exc).__name__}", flush=True)

    def recent(self, start: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
        names = self.watched()
        return of.big_trades(names, (start, end - of.LATE), set(), set(), lm.session()) if names else []

    def sweep(self) -> None:
        """回头查最近的成交；没录到方向的，用成交前记下的报价补。"""
        now = pd.Timestamp.now(tz=ad.NY)
        for t in self.recent(now - pd.Timedelta(seconds=REACH), now):
            ns = sides.trade_ns(t["time"])
            k = sides.key(t["symbol"], ns, t["price"], t["size"])
            if t.get("codes") and k not in self.codes:
                with self.lock:
                    self.codes[k] = codes_text(t.get("codes"))
            if ns > time.time_ns() - 10_000_000_000 or k in self.quotes:  # 刚成交的正在录，下一轮再看
                continue
            if row := self.before(t["symbol"], ns):
                self._store(t["symbol"], ns, t["price"], t["size"], row, "补回", "live")
            elif k not in self.meta and self._fallback(t["symbol"], ns, t["price"], t["size"]):
                pass

    def sweeper(self, done: threading.Event) -> None:
        while not done.wait(SWEEP):
            try:
                self.sweep()
            except Exception as exc:  # 这一轮没补成，下一轮还会查到
                print(f"补漏失败 {type(exc).__name__}", flush=True)

    def refresh(self) -> None:
        """今天成交额最大的合约。"""
        day, best = str(pd.Timestamp.now(tz=ad.NY).date()), {}
        for root in sorted(ROOTS):
            try:
                best |= {c: v["premium"] for c, v in of.chain(root, day, lm.session(), feed="opra").items()}
            except Exception as exc:
                print(f"名单读取失败 {type(exc).__name__}", flush=True)
        if best:
            traded: dict[str, dict[str, float]] = {}
            for contract, premium in best.items():
                root = live_nbbo.occ_root(contract)
                traded.setdefault(root, {})[contract] = float(premium)
            self.top = live_nbbo.select_quote_contracts(
                traded,
                extra=list(self.extra),
                watch=self.extra,
                prewarmed=(),
                budget=POLL_TOP,
                per_ticker=live_nbbo.PER_TICKER_RESERVE,
                spx_cap=live_nbbo.SPX_POLL_CAP,
                day=day,
                spots=self.spots,
            )
            with self.lock:
                for symbol in self.top[:QUOTE_WS_BUDGET]:
                    self.extra.add(symbol)
                    self._quote_lru.touch(symbol)
            self.sync_quote_subscriptions()

    def snap(self, symbols: list[str]) -> None:
        try:
            r = lm.session().get(f"{of.BASE}/quotes/latest", params={"symbols": ",".join(symbols), "feed": "opra"}, headers=ad._headers(), timeout=5)
            r.raise_for_status()
            now = time.time_ns()
            for c, q in r.json()["quotes"].items():
                q_ns = sides.trade_ns(q["t"])
                self.seen[c].append(([q["bp"], q["ap"], q_ns], now))
                self.cache.update(c, q["bp"], q["ap"], q_ns, q.get("bs"), q.get("as"))
                self._remember_quote_event({
                    "symbol": c, "bid": q.get("bp"), "ask": q.get("ap"), "quote_ts": q_ns,
                    "bid_size": q.get("bs"), "ask_size": q.get("as"), "received_at": now,
                    "source": "quotes/latest", "feed": "opra",
                })
        except Exception:  # 这一秒没记到，不影响录制
            pass

    def prewarm_snapshots(self) -> None:
        """Warm near-expiry, near-spot watchlist contracts before the first large print."""
        names = live_nbbo.prewarm_root_order([(r, r if r not in {"SPXW", "NDXP"} else ("SPX" if r == "SPXW" else "NDX")) for r in ROOTS])
        if not names:
            return
        day = str(pd.Timestamp.now(tz=ad.NY).date())
        warmed_all = []
        for _ in range(min(4, len(names))):
            root, ticker = names[self._prewarm_i % len(names)]
            self._prewarm_i += 1
            try:
                spot = self.spots.get(ticker)
                leaps = (self._prewarm_i % 2) == 0
                params = live_nbbo.snapshot_params_leaps(day, spot) if leaps else live_nbbo.snapshot_params(day, spot)
                payload = ad._get(f"{of.BASE}/snapshots/{root}", params, lm.session())
                snaps = (payload or {}).get("snapshots") or {}
                warmed = []
                ranked = []
                for symbol, parsed in live_nbbo.parse_snapshot_quotes(snaps):
                    self.cache.update(symbol, parsed["bid"], parsed["ask"], parsed["quote_ts"], parsed.get("bid_size"), parsed.get("ask_size"))
                    self.cache.update_pit(symbol, parsed, parsed.get("quote_ts"))
                    warmed.append(symbol)
                    under = parsed.get("underlying_price")
                    if under:
                        self.spots[ticker] = float(under)
                    dte = live_nbbo.contract_dte(symbol, day)
                    dist = live_nbbo.contract_strike_distance(symbol, self.spots.get(ticker))
                    ranked.append((
                        9_999 if dte is None else max(0, int(dte)),
                        9.0 if dist is None else float(dist),
                        symbol,
                    ))
                ranked.sort()
                if warmed:
                    with self.lock:
                        for _dte, _dist, symbol in ranked[: live_nbbo.PER_TICKER_RESERVE]:
                            self.extra.add(symbol)
                            self._quote_lru.touch(symbol)
                        if leaps:
                            self._prewarmed_leaps.update(warmed)
                    warmed_all.extend(warmed)
            except Exception:
                continue
        if warmed_all:
            self.sync_quote_subscriptions()

    def poll(self, done: threading.Event) -> None:
        with ThreadPoolExecutor(10) as ex:
            while not done.is_set():
                t0 = time.time()
                names = self.watched()
                self.sync_quote_subscriptions()
                list(ex.map(self.snap, [names[i:i + 100] for i in range(0, len(names), 100)]))
                done.wait(max(0.05, 1 - (time.time() - t0)))

    def refresher(self, done: threading.Event) -> None:
        while not done.is_set():
            self.refresh()
            done.wait(300 if self.top else 60)

    def online(self) -> None:
        now = pd.Timestamp.now(tz=ad.NY)
        if not self.started:
            self.started = True
            if not self.spans[:-1] and not "12:45" <= now.strftime("%H:%M") <= "12:55":  # 换班和重启不重复报
                notify(f"✅ 期权大单录制已开始（{now:%m-%d %H:%M} ET）")
        elif self.warned:
            notify(f"✅ 期权大单录制已恢复（{now:%H:%M} ET）")
        self.down, self.warned = None, False
        self.close_stream_gap()
        self._reconnect_retries = 0

    def open_stream_gap(self, error_type: str) -> None:
        """Record a reconnect window. Public logs stay free of symbols and prices."""
        if self._open_gap is not None:
            return
        now = time.time_ns()
        self._open_gap = {
            "disconnected_at": now,
            "reconnected_at": None,
            "last_trade_execution_ts": self.last_trade_execution_ts,
            "last_trade_received_at": self.last_trade_received_at,
            "error_type": str(error_type or "unknown"),
            "backfill": "sweep",
        }
        self.coverage["stream_gaps"] = int(self.coverage.get("stream_gaps", 0)) + 1

    def close_stream_gap(self) -> None:
        gap = self._open_gap
        if gap is None:
            return
        gap["reconnected_at"] = time.time_ns()
        with self.lock:
            self.gaps.append(dict(gap))
        self._open_gap = None

    def offline(self) -> None:
        self.drops += 1
        self.down = self.down or time.time()
        if not self.warned and time.time() - self.down > 60:
            self.warned = True
            notify("⚠️ 期权大单录制断线超过 1 分钟，正在自动重连；这段时间的大单会自动补回")

    def quote_coverage_snapshot(self, meta: dict | None = None) -> dict:
        from quant_lab.quote_coverage import coverage_from_rows
        rows = []
        for rec in (meta or self.meta).values():
            if not isinstance(rec, dict):
                continue
            rows.append({
                "symbol": rec.get("symbol"),
                "ticker": live_nbbo.ticker_of_contract(str(rec.get("symbol") or "")),
                "trade_ns": rec.get("trade_ns"),
                "bid": rec.get("bid"),
                "ask": rec.get("ask"),
                "quote_ns": rec.get("quote_ns"),
                "premium": (float(rec.get("price") or 0) * float(rec.get("size") or 0) * 100),
            })
        got = coverage_from_rows(rows, day=str(pd.Timestamp.now(tz=ad.NY).date()))
        return {
            "causal_n": got["n"],
            "causal_covered": got["covered"],
            "causal_pct": got["pct"],
            "median_quote_age_ms": got["median_quote_age_ms"],
            "causal_alert": got["alert"],
            "causal_tickers": got["tickers"],
        }

    def save(self) -> None:
        with self.lock:
            meta = dict(self.meta)
            state = {"quotes": dict(self.quotes), "spans": [list(s) for s in self.spans], "market": sorted(self.market),
                     "meta": dict(self.meta), "cum_vol": dict(self.cum_vol), "codes": dict(self.codes),
                     "prev_oi": dict(self.oi.oi), "prev_oi_day": self.oi.loaded_day,
                     "prev_oi_sources": dict(self.oi.sources),
                     "ocim01": self.ocim01.values(), "quote_events": list(self.quote_events),
                     "coverage": dict(self.coverage) | self.quote_coverage_snapshot(meta),
                     "gaps": [dict(g) for g in self.gaps]}
        tmp = self.out.with_suffix(".tmp")
        tmp.write_bytes(sides.seal(state))
        tmp.replace(self.out)
        if self.jsonl is not None:
            try:
                lines = [json.dumps(v | {"key": k}, ensure_ascii=False) for k, v in sorted(meta.items(), key=lambda kv: kv[1]["trade_ns"])]
                tmpj = self.jsonl.with_suffix(".jsonl.tmp")
                tmpj.write_text("".join(x + "\n" for x in lines), encoding="utf-8")
                tmpj.replace(self.jsonl)
            except Exception as exc:  # JSONL 写失败不影响加密快照
                print(f"JSONL 写入失败 {type(exc).__name__}", flush=True)
        if self.ocim01_path is not None:
            try:
                write_jsonl(self.ocim01_path, self.ocim01.values())
            except Exception as exc:
                print(f"OCIM-01 JSONL 写入失败 {type(exc).__name__}", flush=True)

    def load_oi(self, day: str | None = None) -> None:
        """后台读 prev_oi；失败就空着，不影响录制。"""
        try:
            day = day or str(pd.Timestamp.now(tz=ad.NY).date())
            paths = [ROOT / "data" / "option_oi_contracts"]
            if os.environ.get("RECORDER_OI_CSV"):
                paths.insert(0, Path(os.environ["RECORDER_OI_CSV"]))
            n = self.oi.load(ROOTS, day, csv_paths=paths, alpaca=not os.environ.get("RECORDER_OI_OFFLINE"))
            print(f"prev_oi 读到 {n} 个合约", flush=True)
        except Exception as exc:
            print(f"prev_oi 读取失败 {type(exc).__name__}", flush=True)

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
            self._ws = ws
            try:
                self.sync_quote_subscriptions()
            except Exception:
                pass
            if until is None:
                return
            clock = lambda: pd.Timestamp.now(tz=ad.NY).strftime("%H:%M:%S")  # noqa: E731
            span = [clock(), clock()]
            with self.lock:
                self.spans.append(span)
            print(f"{span[0]} 已连接", flush=True)
            self.online()
            while pd.Timestamp.now(tz=ad.NY) < until:
                try:
                    self.handle(read())
                except websocket.WebSocketTimeoutException:  # 30 秒没有成交：开盘前正常，用 ping 确认还连着
                    ws.ping()
                span[1] = clock()
        finally:
            self._ws = None
            self._quote_subs = set()
            ws.close()

    def run(self, until: pd.Timestamp) -> None:
        done = threading.Event()

        def saver():
            while not done.wait(5):
                self.save()
        t = threading.Thread(target=saver, daemon=True)
        t.start()
        threading.Thread(target=self.load_oi, daemon=True).start()
        for job in (self.refresher, self.poll, self.sweeper):
            threading.Thread(target=job, args=(done,), daemon=True).start()

        def pit_loop():
            while not done.wait(15):
                self.prewarm_snapshots()

        threading.Thread(target=pit_loop, daemon=True).start()
        while pd.Timestamp.now(tz=ad.NY) < until:
            try:
                self.stream(until)
            except Exception as exc:  # 断线重连；中断期间的单子由 sweep 补。只写错误类型，不写内容
                print(f"断线 {type(exc).__name__}{'：' + str(exc) if type(exc) is ConnectionError else ''}", flush=True)
                self.offline()
                self.open_stream_gap(type(exc).__name__)
                self._reconnect_retries += 1
                delay = reconnect_delay(self._reconnect_retries)
                print(f"重连等待 {delay:.1f}s（第 {self._reconnect_retries} 次）", flush=True)
                time.sleep(delay)
        self.pool.shutdown(wait=True)
        try:
            self.sweep()
        except Exception as exc:
            print(f"补漏失败 {type(exc).__name__}", flush=True)
        done.set()
        t.join()
        self.ocim01.mark_final(time.time_ns())
        self.save()
        total = (f"录到 {len(self.quotes)} 笔报价（成交时 {self.how['成交时']}、成交前 {self.how['成交前']}、成交后 {self.how['成交后']}、"
                 f"补回 {self.how['补回']}、缓存 {self.how['缓存']}、平滑 {self.how['平滑']}），没取到 {self.missed} 笔，断线 {self.drops} 次")
        print(f"结束：{total}", flush=True)
        if self.started:
            notify(f"📼 期权录制{'上午班' if until.hour < 13 else '下午班'}结束：{total}")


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
        print(f"open={'true' if bounds and now < bounds[1] + CURB else 'false'}\nday={day}")
        return 0
    if a.check:
        Recorder(Path(a.out)).stream(None)
        print("连接、登录、订阅全部成功")
        r = Recorder(Path(a.out))
        r.refresh()
        t0 = time.time()
        with ThreadPoolExecutor(10) as ex:
            list(ex.map(r.snap, [r.top[i:i + 100] for i in range(0, len(r.top), 100)]))
        print(f"活跃合约 {len(r.top)} 个，记一遍报价 {time.time() - t0:.2f} 秒，记到 {len(r.seen)} 个")
        now = pd.Timestamp.now(tz=ad.NY)
        day = now.normalize() if now.hour >= 10 else now.normalize() - pd.Timedelta(days=1)
        t0 = time.time()
        got = r.recent(day + pd.Timedelta(hours=9, minutes=30), min(now, day + pd.Timedelta(hours=16, minutes=15)))
        print(f"补漏查询 {time.time() - t0:.2f} 秒，全天 ≥20 万 {len(got)} 笔")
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
