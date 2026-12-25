"""录制端盘口缓存：实时 NBBO 缓存 + EWMA 平滑兜底 + 盘前 prev_oi 缓存。

给 scripts/option_side_recorder.py 用（Unusual Whales 风格的做法）：
- 每个合约记住最近一次有效 NBBO（bid、ask、bid_size、ask_size、报价时间），并维护 EWMA 平滑盘口。
- 成交到来时按顺序找：成交前最近的有效实时报价 → 按需快照（由调用方请求，这里只管限频和缓存）→ 60 秒内的 EWMA 平滑盘口 → 缺失。
- 没有报价就如实记 missing，绝不编造；SPX / SPXW / VIX 这类免费源没有盘口的指数期权直接跳过按需请求。
- prev_oi：启动时从 Alpaca 合约接口（免费，含 open_interest）或本地 CSV 读前一日未平仓量。
只读行情，不碰账户。
"""
from __future__ import annotations

import csv
import threading
from collections import defaultdict, deque
from pathlib import Path

NS_PER_MS = 1_000_000
EWMA_ALPHA = 0.3
EWMA_MAX_AGE_NS = 60 * 1_000_000_000  # EWMA 兜底最多用 60 秒内的平滑盘口
LIVE_MAX_AGE_NS = 60 * 1_000_000_000  # 实时缓存报价离成交超过 60 秒就不当实时用
KEEP = 150
NO_QUOTE_ROOTS = frozenset({"SPX", "SPXW", "VIX", "VIXW"})  # 实测 Alpaca OPRA 对这些指数期权只给 0 / 0 盘口


def occ_root(symbol: str) -> str:
    """OCC 合约代码的标的部分：字母开头到第一个数字之前。"""
    i = 0
    while i < len(symbol) and not symbol[i].isdigit():
        i += 1
    return symbol[:i]


def valid_quote(bid, ask) -> bool:
    """有效 NBBO：两边都大于 0 且 ask >= bid（单边为 0 的盘口判不了买卖方向，不用）。"""
    try:
        b, a = float(bid), float(ask)
    except (TypeError, ValueError):
        return False
    return b > 0 and a > 0 and a >= b


def lag_ms(trade_ns: int, quote_ns: int | None) -> int | None:
    """trade_ts - quote_ts，毫秒；正数表示报价早于成交。"""
    if quote_ns is None:
        return None
    return int(round((int(trade_ns) - int(quote_ns)) / NS_PER_MS))


class QuoteCache:
    """每个合约的实时盘口缓存和 EWMA 平滑盘口。线程安全。"""

    def __init__(self, alpha: float = EWMA_ALPHA):
        self.alpha = alpha
        self.lock = threading.Lock()
        self.hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=KEEP))  # (bid, ask, bs, as, quote_ns)
        self.ewma: dict[str, deque] = defaultdict(lambda: deque(maxlen=KEEP))  # (ewma_bid, ewma_ask, quote_ns)
        self.snapshot_at: dict[str, int] = {}  # 上次按需快照的本地时间 ns
        self.no_quote_until: dict[str, int] = {}  # 快照没有有效盘口的合约，到这个时间前不再请求

    def update(self, symbol: str, bid, ask, quote_ns: int, bid_size=None, ask_size=None) -> bool:
        """记一次报价；无效报价（如 0 / 0）不进缓存，返回 False。"""
        if not valid_quote(bid, ask):
            return False
        b, a, q = float(bid), float(ask), int(quote_ns)
        with self.lock:
            h = self.hist[symbol]
            if h and h[-1][4] == q and h[-1][0] == b and h[-1][1] == a:
                return True  # 同一条报价重复记，不重复平滑
            if h and q < h[-1][4]:
                return True  # 比已有的旧，忽略
            h.append((b, a, bid_size, ask_size, q))
            e = self.ewma[symbol]
            if e:
                pb, pa = e[-1][0], e[-1][1]
                e.append((self.alpha * b + (1 - self.alpha) * pb, self.alpha * a + (1 - self.alpha) * pa, q))
            else:
                e.append((b, a, q))
        return True

    def live_before(self, symbol: str, trade_ns: int, max_age_ns: int = LIVE_MAX_AGE_NS) -> dict | None:
        """成交时刻（含）之前最近的一条有效实时报价，且不早于 max_age_ns。"""
        with self.lock:
            rows = list(self.hist.get(symbol, ()))
        for b, a, bs, as_, q in reversed(rows):
            if q <= trade_ns:
                if trade_ns - q > max_age_ns:
                    return None
                return {"bid": b, "ask": a, "bid_size": bs, "ask_size": as_, "quote_ns": q}
        return None

    def ewma_before(self, symbol: str, trade_ns: int, max_age_ns: int = EWMA_MAX_AGE_NS) -> dict | None:
        """成交时刻之前最近的 EWMA 平滑盘口，超过 max_age_ns 不用。"""
        with self.lock:
            rows = list(self.ewma.get(symbol, ()))
        for b, a, q in reversed(rows):
            if q <= trade_ns:
                if trade_ns - q > max_age_ns:
                    return None
                return {"bid": round(b, 4), "ask": round(a, 4), "bid_size": None, "ask_size": None, "quote_ns": q}
        return None

    def allow_snapshot(self, symbol: str, now_ns: int) -> bool:
        """按需快照限频：无盘口指数（SPX 等）直接不请求；刚发现快照没有有效盘口的合约，冷却期内不再请求。
        其余照旧每笔请求一次最新报价（和原来一样），不因为缓存而少拿成交时的盘口。"""
        if occ_root(symbol) in NO_QUOTE_ROOTS:
            return False
        with self.lock:
            return now_ns >= self.no_quote_until.get(symbol, 0)

    def note_snapshot_miss(self, symbol: str, now_ns: int, miss_ttl_ns: int = 30_000_000_000) -> None:
        with self.lock:
            self.no_quote_until[symbol] = now_ns + miss_ttl_ns


def choose_quote(cache: QuoteCache, symbol: str, trade_ns: int, snapshot=None) -> dict:
    """缓存里选报价：实时（成交前）→ EWMA 兜底 → missing。snapshot 由调用方在两者之间插入。

    返回 dict：bid、ask、bid_size、ask_size、quote_ns、quote_source、quote_lag_ms。
    """
    live = cache.live_before(symbol, trade_ns)
    if live:
        return live | {"quote_source": "live", "quote_lag_ms": lag_ms(trade_ns, live["quote_ns"])}
    if snapshot is not None:
        return snapshot
    ew = cache.ewma_before(symbol, trade_ns)
    if ew:
        return ew | {"quote_source": "ewma_fallback", "quote_lag_ms": lag_ms(trade_ns, ew["quote_ns"])}
    return missing_quote()


def missing_quote() -> dict:
    return {"bid": None, "ask": None, "bid_size": None, "ask_size": None, "quote_ns": None,
            "quote_source": "missing", "quote_lag_ms": None}


# ---------- prev_oi ----------

_SYM_COLS = ("合约", "symbol", "contract", "contractSymbol", "option_symbol")
_OI_COLS = ("OI", "prev_oi", "open_interest", "openInterest", "oi")
_DATE_COLS = ("OI日期", "oi_date", "open_interest_date", "date", "日期")


def load_prev_oi_csv(paths) -> dict[str, int]:
    """从本地 CSV 读合约级 OI（列名兼容中英文）。同一合约多行时取日期最早之后的最后一行。读不到就返回空。"""
    out: dict[str, tuple[str, int]] = {}
    for p in paths:
        p = Path(p)
        try:
            if p.is_dir():
                files = sorted(p.glob("*.csv"))
            elif p.is_file():
                files = [p]
            else:
                continue
            for f in files:
                with f.open(encoding="utf-8-sig", newline="") as fh:
                    rd = csv.DictReader(fh)
                    cols = rd.fieldnames or []
                    sc = next((c for c in _SYM_COLS if c in cols), None)
                    oc = next((c for c in _OI_COLS if c in cols), None)
                    dc = next((c for c in _DATE_COLS if c in cols), None)
                    if not sc or not oc:
                        continue
                    for row in rd:
                        sym = (row.get(sc) or "").strip()
                        try:
                            oi = int(round(float(row.get(oc))))
                        except (TypeError, ValueError):
                            continue
                        if not sym or oi < 0:
                            continue
                        d = (row.get(dc) or "") if dc else ""
                        if sym not in out or d >= out[sym][0]:
                            out[sym] = (d, oi)
        except Exception:  # 本地文件坏了不影响录制
            continue
    return {s: v[1] for s, v in out.items()}


def load_prev_oi_alpaca(roots, day: str, fetch_pages=None) -> dict[str, int]:
    """Alpaca 合约接口的 open_interest（免费）。只用 OI 日期早于 day 的，保证是前一日的数。单只失败不影响其他。"""
    if fetch_pages is None:
        import pandas as pd

        from quant_lab import alpaca_options as ao

        def fetch_pages(root):
            start = pd.Timestamp(day)
            return [c for status in ("active",)
                    for page in ao._contract_pages(root, start, start + pd.Timedelta(days=1200), status) for c in page]
    out: dict[str, int] = {}
    for root in sorted(set(roots)):
        if root in ("SPXW", "NDXP", "VIXW"):
            continue  # 周度代码不是合法 underlying；SPX 已经包含 SPXW
        try:
            rows = fetch_pages(root)
        except Exception:
            continue
        for c in rows or ():
            try:
                sym, oi, d = c.get("symbol"), c.get("open_interest"), c.get("open_interest_date")
                if not sym or oi in (None, "") or not d or str(d) >= str(day):
                    continue
                out[sym] = int(round(float(oi)))
            except (TypeError, ValueError, AttributeError):
                continue
    return out


def load_prev_oi_yfinance(roots) -> dict[str, int]:
    """可选兜底：装了 yfinance 才用，否则返回空。"""
    try:
        import yfinance as yf  # type: ignore
    except Exception:
        return {}
    out: dict[str, int] = {}
    for root in sorted(set(roots)):
        try:
            tk = yf.Ticker(root)
            for exp in tk.options or ():
                ch = tk.option_chain(exp)
                for df in (ch.calls, ch.puts):
                    for sym, oi in zip(df["contractSymbol"], df["openInterest"], strict=False):
                        if oi == oi and oi is not None:
                            out[str(sym)] = int(oi)
        except Exception:
            continue
    return out


class PrevOI:
    """prev_oi 缓存：本地 CSV → Alpaca 合约接口 → yfinance（可选）。全部失败就是空，prev_oi 记 null。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.oi: dict[str, int] = {}
        self.sources: dict[str, int] = {}
        self.loaded_day: str | None = None

    def load(self, roots, day: str, csv_paths=(), alpaca: bool = True, yfinance: bool = True, fetch_pages=None) -> int:
        got: dict[str, int] = {}
        counts: dict[str, int] = {}
        local = load_prev_oi_csv(csv_paths) if csv_paths else {}
        counts["csv"] = len(local)
        got.update(local)
        if alpaca:
            remote = load_prev_oi_alpaca(roots, day, fetch_pages)
            counts["alpaca"] = len(remote)
            got = remote | got  # 本地文件优先（测试 / 离线）
        if yfinance and not got:
            yf_got = load_prev_oi_yfinance(roots)
            counts["yfinance"] = len(yf_got)
            got.update(yf_got)
        with self.lock:
            self.oi, self.sources, self.loaded_day = got, counts, day
        return len(got)

    def get(self, symbol: str) -> int | None:
        with self.lock:
            return self.oi.get(symbol)
