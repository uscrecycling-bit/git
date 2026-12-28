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


def quote_quality(trade_ns: int, bid, ask, quote_ns, max_age_ms: float = 1500) -> str:
    """OCIM-01 quote_quality. Post-trade snapshots are FUTURE, never causal NBBO."""
    from quant_lab.ocim_v3.recording import quote_quality as _qq

    return _qq(trade_ns, bid, ask, quote_ns, max_age_ms=max_age_ms)


class QuoteCache:
    """每个合约的实时盘口缓存和 EWMA 平滑盘口。线程安全。"""

    def __init__(self, alpha: float = EWMA_ALPHA):
        self.alpha = alpha
        self.lock = threading.Lock()
        self.hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=KEEP))  # (bid, ask, bs, as, quote_ns)
        self.ewma: dict[str, deque] = defaultdict(lambda: deque(maxlen=KEEP))  # (ewma_bid, ewma_ask, quote_ns)
        self.snapshot_at: dict[str, int] = {}  # 上次按需快照的本地时间 ns
        self.no_quote_until: dict[str, int] = {}  # 快照没有有效盘口的合约，到这个时间前不再请求
        self.pit: dict[str, deque] = defaultdict(lambda: deque(maxlen=KEEP))  # PIT IV/Greeks snapshots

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

    def update_pit(self, symbol: str, pit: dict, quote_ns: int | None = None) -> None:
        """Cache point-in-time IV/Greeks. Missing fields stay missing; nothing is invented."""
        if not symbol or not isinstance(pit, dict):
            return
        asof = pit.get("greeks_asof", quote_ns)
        row = {
            "iv": pit.get("iv"),
            "delta": pit.get("delta"),
            "gamma": pit.get("gamma"),
            "vega": pit.get("vega"),
            "theta": pit.get("theta"),
            "underlying_price": pit.get("underlying_price"),
            "greeks_asof": asof,
        }
        with self.lock:
            buf = self.pit[symbol]
            if buf and buf[-1].get("greeks_asof") == asof:
                buf[-1] = row
            else:
                buf.append(row)

    def pit_before(self, symbol: str, trade_ns: int) -> dict | None:
        """Latest PIT snapshot with greeks_asof <= trade_ns. Future snapshots are ignored."""
        with self.lock:
            rows = list(self.pit.get(symbol, ()))
        chosen = None
        for row in rows:
            asof = row.get("greeks_asof")
            if asof is None or int(asof) > int(trade_ns):
                continue
            if chosen is None or int(asof) >= int(chosen.get("greeks_asof") or 0):
                chosen = dict(row)
        return chosen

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


def choose_causal_quote(cache: QuoteCache, symbol: str, trade_ns: int, snapshot=None) -> dict:
    """OCIM-01 causal chooser: never treat a post-trade snapshot as causal NBBO."""
    live = cache.live_before(symbol, trade_ns)
    if live:
        out = live | {"quote_source": "live", "quote_lag_ms": lag_ms(trade_ns, live["quote_ns"])}
        out["quote_quality"] = quote_quality(trade_ns, out.get("bid"), out.get("ask"), out.get("quote_ns"))
        return out
    if snapshot is not None:
        q_ns = snapshot.get("quote_ns")
        quality = quote_quality(trade_ns, snapshot.get("bid"), snapshot.get("ask"), q_ns)
        if quality != "FUTURE" and q_ns is not None and int(q_ns) <= int(trade_ns):
            out = dict(snapshot)
            out["quote_quality"] = quality
            return out
    ew = cache.ewma_before(symbol, trade_ns)
    if ew:
        out = ew | {"quote_source": "ewma_fallback", "quote_lag_ms": lag_ms(trade_ns, ew["quote_ns"])}
        out["quote_quality"] = quote_quality(trade_ns, out.get("bid"), out.get("ask"), out.get("quote_ns"))
        return out
    miss = missing_quote()
    miss["quote_quality"] = "MISSING"
    if snapshot is not None:
        miss["future_snapshot"] = {
            "bid": snapshot.get("bid"),
            "ask": snapshot.get("ask"),
            "quote_ns": snapshot.get("quote_ns"),
            "quote_quality": "FUTURE",
        }
    return miss


def missing_quote() -> dict:
    return {"bid": None, "ask": None, "bid_size": None, "ask_size": None, "quote_ns": None,
            "quote_source": "missing", "quote_lag_ms": None}


# ---------- prev_oi ----------

_SYM_COLS = ("合约", "symbol", "contract", "contractSymbol", "option_symbol")
_OI_COLS = ("OI", "prev_oi", "open_interest", "openInterest", "oi")
_DATE_COLS = ("OI日期", "oi_date", "open_interest_date", "date", "日期")


def load_prev_oi_csv_meta(paths) -> dict[str, tuple[str, int]]:
    """CSV OI plus as-of date. Same-day or future dates are still filtered by the caller."""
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
    return out


def load_prev_oi_csv(paths) -> dict[str, int]:
    """从本地 CSV 读合约级 OI（列名兼容中英文）。同一合约多行时取日期最早之后的最后一行。读不到就返回空。"""
    return {s: v[1] for s, v in load_prev_oi_csv_meta(paths).items()}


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
        self.asof: dict[str, str] = {}
        self.available_at: int | None = None
        self.sources: dict[str, int] = {}
        self.loaded_day: str | None = None

    def load(self, roots, day: str, csv_paths=(), alpaca: bool = True, yfinance: bool = True, fetch_pages=None) -> int:
        import time

        got: dict[str, int] = {}
        asof: dict[str, str] = {}
        counts: dict[str, int] = {}
        local_meta = load_prev_oi_csv_meta(csv_paths) if csv_paths else {}
        local = {s: v[1] for s, v in local_meta.items() if not v[0] or str(v[0]) < str(day)}
        counts["csv"] = len(local)
        got.update(local)
        asof.update({s: v[0] for s, v in local_meta.items() if s in local})
        if alpaca:
            remote = load_prev_oi_alpaca(roots, day, fetch_pages)
            counts["alpaca"] = len(remote)
            got = remote | got  # 本地文件优先（测试 / 离线）
            for s in remote:
                asof.setdefault(s, "")
        if yfinance and not got:
            yf_got = load_prev_oi_yfinance(roots)
            counts["yfinance"] = len(yf_got)
            got.update(yf_got)
        with self.lock:
            self.oi, self.asof, self.sources, self.loaded_day = got, asof, counts, day
            self.available_at = time.time_ns()
        return len(got)

    def get(self, symbol: str) -> int | None:
        with self.lock:
            return self.oi.get(symbol)

    def meta(self, symbol: str) -> dict:
        """OI plus as-of / available_at. Never returns same-day unpublished close OI."""
        with self.lock:
            oi = self.oi.get(symbol)
            asof = self.asof.get(symbol) or None
            loaded_day = self.loaded_day
            available_at = self.available_at
        if asof and loaded_day and str(asof) >= str(loaded_day):
            return {"oi": None, "oi_asof": asof, "oi_available_at": available_at, "blocked": "OI_NOT_YET_AVAILABLE"}
        return {"oi": oi, "oi_asof": asof or None, "oi_available_at": available_at, "blocked": None}


# ---------- NBBO 位置连续打分（与实时窗口同一套规则）----------
NBBO_WIDE_SPREAD_PCT = 0.15  # 价差 > 中间价 15% 不判方向
NEAR_ASK_POS = 0.75
NEAR_BID_POS = 0.25
OUTSIDE_POS = 0.5  # 成交价超出盘口半个价差以上：报价多半已经变了，不硬分
# OPRA 官方 stock/options 多腿条件码：k TLAT, n TLET, o TLCT, p TLFT, q TESL, r TASL, s TFSL。
# 普通多腿 f MLET / g MLAT / h MLCT / i MLFT / j MESL / l MASL / m MFSL 和扫单 S 不在其中。
STOCK_TIED_CODES = frozenset({"k", "n", "o", "p", "q", "r", "s"})


def nbbo_score(price, bid, ask) -> dict:
    """nbbo_pos = (price - bid) / (ask - bid)；side_label ∈ Ask / Near Ask / Bid / Near Bid / Mid / ""（不明）。

    - 报价缺失、0/0、ask <= bid → pos None，标签空
    - 价差 > 15% → 保留 pos，标签空（Wide Spread 不硬猜）
    - price >= ask → Ask；0.75 <= pos < 1 → Near Ask；price <= bid → Bid；0 < pos <= 0.25 → Near Bid；其余 Mid
    """
    try:
        p, b, a = float(price), float(bid), float(ask)
    except (TypeError, ValueError):
        return {"nbbo_pos": None, "side_label": "", "spread_pct": None, "wide_spread": False}
    if not (b > 0 and a > 0 and a > b) or p != p:
        return {"nbbo_pos": None, "side_label": "", "spread_pct": None, "wide_spread": False}
    pos = round((p - b) / (a - b), 6)
    pct = (a - b) / ((a + b) / 2)
    out = {"nbbo_pos": round(pos, 4), "side_label": "", "spread_pct": round(pct, 4), "wide_spread": pct > NBBO_WIDE_SPREAD_PCT}
    if out["wide_spread"] or pos < -OUTSIDE_POS or pos > 1 + OUTSIDE_POS:
        return out
    if p >= a:
        out["side_label"] = "Ask"
    elif pos >= NEAR_ASK_POS:
        out["side_label"] = "Near Ask"
    elif p <= b:
        out["side_label"] = "Bid"
    elif pos <= NEAR_BID_POS:
        out["side_label"] = "Near Bid"
    else:
        out["side_label"] = "Mid"
    return out


def split_codes(codes) -> set[str]:
    """条件码可以是列表、集合或逗号分隔字符串；无分隔的字符串按单个字母拆。"""
    if codes is None:
        return set()
    if isinstance(codes, str):
        if "," in codes or " " in codes:
            return {c for c in (x.strip() for x in codes.replace(" ", ",").split(",")) if c}
        return {c for c in codes if c.strip()}
    try:
        return {str(c).strip() for c in codes if str(c).strip()}
    except TypeError:
        return {str(codes)}


def is_stock_contingent(codes=None, *texts) -> bool:
    """带股票的期权单（Stock-Option / Tied-to-Stock / Buy-Write）：条件码属于 stock/options 多腿，或说明文字含 STOCK-TIED。"""
    if split_codes(codes) & STOCK_TIED_CODES:
        return True
    for t in texts:
        if isinstance(t, (list, tuple, set)):
            t = " ".join(str(x) for x in t)
        u = str(t or "").upper()
        if "STOCK-TIED" in u or "STOCK TIED" in u or "STOCK-CONTINGENT" in u or "STOCK/OPTION" in u or "带股" in u:
            return True
    return False
