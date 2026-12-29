"""Causal OPRA NBBO ring buffer, snapshot pre-warm parsing, and local sidecar persistence.

Observation only. Never fabricates quotes. A quote is usable only when
quote_ts <= trade_ts. Live snapshots must not be applied to historical replay.

Alpaca OPRA quote subscription limits (Trading API, docs.alpaca.markets):
- Basic: indicative feed, 200 websocket quote symbols, 200 REST calls/min.
- Algo Trader Plus: OPRA feed, 1000 websocket quote symbols, 10_000 REST calls/min.
- Option quote wildcard ``*`` is rejected (error 413). Trades may subscribe ``*``.
- SQRC看盘 (8765) stays on REST so the single OPRA stream remains available to
  the cloud recorder. Cloud recorder quote slots use QUOTE_WS_BUDGET=1000.
"""
from __future__ import annotations

import json
import os
import threading
from collections import defaultdict, deque
from datetime import date, timedelta
from pathlib import Path

SCHEMA = "sqrc-nbbo-v1"
QUOTE_STREAM_SCHEMA = "sqrc-nbbo-quote-v1"
# REST option-trade discovery on 8765 is often 20–45s late. A 16-slot ring at
# 1 Hz polling dropped the pre-trade quote before the print arrived.
QUOTE_HISTORY_MAX = 128
QUOTE_HISTORY_NS = 120_000_000_000  # keep ~120s of quotes per contract
COVERAGE_ALERT_PCT = 90.0
SNAPSHOT_QUOTE_SOURCE = "snapshot"
# Near-term prewarm window only. Dynamic on-demand subscription is never
# hard-capped by DTE or strike: a live trade / big order on a LEAPS or
# deep ITM/OTM contract must still be eligible for a quote slot.
PREWARM_DTE_MAX = 60
PREWARM_STRIKE_BAND = 0.15
PREWARM_STRIKE_BAND_WIDE = 0.30
PREWARM_LEAPS_DTE_MIN = 61
PREWARM_LEAPS_DTE_MAX = 800
PREWARM_PAGE_LIMIT = 1000
PREWARM_MAX_PAGES = 2
PREWARM_MAX_REQUESTS = 32
OCIM_QUOTE_AGE_MS = 1500
# REST poll / WS quote slots. Algo Trader Plus allows 1000 OPRA quote symbols
# on the single allowed stream; live_window stays on REST and uses POLL budget.
QUOTE_POLL_BUDGET = 2000
QUOTE_WS_BUDGET = 1000
PER_TICKER_RESERVE = 80
SPX_POLL_CAP = 400
SPX_WS_CAP = 200
# Dedicated slices inside QUOTE_WS_BUDGET. Hot/big-order names may grow past
# the slice by evicting idle prewarmed contracts (LRU).
HOT_QUOTE_RESERVE = 250
LEAPS_QUOTE_RESERVE = 150
PRIORITY_TICKERS = (
    "QQQ", "SPY", "IWM", "TSLA", "SPCX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH", "SPX",
)
INDEX_TICKERS = frozenset({"SPX", "SPXW", "NDX", "NDXP", "VIX", "VIXW"})


def default_nbbo_dir(root: str | Path | None = None) -> Path:
    env = os.environ.get("LIVE_WINDOW_NBBO_DIR", "").strip()
    if env:
        return Path(env)
    base = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    return base / "data" / "live_window" / "nbbo"


def sidecar_path(day: str, root: str | Path | None = None) -> Path:
    return default_nbbo_dir(root) / f"{str(day)[:10]}.jsonl"


def trade_key(symbol: str, ns: int, price: float, size: float) -> str:
    return f"{symbol}|{int(ns)}|{float(price):.8f}|{int(size)}"


def _finite(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def parse_quote_ns(value) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return None if value != value else int(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        import pandas as pd

        ts = pd.Timestamp(text)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return int(ts.as_unit("ns").value)
    except Exception:
        return None


def parse_latest_quote(raw) -> dict | None:
    """Parse Alpaca latestQuote / quote dict. Missing bp/ap/t is skipped, never filled in."""
    if not isinstance(raw, dict):
        return None
    bid = _finite(raw.get("bp", raw.get("bid")))
    ask = _finite(raw.get("ap", raw.get("ask")))
    q_ns = parse_quote_ns(raw.get("t", raw.get("quote_ts", raw.get("quote_ts_ns"))))
    if bid is None or ask is None or q_ns is None:
        return None
    if bid <= 0 or ask <= 0:
        return None
    bid_size = _finite(raw.get("bs", raw.get("bid_size")))
    ask_size = _finite(raw.get("as", raw.get("ask_size")))
    return {
        "bid": bid,
        "ask": ask,
        "quote_ts": int(q_ns),
        "bid_size": None if bid_size is None else int(bid_size),
        "ask_size": None if ask_size is None else int(ask_size),
    }


def parse_snapshot_pit(snap: dict | None, *, spot: float | None = None) -> dict:
    """Point-in-time IV / Greeks / underlying from an OPRA snapshot. Missing stays null."""
    snap = snap if isinstance(snap, dict) else {}
    greeks = snap.get("greeks") if isinstance(snap.get("greeks"), dict) else {}
    iv = _finite(snap.get("impliedVolatility", snap.get("implied_volatility", snap.get("iv"))))
    delta = _finite(greeks.get("delta", snap.get("delta")))
    gamma = _finite(greeks.get("gamma", snap.get("gamma")))
    vega = _finite(greeks.get("vega", snap.get("vega")))
    theta = _finite(greeks.get("theta", snap.get("theta")))
    rho = _finite(greeks.get("rho", snap.get("rho")))
    under = snap.get("underlying") if isinstance(snap.get("underlying"), dict) else {}
    under_px = _finite(
        snap.get(
            "underlyingPrice",
            snap.get(
                "underlying_price",
                under.get("price", under.get("p", (under.get("latestTrade") or {}).get("p") if isinstance(under.get("latestTrade"), dict) else None)),
            ),
        )
    )
    if under_px is None:
        under_px = _finite(spot)
    quote = parse_latest_quote(snap.get("latestQuote") or snap.get("latest_quote") or {})
    asof = quote["quote_ts"] if quote else parse_quote_ns(snap.get("t") or snap.get("asof"))
    flags = []
    if iv is None:
        flags.append("IV_UNAVAILABLE")
    if None in (delta, gamma, vega, theta):
        flags.append("GREEKS_UNAVAILABLE")
    if under_px is None:
        flags.append("UNDERLYING_PRICE_UNAVAILABLE")
    return {
        "iv": iv,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
        "underlying_price": under_px,
        "greeks_asof": asof,
        "data_quality": flags,
    }


def parse_snapshot_quotes(snapshots: dict | None) -> list[tuple[str, dict]]:
    """Extract valid latestQuote rows from an OPRA snapshots payload."""
    out: list[tuple[str, dict]] = []
    for symbol, snap in (snapshots or {}).items():
        if not symbol or not isinstance(snap, dict):
            continue
        parsed = parse_latest_quote(snap.get("latestQuote") or snap.get("latest_quote") or {})
        if parsed:
            parsed = dict(parsed)
            parsed.update(parse_snapshot_pit(snap))
            out.append((str(symbol), parsed))
    return out


def snapshot_params(
    day: str,
    spot: float | None,
    *,
    dte_max: int = PREWARM_DTE_MAX,
    strike_band: float = PREWARM_STRIKE_BAND,
    dte_min: int = 0,
) -> dict:
    """Near-term OPRA snapshot filters. Omit strike bounds when spot is unknown.

    These bounds apply only to chain prewarm. They must not be used to reject a
    live trade / big-order contract from dynamic quote subscription.
    """
    start = date.fromisoformat(str(day)[:10])
    lo = start + timedelta(days=max(0, int(dte_min)))
    hi = start + timedelta(days=int(dte_max))
    if hi < lo:
        hi = lo
    params = {
        "feed": "opra",
        "limit": PREWARM_PAGE_LIMIT,
        "expiration_date_gte": lo.isoformat(),
        "expiration_date_lte": hi.isoformat(),
    }
    if spot is not None and _finite(spot) and float(spot) > 0:
        mid = float(spot)
        params["strike_price_gte"] = round(mid * (1.0 - float(strike_band)), 4)
        params["strike_price_lte"] = round(mid * (1.0 + float(strike_band)), 4)
    return params


def snapshot_params_leaps(day: str, spot: float | None) -> dict:
    """Quarterly/monthly LEAPS + ±30% strike band for core watchlist prewarm."""
    return snapshot_params(
        day,
        spot,
        dte_min=PREWARM_LEAPS_DTE_MIN,
        dte_max=PREWARM_LEAPS_DTE_MAX,
        strike_band=PREWARM_STRIKE_BAND_WIDE,
    )


def parse_occ_contract(symbol: str) -> dict | None:
    """Parse a standard OCC option symbol. Nonstandard / adjusted roots stay None."""
    text = str(symbol or "")
    i = 0
    while i < len(text) and text[i].isalpha():
        i += 1
    rest = text[i:]
    if len(rest) < 15 or rest[6] not in {"C", "P"}:
        return None
    try:
        expiry = date(2000 + int(rest[0:2]), int(rest[2:4]), int(rest[4:6]))
        strike = int(rest[7:15]) / 1000.0
    except ValueError:
        return None
    return {"root": text[:i], "expiry": expiry, "right": rest[6], "strike": strike, "symbol": text}


def contract_dte(symbol: str, day: str | date | None) -> int | None:
    parsed = parse_occ_contract(symbol)
    if not parsed or day is None:
        return None
    asof = day if isinstance(day, date) else date.fromisoformat(str(day)[:10])
    return (parsed["expiry"] - asof).days


def contract_strike_distance(symbol: str, spot: float | None) -> float | None:
    parsed = parse_occ_contract(symbol)
    px = _finite(spot)
    if not parsed or px is None or px <= 0:
        return None
    return abs(parsed["strike"] / float(px) - 1.0)


def is_leaps_or_wide_contract(
    symbol: str,
    day: str | date | None,
    spot: float | None = None,
    *,
    dte_max: int = PREWARM_DTE_MAX,
    strike_band: float = PREWARM_STRIKE_BAND,
) -> bool:
    """True when a contract sits outside the near-term ±15% / 60-DTE prewarm box."""
    dte = contract_dte(symbol, day)
    dist = contract_strike_distance(symbol, spot)
    if dte is not None and dte > int(dte_max):
        return True
    if dist is not None and dist > float(strike_band) + 1e-12:
        return True
    return False


def allow_dynamic_quote_contract(symbol: str) -> bool:
    """Any parseable OCC contract may be subscribed on demand after a live print."""
    return parse_occ_contract(symbol) is not None


class QuoteLru:
    """Track last quote/trade time so idle prewarmed contracts yield to live prints."""

    def __init__(self):
        self.last_seen: dict[str, int] = {}
        self.last_trade: dict[str, int] = {}

    def touch(self, symbol: str, ts: int | None = None, *, traded: bool = False) -> None:
        if not symbol:
            return
        now = int(ts if ts is not None else 0)
        prev = self.last_seen.get(symbol, -1)
        if now >= prev:
            self.last_seen[str(symbol)] = now
        if traded:
            prev_t = self.last_trade.get(symbol, -1)
            if now >= prev_t:
                self.last_trade[str(symbol)] = now

    def hot_symbols(self) -> list[str]:
        return sorted(self.last_trade, key=lambda s: (-self.last_trade[s], s))

    def idle_prewarmed(self, prewarmed, hot: set[str] | None = None) -> list[str]:
        hot = set(hot or ()) | set(self.last_trade)
        idle = [str(s) for s in (prewarmed or ()) if s and str(s) not in hot]
        idle.sort(key=lambda s: (self.last_seen.get(s, -1), s))
        return idle


class CausalQuoteBook:
    """Per-contract bounded quote history ordered by quote_ts."""

    def __init__(self, maxlen: int = QUOTE_HISTORY_MAX, keep_ns: int = QUOTE_HISTORY_NS):
        self.maxlen = int(maxlen)
        self.keep_ns = int(keep_ns)
        self._rows: dict[str, deque] = defaultdict(lambda: deque(maxlen=self.maxlen))
        self._lock = threading.RLock()

    def ingest(self, symbol: str, quote: dict, recorded_ns: int | None = None) -> bool:
        parsed = quote if "quote_ts" in quote and "bid" in quote else parse_latest_quote(quote)
        if not parsed or not symbol:
            return False
        q_ns = int(parsed["quote_ts"])
        pit = {
            "iv": parsed.get("iv"),
            "delta": parsed.get("delta"),
            "gamma": parsed.get("gamma"),
            "vega": parsed.get("vega"),
            "theta": parsed.get("theta"),
            "underlying_price": parsed.get("underlying_price"),
            "greeks_asof": parsed.get("greeks_asof", q_ns),
        }
        row = (
            [float(parsed["bid"]), float(parsed["ask"]), q_ns],
            int(recorded_ns if recorded_ns is not None else q_ns),
            parsed.get("bid_size"),
            parsed.get("ask_size"),
            pit,
        )
        with self._lock:
            buf = self._rows[str(symbol)]
            if buf and buf[-1][0][2] == q_ns and buf[-1][0][0] == row[0][0] and buf[-1][0][1] == row[0][1]:
                return False
            buf.append(row)
            cutoff = q_ns - self.keep_ns
            while buf and buf[0][0][2] < cutoff:
                buf.popleft()
        return True

    def ingest_legacy(self, symbol: str, packed, recorded_ns: int | None = None) -> bool:
        if isinstance(packed, dict):
            return self.ingest(symbol, packed, recorded_ns)
        if not packed:
            return False
        bid = packed[0] if len(packed) > 0 else None
        ask = packed[1] if len(packed) > 1 else None
        q_ns = packed[2] if len(packed) > 2 else None
        return self.ingest(
            symbol,
            {"bid": bid, "ask": ask, "quote_ts": q_ns, "bid_size": packed[3] if len(packed) > 3 else None,
             "ask_size": packed[4] if len(packed) > 4 else None},
            recorded_ns,
        )

    def history(self, symbol: str) -> list[tuple]:
        with self._lock:
            return list(self._rows.get(str(symbol), ()))

    def lookup(
        self,
        symbol: str,
        trade_ns: int,
        *,
        max_age_ms: float | None = OCIM_QUOTE_AGE_MS,
    ) -> list | None:
        """Latest quote with quote_ts <= trade_ts. Future quotes are ignored."""
        chosen = None
        with self._lock:
            rows = list(self._rows.get(str(symbol), ()))
        for item in rows:
            packed = item[0]
            q_ns = packed[2] if len(packed) > 2 else None
            if q_ns is None or int(q_ns) > int(trade_ns):
                continue
            if chosen is None or int(q_ns) >= int(chosen[2]):
                bid_size = item[2] if len(item) > 2 else None
                ask_size = item[3] if len(item) > 3 else None
                chosen = [packed[0], packed[1], int(q_ns), bid_size, ask_size]
        if chosen is None:
            return None
        if max_age_ms is not None:
            age_ms = (int(trade_ns) - int(chosen[2])) / 1_000_000.0
            if age_ms > float(max_age_ms):
                return None
        return chosen[:3]

    def lookup_pit(self, symbol: str, trade_ns: int) -> dict | None:
        """PIT IV/Greeks from the latest snapshot with quote_ts <= trade_ts. Never uses a later snapshot."""
        chosen = None
        chosen_ns = None
        with self._lock:
            rows = list(self._rows.get(str(symbol), ()))
        for item in rows:
            packed = item[0]
            q_ns = packed[2] if len(packed) > 2 else None
            if q_ns is None or int(q_ns) > int(trade_ns):
                continue
            pit = item[4] if len(item) > 4 and isinstance(item[4], dict) else {}
            asof = pit.get("greeks_asof", q_ns)
            if asof is not None and int(asof) > int(trade_ns):
                continue
            if chosen is None or int(q_ns) >= int(chosen_ns or 0):
                chosen, chosen_ns = dict(pit), int(q_ns)
        return chosen


def lookup_causal_quote(
    history,
    trade_ns: int,
    *,
    max_age_ms: float | None = OCIM_QUOTE_AGE_MS,
) -> list | None:
    """Scan a Tape.quotes deque of (quote_row, recorded_ns) for the causal NBBO."""
    chosen, _recv = lookup_causal_quote_with_recv(history, trade_ns, max_age_ms=max_age_ms)
    return chosen


def lookup_causal_quote_with_recv(
    history,
    trade_ns: int,
    *,
    max_age_ms: float | None = OCIM_QUOTE_AGE_MS,
) -> tuple[list | None, int | None]:
    """Same causal scan as lookup_causal_quote, plus the local receive timestamp.

    recorded_ns is Nautilus-style ts_init / Cryptofeed receipt_timestamp: when
    this process stored the quote. It is never used as the causal gate;
    quote_ts <= trade_ts remains the only match rule.
    """
    chosen = None
    chosen_recv = None
    for item in list(history or ()):
        recorded_ns = None
        row = item
        if isinstance(item, tuple) and item and isinstance(item[0], (list, tuple, dict)):
            row = item[0]
            if len(item) > 1 and item[1] is not None:
                try:
                    recorded_ns = int(item[1])
                except (TypeError, ValueError):
                    recorded_ns = None
        if isinstance(row, dict):
            parsed = parse_latest_quote(row)
            if not parsed:
                continue
            bid, ask, q_ns = parsed["bid"], parsed["ask"], parsed["quote_ts"]
        else:
            if not row:
                continue
            bid = row[0] if len(row) > 0 else None
            ask = row[1] if len(row) > 1 else None
            q_ns = parse_quote_ns(row[2]) if len(row) > 2 else None
        if bid is None or ask is None or q_ns is None:
            continue
        if int(q_ns) > int(trade_ns):
            continue
        if chosen is None or int(q_ns) >= int(chosen[2]):
            chosen = [float(bid), float(ask), int(q_ns)]
            chosen_recv = recorded_ns
    if chosen is None:
        return None, None
    if max_age_ms is not None:
        age_ms = (int(trade_ns) - int(chosen[2])) / 1_000_000.0
        if age_ms > float(max_age_ms):
            return None, None
    return chosen, chosen_recv


def append_quote_history(store: dict, symbol: str, packed: list, recorded_ns: int, maxlen: int = QUOTE_HISTORY_MAX) -> None:
    """Append onto Tape.quotes while keeping a bounded causal history."""
    buf = store.get(symbol)
    if buf is None or getattr(buf, "maxlen", None) != maxlen:
        old = list(buf or ())
        buf = deque(old[-maxlen:], maxlen=maxlen)
        store[symbol] = buf
    q_ns = packed[2] if packed and len(packed) > 2 else None
    if buf and q_ns is not None:
        last = buf[-1][0]
        if last and len(last) > 2 and last[2] == q_ns and last[0] == packed[0] and last[1] == packed[1]:
            return
    buf.append((list(packed[:3]), int(recorded_ns)))
    if q_ns is not None:
        cutoff = int(q_ns) - QUOTE_HISTORY_NS
        while buf and buf[0][0] and len(buf[0][0]) > 2 and buf[0][0][2] is not None and int(buf[0][0][2]) < cutoff:
            buf.popleft()


def occ_root(symbol: str) -> str:
    i = 0
    text = str(symbol or "")
    while i < len(text) and text[i].isalpha():
        i += 1
    return text[:i]


def ticker_of_contract(symbol: str, root_of: dict[str, str] | None = None) -> str:
    root = occ_root(symbol)
    if root_of and root in root_of:
        return str(root_of[root])
    if root == "SPXW":
        return "SPX"
    if root == "NDXP":
        return "NDX"
    return root


def is_index_ticker(ticker: str) -> bool:
    return str(ticker or "").upper() in INDEX_TICKERS or str(ticker or "").upper() == "SPX"


def prewarm_root_order(names: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Warm priority equities/ETFs before SPX so index chains cannot starve them."""
    equity, index = [], []
    for root, ticker in names:
        (index if is_index_ticker(ticker) or is_index_ticker(root) else equity).append((root, ticker))
    rank = {t: i for i, t in enumerate(PRIORITY_TICKERS)}
    equity.sort(key=lambda item: (rank.get(item[1], 99), item[0]))
    index.sort(key=lambda item: (rank.get(item[1], 99), item[0]))
    return equity + index


def _reserve_slice(budget: int, reserved: int | None, default: int) -> int:
    budget = max(0, int(budget))
    if reserved is None:
        reserved = default if budget >= QUOTE_WS_BUDGET else max(1, budget // 4)
    return max(0, min(int(reserved), budget))


def select_quote_contracts(
    traded: dict[str, dict[str, float]] | None,
    extra: list[str] | None = None,
    watch: set[str] | list[str] | None = None,
    prewarmed: list[str] | set[str] | None = None,
    root_of: dict[str, str] | None = None,
    *,
    budget: int = QUOTE_POLL_BUDGET,
    per_ticker: int = PER_TICKER_RESERVE,
    spx_cap: int = SPX_POLL_CAP,
    priority: tuple[str, ...] = PRIORITY_TICKERS,
    hot: list[str] | set[str] | None = None,
    leaps: list[str] | set[str] | None = None,
    last_seen: dict[str, int] | None = None,
    last_trade: dict[str, int] | None = None,
    hot_reserve: int | None = None,
    leaps_reserve: int | None = None,
    day: str | None = None,
    spots: dict[str, float] | None = None,
) -> list[str]:
    """Fair quote-slot allocation inside one OPRA quote budget.

    Dynamic hot / big-order contracts (including DTE>60 and strike>±15%) are
    reserved first. Idle untraded prewarmed names are the LRU eviction victims.
    A second slice keeps quarterly/monthly LEAPS and ±30% strikes warm next to
    near-term contracts. High-volume SPX names still cannot starve QQQ/SPY/NVDA.
    """
    budget = max(0, int(budget))
    per_ticker = max(1, int(per_ticker))
    spx_cap = max(0, int(spx_cap))
    root_of = dict(root_of or {})
    last_seen = dict(last_seen or {})
    last_trade = dict(last_trade or {})
    spots = dict(spots or {})
    hot_n = _reserve_slice(budget, hot_reserve, HOT_QUOTE_RESERVE)  # floor; live prints may take more of the budget
    leaps_n = _reserve_slice(budget, leaps_reserve, LEAPS_QUOTE_RESERVE)
    _ = hot_n
    premium: dict[str, float] = {}
    by_ticker: dict[str, list[str]] = defaultdict(list)
    for part in (traded or {}).values():
        for symbol, money in (part or {}).items():
            premium[str(symbol)] = float(money or 0.0)

    def _uniq(items) -> list[str]:
        out, seen_local = [], set()
        for symbol in items or ():
            sym = str(symbol or "")
            if not sym or sym in seen_local:
                continue
            seen_local.add(sym)
            out.append(sym)
        return out

    hot_list = _uniq(list(hot or ()) + list(extra or ()) + list(watch or ()))
    hot_set = set(hot_list)
    warm_set = set(str(s) for s in (prewarmed or ()) if s)
    leaps_list = _uniq(list(leaps or ()))
    if not leaps_list:
        for sym in list(warm_set) + list(premium):
            ticker = ticker_of_contract(sym, root_of)
            if is_leaps_or_wide_contract(sym, day, spots.get(ticker)):
                leaps_list.append(sym)
        leaps_list = _uniq(leaps_list)

    seeds = hot_list + leaps_list + list(prewarmed or ()) + list(premium)
    seen: set[str] = set()
    ordered: list[str] = []
    for symbol in seeds:
        sym = str(symbol or "")
        if not sym or sym in seen:
            continue
        seen.add(sym)
        ordered.append(sym)
        by_ticker[ticker_of_contract(sym, root_of)].append(sym)

    def recency(sym: str) -> tuple:
        traded_at = int(last_trade.get(sym, last_seen.get(sym, -1)))
        return (-traded_at, -premium.get(sym, 0.0), sym)

    def rank_key(sym: str) -> tuple:
        # Hot prints first, then pre-warmed names. Near expiry and strikes
        # near spot beat far LEAPS / wide wings when slots are scarce.
        hot_rank = 0 if sym in hot_set else 1
        warm = 0 if sym in warm_set else 1
        idle = 1 if (sym in warm_set and sym not in hot_set and sym not in last_trade) else 0
        dte = contract_dte(sym, day)
        ticker = ticker_of_contract(sym, root_of)
        dist = contract_strike_distance(sym, spots.get(ticker))
        dte_key = 9999 if dte is None else max(0, int(dte))
        dist_key = 9.0 if dist is None else float(dist)
        seen_at = int(last_trade.get(sym, last_seen.get(sym, -1)))
        # Newer activity first, then near expiry / near spot. Premium is last.
        return (hot_rank, warm, idle, -seen_at, dte_key, dist_key, -premium.get(sym, 0.0), recency(sym), sym)

    chosen: list[str] = []
    taken: set[str] = set()
    spx_used = 0

    def take(sym: str, *, spx: bool, ignore_spx_cap: bool = False) -> bool:
        nonlocal spx_used
        if not sym or sym in taken or len(chosen) >= budget:
            return False
        if spx and not ignore_spx_cap and spx_used >= spx_cap:
            return False
        taken.add(sym)
        chosen.append(sym)
        if spx:
            spx_used += 1
        return True

    # (a) Dynamic hot / big-order contracts first, including LEAPS and deep ITM/OTM.
    # Idle untraded prewarm is added later, so it is the LRU eviction victim.
    for sym in sorted(hot_list, key=recency):
        ticker = ticker_of_contract(sym, root_of)
        take(sym, spx=(ticker == "SPX"), ignore_spx_cap=True)
        if len(chosen) >= budget:
            return chosen

    # (b) LEAPS / ±30% slice for core names, kept alongside near-term contracts.
    leaps_taken = 0
    leaps_cap = min(max(leaps_n, 0), max(0, budget - len(chosen)))
    for ticker in list(priority) + sorted({ticker_of_contract(s, root_of) for s in leaps_list}):
        names = [s for s in leaps_list if ticker_of_contract(s, root_of) == ticker and s not in taken]
        names.sort(key=rank_key)
        for sym in names:
            if leaps_taken >= leaps_cap or len(chosen) >= budget:
                break
            if take(sym, spx=(ticker == "SPX")):
                leaps_taken += 1
        if leaps_taken >= leaps_cap or len(chosen) >= budget:
            break

    for ticker in priority:
        names = sorted(by_ticker.get(ticker, ()), key=rank_key)
        cap = spx_cap if ticker == "SPX" else per_ticker
        got = 0
        for sym in names:
            if got >= cap:
                break
            if take(sym, spx=(ticker == "SPX")):
                got += 1

    leftovers = sorted((s for s in ordered if s not in taken), key=rank_key)
    for sym in leftovers:
        ticker = ticker_of_contract(sym, root_of)
        take(sym, spx=(ticker == "SPX"))
        if len(chosen) >= budget:
            break
    return chosen


def persist_records(path: Path, records: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payloads = []
    for row in records:
        payload = dict(row)
        payload["schema"] = SCHEMA
        payloads.append(payload)
    day = path.name[:10]
    try:
        from quant_lab.live_record_io import write_day_records, zstd_available
        if zstd_available() and len(day) == 10 and day[4] == "-":
            write_day_records(path.parent, day, payloads)
            return
    except Exception:
        pass
    tmp = path.with_name(path.name + ".tmp")
    lines = [json.dumps(payload, ensure_ascii=False, separators=(",", ":")) for payload in payloads]
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, path)


def load_records(path: Path) -> dict[str, dict]:
    path = Path(path)
    out: dict[str, dict] = {}
    rows: list[dict] = []
    try:
        from quant_lab.live_record_io import load_sidecar
        rows = load_sidecar(path)
    except Exception:
        rows = []
        if path.is_file():
            try:
                text = path.read_text(encoding="utf-8")
            except Exception:
                text = ""
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    for row in rows:
        if not isinstance(row, dict):
            continue
        symbol, ns, price, size = row.get("symbol"), row.get("ns"), row.get("price"), row.get("size")
        if not symbol or ns is None or price is None or size is None:
            continue
        out[trade_key(str(symbol), int(ns), float(price), float(size))] = row
    return out


def record_from_row(row: dict, order: dict | None = None) -> dict | None:
    q = row.get("q") or [None, None, None]
    bid = q[0] if isinstance(q, (list, tuple)) and len(q) > 0 else row.get("bid")
    ask = q[1] if isinstance(q, (list, tuple)) and len(q) > 1 else row.get("ask")
    q_ns = q[2] if isinstance(q, (list, tuple)) and len(q) > 2 else row.get("quote_ts")
    if bid is None or ask is None or q_ns is None:
        return None
    if int(q_ns) > int(row["ns"]):
        return None
    order = order or {}
    return {
        "schema": SCHEMA,
        "day": row.get("day"),
        "symbol": row["symbol"],
        "ns": int(row["ns"]),
        "price": float(row["price"]),
        "size": float(row["size"]),
        "bid": float(bid),
        "ask": float(ask),
        "quote_ts": int(q_ns),
        "bid_size": row.get("bid_size"),
        "ask_size": row.get("ask_size"),
        "underlying_price": row.get("underlying_price"),
        "iv": row.get("iv"),
        "delta": row.get("delta"),
        "gamma": row.get("gamma"),
        "vega": row.get("vega"),
        "theta": row.get("theta"),
        "ocim_direction": order.get("ocim_direction") or row.get("ocim_direction") or "",
        "ocim_tier": order.get("ocim_tier") or row.get("ocim_tier") or "",
        "ocim_strategy": order.get("ocim_structure") or order.get("ocim_strategy") or row.get("ocim_strategy") or "",
        "ocim_reason_codes": order.get("ocim_reason") or row.get("ocim_reason_codes") or "",
        "ocim_group_id": order.get("ocim_group_id") or row.get("ocim_group_id") or "",
    }


class LatestQuoteCache:
    """Compact per-contract latest NBBO. Raw quote history belongs on disk."""

    def __init__(self):
        self._latest: dict[str, dict] = {}
        self._lock = threading.RLock()

    def update(self, symbol: str, quote: dict, recorded_ns: int | None = None) -> bool:
        parsed = quote if isinstance(quote, dict) and "quote_ts" in quote and "bid" in quote else parse_latest_quote(quote)
        if not parsed or not symbol:
            return False
        row = {
            "bid": float(parsed["bid"]),
            "ask": float(parsed["ask"]),
            "quote_ts": int(parsed["quote_ts"]),
            "bid_size": parsed.get("bid_size"),
            "ask_size": parsed.get("ask_size"),
            "received_at": None if recorded_ns is None else int(recorded_ns),
        }
        with self._lock:
            prev = self._latest.get(str(symbol))
            if prev and int(prev["quote_ts"]) > int(row["quote_ts"]):
                return False
            self._latest[str(symbol)] = row
        return True

    def get(self, symbol: str) -> dict | None:
        with self._lock:
            row = self._latest.get(str(symbol))
            return dict(row) if row else None

    def __len__(self) -> int:
        with self._lock:
            return len(self._latest)


def quote_stream_record(
    symbol: str,
    bid,
    ask,
    quote_ts,
    *,
    bid_size=None,
    ask_size=None,
    received_at=None,
    source: str = "live",
) -> dict | None:
    parsed = parse_latest_quote({"bid": bid, "ask": ask, "quote_ts": quote_ts, "bid_size": bid_size, "ask_size": ask_size})
    if not symbol or not parsed:
        return None
    return {
        "schema": QUOTE_STREAM_SCHEMA,
        "kind": "quote",
        "symbol": str(symbol),
        "bid": parsed["bid"],
        "ask": parsed["ask"],
        "quote_ts": parsed["quote_ts"],
        "bid_size": parsed.get("bid_size"),
        "ask_size": parsed.get("ask_size"),
        "received_at": None if received_at is None else int(received_at),
        "quote_source": source,
    }


def quote_stream_unchanged(prev: dict | None, row: dict | None) -> bool:
    if not prev or not row:
        return False
    return (
        prev.get("symbol") == row.get("symbol")
        and prev.get("quote_ts") == row.get("quote_ts")
        and prev.get("bid") == row.get("bid")
        and prev.get("ask") == row.get("ask")
        and prev.get("bid_size") == row.get("bid_size")
        and prev.get("ask_size") == row.get("ask_size")
    )


def quote_stream_paths(directory: str | Path, day: str) -> list[Path]:
    folder = Path(directory)
    day = str(day)[:10]
    if not folder.is_dir():
        return []
    names = (
        f"{day}.quotes.jsonl",
        f"{day}.quotes.live.jsonl",
        f"{day}.quotes.jsonl.zst",
    )
    found = [folder / name for name in names if (folder / name).is_file()]
    found.extend(sorted(folder.glob(f"{day}.quotes.part*.jsonl*")))
    return found


def append_quote_stream(directory: str | Path, day: str, records: list[dict]) -> int:
    """Append raw quote events. Never rewrites the trade-matched NBBO sidecar."""
    rows = [row for row in records or () if isinstance(row, dict) and row.get("kind") == "quote"]
    if not rows:
        return 0
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    day = str(day)[:10]
    try:
        from quant_lab.live_record_io import zstd_available
        use_zst = zstd_available()
    except Exception:
        use_zst = False
    payload = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    if use_zst:
        import zstandard
        path = folder / f"{day}.quotes.jsonl.zst"
        blob = zstandard.ZstdCompressor(level=3).compress(payload.encode("utf-8"))
        with path.open("ab") as fh:
            fh.write(blob)
            fh.flush()
            os.fsync(fh.fileno())
    else:
        path = folder / f"{day}.quotes.live.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
    return len(rows)


def load_quote_stream(directory: str | Path, day: str) -> list[dict]:
    rows: list[dict] = []
    try:
        from quant_lab.live_record_io import load_path
    except Exception:
        load_path = None
    for path in quote_stream_paths(directory, day):
        if load_path is not None:
            rows.extend(load_path(path))
            continue
        if path.suffix == ".zst":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return [row for row in rows if isinstance(row, dict) and row.get("kind") == "quote"]


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (float(ordered[mid - 1]) + float(ordered[mid])) / 2.0


def _is_single_leg_large(rec: dict) -> bool:
    flags = rec.get("condition_flags") if isinstance(rec.get("condition_flags"), dict) else {}
    if flags.get("multi_leg") or flags.get("stock_tied"):
        return False
    if rec.get("below_display_threshold"):
        return False
    premium = rec.get("premium")
    if premium is None:
        try:
            premium = float(rec.get("price") or 0) * float(rec.get("size") or 0) * 100
        except (TypeError, ValueError):
            premium = 0.0
    display_min = rec.get("display_min")
    try:
        floor = float(display_min) if display_min is not None else 200_000.0
    except (TypeError, ValueError):
        floor = 200_000.0
    return float(premium or 0) >= floor


def _causal_usable(rec: dict) -> bool:
    if rec.get("quote_quality") == "CAUSAL_OK":
        return True
    bid, ask, q_ns, t_ns = rec.get("bid"), rec.get("ask"), rec.get("quote_ts"), rec.get("execution_ts", rec.get("ns"))
    if bid is None or ask is None or q_ns is None or t_ns is None:
        return False
    try:
        if int(q_ns) > int(t_ns) or float(bid) <= 0 or float(ask) <= 0:
            return False
        age = (int(t_ns) - int(q_ns)) / 1_000_000.0
        return age <= float(OCIM_QUOTE_AGE_MS)
    except (TypeError, ValueError):
        return False


def large_trade_quote_coverage(records, *, alert_pct: float = COVERAGE_ALERT_PCT) -> dict:
    """Daily / ticker coverage of single-leg large orders with a causal NBBO."""
    rows = [rec for rec in (records or ()) if isinstance(rec, dict) and _is_single_leg_large(rec)]
    by_ticker: dict[str, list[dict]] = defaultdict(list)
    for rec in rows:
        ticker = str(rec.get("underlying") or rec.get("ticker") or occ_root(str(rec.get("symbol") or "")) or "?")
        by_ticker[ticker].append(rec)

    def _pack(items: list[dict]) -> dict:
        n = len(items)
        causal = [rec for rec in items if _causal_usable(rec)]
        ages = []
        for rec in causal:
            age = rec.get("quote_age_ms")
            if age is None and rec.get("quote_ts") is not None and rec.get("execution_ts", rec.get("ns")) is not None:
                try:
                    age = (int(rec.get("execution_ts", rec.get("ns"))) - int(rec["quote_ts"])) / 1_000_000.0
                except (TypeError, ValueError):
                    age = None
            if age is not None:
                ages.append(float(age))
        pct = None if n == 0 else round(100.0 * len(causal) / n, 2)
        return {
            "n_large": n,
            "n_causal": len(causal),
            "pct_causal": pct,
            "median_quote_age_ms": None if not ages else round(_median(ages), 3),
            "alert": bool(n and pct is not None and pct < float(alert_pct)),
        }

    daily = _pack(rows)
    tickers = {ticker: _pack(items) for ticker, items in sorted(by_ticker.items())}
    daily["tickers"] = tickers
    daily["alert_pct"] = float(alert_pct)
    daily["production_weight"] = 0.0
    return daily
