"""Causal OPRA NBBO ring buffer, snapshot pre-warm parsing, and local sidecar persistence.

Observation only. Never fabricates quotes. A quote is usable only when
quote_ts <= trade_ts. Live snapshots must not be applied to historical replay.
"""
from __future__ import annotations

import json
import os
import threading
from collections import defaultdict, deque
from datetime import date, timedelta
from pathlib import Path

SCHEMA = "sqrc-nbbo-v1"
QUOTE_HISTORY_MAX = 16
QUOTE_HISTORY_NS = 120_000_000_000  # keep ~120s of quotes per contract
PREWARM_DTE_MAX = 60
PREWARM_STRIKE_BAND = 0.15
PREWARM_PAGE_LIMIT = 1000
PREWARM_MAX_PAGES = 2
PREWARM_MAX_REQUESTS = 16
OCIM_QUOTE_AGE_MS = 1500
# REST poll / WS quote slots. Algo Trader Plus allows 1000 OPRA quote symbols
# on the single allowed stream; live_window stays on REST and uses POLL budget.
QUOTE_POLL_BUDGET = 2000
QUOTE_WS_BUDGET = 1000
PER_TICKER_RESERVE = 80
SPX_POLL_CAP = 400
SPX_WS_CAP = 200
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
) -> dict:
    """Near-term OPRA snapshot filters. Omit strike bounds when spot is unknown."""
    start = date.fromisoformat(str(day)[:10])
    params = {
        "feed": "opra",
        "limit": PREWARM_PAGE_LIMIT,
        "expiration_date_gte": start.isoformat(),
        "expiration_date_lte": (start + timedelta(days=int(dte_max))).isoformat(),
    }
    if spot is not None and _finite(spot) and float(spot) > 0:
        mid = float(spot)
        params["strike_price_gte"] = round(mid * (1.0 - float(strike_band)), 4)
        params["strike_price_lte"] = round(mid * (1.0 + float(strike_band)), 4)
    return params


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
    chosen = None
    for item in list(history or ()):
        row = item[0] if isinstance(item, tuple) and item and isinstance(item[0], (list, tuple, dict)) else item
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
    if chosen is None:
        return None
    if max_age_ms is not None:
        age_ms = (int(trade_ns) - int(chosen[2])) / 1_000_000.0
        if age_ms > float(max_age_ms):
            return None
    return chosen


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
) -> list[str]:
    """Fair quote-slot allocation: reserve ATM/active contracts per priority ticker.

    High-volume SPX names cannot consume the whole budget and evict QQQ/SPY/NVDA.
    """
    budget = max(0, int(budget))
    per_ticker = max(1, int(per_ticker))
    spx_cap = max(0, int(spx_cap))
    root_of = dict(root_of or {})
    premium: dict[str, float] = {}
    by_ticker: dict[str, list[str]] = defaultdict(list)
    for part in (traded or {}).values():
        for symbol, money in (part or {}).items():
            premium[str(symbol)] = float(money or 0.0)
    seeds = list(prewarmed or ()) + list(extra or ()) + list(watch or ()) + list(premium)
    seen: set[str] = set()
    ordered: list[str] = []
    for symbol in seeds:
        sym = str(symbol or "")
        if not sym or sym in seen:
            continue
        seen.add(sym)
        ordered.append(sym)
        by_ticker[ticker_of_contract(sym, root_of)].append(sym)

    warm_set = set(prewarmed or ())

    def rank_key(sym: str) -> tuple:
        # Pre-warmed ATM names first, then higher premium.
        warm = 0 if sym in warm_set else 1
        return (warm, -premium.get(sym, 0.0), sym)

    chosen: list[str] = []
    taken: set[str] = set()
    spx_used = 0

    def take(sym: str, *, spx: bool) -> bool:
        nonlocal spx_used
        if not sym or sym in taken or len(chosen) >= budget:
            return False
        if spx and spx_used >= spx_cap:
            return False
        taken.add(sym)
        chosen.append(sym)
        if spx:
            spx_used += 1
        return True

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
    tmp = path.with_name(path.name + ".tmp")
    lines = []
    for row in records:
        payload = dict(row)
        payload["schema"] = SCHEMA
        lines.append(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, path)


def load_records(path: Path) -> dict[str, dict]:
    path = Path(path)
    out: dict[str, dict] = {}
    if not path.is_file():
        return out
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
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
