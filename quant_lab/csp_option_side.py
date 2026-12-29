"""SQRC-OIE O01 shadow: single-leg option direction on one csp graph.

Replay and live streaming share the same classify node. Classification is
imported from the existing live path (`Tape.classify_single_leg`,
`option_aggressor`, causal `quote_ts <= execution_ts`). Unresolvable stays
`unk` / `?`. Observation only; PRODUCTION_WEIGHT stays 0.0.

Shadow only: writes `data/live_window/shadow_csp/<day>.jsonl`. Does not
change live_window `/data`, recorder outputs, alerts, or archives.
Off unless `--enable` or `SQRC_CSP_SHADOW=1`.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from quant_lab import live_nbbo as nbbo
from quant_lab import option_sides as sides
from quant_lab.live_flow_view import option_aggressor
from quant_lab.live_tape import PRIOR_QUOTE_MAX_MS, Tape, rest_snapshot_quote_ready
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT, QUOTE_AGE_MS
from quant_lab.ocim_v3.quotes import gate_quote
from quant_lab.ocim_v3.recording import (
    load_jsonl,
    parse_condition_flags,
    parse_contract,
    sidecar_path as ocim01_sidecar_path,
)

assert PRODUCTION_WEIGHT == 0.0

ROOT = Path(__file__).resolve().parents[1]
SHADOW_SCHEMA = "sqrc-csp-shadow-side-v1"
ENABLE_ENV = "SQRC_CSP_SHADOW"
DEFAULT_FEED = "http://127.0.0.1:8765/data"
SIDE_LABELS = ("bull", "bear", "mid", "neut", "unk")

try:
    import csp
    from csp import ts

    HAS_CSP = True
    CSP_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - exercised when csp is absent
    csp = None
    ts = None
    HAS_CSP = False
    CSP_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


def csp_status() -> dict:
    return {
        "has_csp": HAS_CSP,
        "version": getattr(csp, "__version__", None) if HAS_CSP else None,
        "error": CSP_IMPORT_ERROR,
        "python": sys.version.split()[0],
        "platform": sys.platform,
    }


def require_csp() -> None:
    if HAS_CSP:
        return
    raise RuntimeError(
        "Point72 csp is not importable on this interpreter "
        f"({CSP_IMPORT_ERROR}). Install with `pip install csp` "
        "(Linux/macOS/Windows AMD64 wheels exist for csp 0.19.1). "
        "Shadow classification stays off; live outputs are unchanged."
    )


def shadow_enabled(flag: bool = False) -> bool:
    if flag:
        return True
    return os.environ.get(ENABLE_ENV, "").strip() in {"1", "true", "TRUE", "yes", "YES"}


def default_shadow_dir(root: str | Path | None = None) -> Path:
    env = os.environ.get("LIVE_WINDOW_SHADOW_CSP_DIR", "").strip()
    if env:
        return Path(env)
    base = Path(root) if root is not None else ROOT
    return base / "data" / "live_window" / "shadow_csp"


def shadow_path(day: str, root: str | Path | None = None) -> Path:
    return default_shadow_dir(root) / f"{str(day)[:10]}.jsonl"


def ns_to_utc_naive(ns: int) -> datetime:
    """csp engine time. Payload keeps the original nanosecond stamps."""
    seconds, nanos = divmod(int(ns), 1_000_000_000)
    micros = nanos // 1_000
    return datetime.fromtimestamp(seconds, tz=timezone.utc).replace(tzinfo=None, microsecond=micros)


def normalize_side(value) -> str:
    text = str(value or "").strip().lower()
    mapping = {
        "bull": "bull",
        "bullish": "bull",
        "bear": "bear",
        "bearish": "bear",
        "mid": "mid",
        "neut": "neut",
        "neutral": "neut",
        "unk": "unk",
        "unknown": "unk",
        "?": "unk",
        "": "unk",
        "none": "unk",
    }
    if text in mapping:
        return mapping[text]
    upper = str(value or "").strip().upper()
    return {"BULL": "bull", "BEAR": "bear", "NEUT": "neut", "UNKNOWN": "unk"}.get(upper, "unk")


def badge_of(side: str) -> str:
    return {"bull": "BULL", "bear": "BEAR", "neut": "NEUT", "mid": "?", "unk": "?"}.get(side, "?")


def event_join_key(row: dict) -> str:
    if row.get("event_key"):
        return str(row["event_key"])
    if row.get("k"):
        return str(row["k"])
    symbol = row.get("symbol") or row.get("sym") or ""
    ns = row.get("ns") or row.get("execution_ts") or 0
    price = row.get("price") if row.get("price") is not None else row.get("px")
    size = row.get("size") if row.get("size") is not None else row.get("sz")
    try:
        return sides.event_key(
            str(symbol),
            int(ns),
            float(price or 0),
            float(size or 0),
            exchange=row.get("exchange"),
            source=row.get("source"),
            sequence=row.get("sequence"),
            occurrence=int(row.get("occurrence_index") or 0),
            trade_id=row.get("trade_id"),
        )
    except (TypeError, ValueError):
        return f"{symbol}|{ns}|{price}|{size}"


def _finite(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def _int(value):
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def is_single_leg_trade(row: dict) -> bool:
    if row.get("multi"):
        return False
    flags = row.get("condition_flags")
    if isinstance(flags, dict) and flags.get("multi_leg"):
        return False
    codes = row.get("condition") or row.get("codes") or ""
    parsed = parse_condition_flags(codes)
    if parsed.get("multi_leg"):
        return False
    legs = row.get("legs")
    if isinstance(legs, list) and len(legs) > 1:
        return False
    return True


def trade_from_ocim(row: dict) -> dict | None:
    symbol = row.get("symbol")
    spec = parse_contract(str(symbol or ""))
    if not symbol or spec.get("adjusted"):
        return None
    ns = _int(row.get("execution_ts") if row.get("execution_ts") is not None else row.get("ns"))
    price = _finite(row.get("price"))
    size = _finite(row.get("size"))
    if ns is None or price is None or size is None:
        return None
    how = row.get("how") or ""
    codes = row.get("condition") or row.get("codes") or ""
    flags = row.get("condition_flags") if isinstance(row.get("condition_flags"), dict) else parse_condition_flags(codes)
    if flags.get("stock_tied") and "STOCK-TIED" not in str(how).upper():
        how = (str(how) + " STOCK-TIED").strip()
    return {
        "kind": "trade",
        "symbol": str(symbol),
        "right": spec.get("right") or row.get("right"),
        "ns": ns,
        "price": price,
        "size": size,
        "bid": _finite(row.get("bid")),
        "ask": _finite(row.get("ask")),
        "quote_ts": _int(row.get("quote_ts")),
        "quote_source": row.get("quote_source"),
        "how": how,
        "codes": codes,
        "multi": not is_single_leg_trade(row),
        "event_key": row.get("event_key") or event_join_key(row),
        "exchange": row.get("exchange"),
        "source": row.get("source"),
        "trade_id": row.get("trade_id"),
        "sequence": row.get("sequence"),
        "occurrence_index": row.get("occurrence_index") or 0,
        "quote_received_at": _int(row.get("quote_received_at")),
        "trade_received_at": _int(row.get("trade_received_at") or row.get("received_at")),
        "side": row.get("side"),
        "ocim_direction": row.get("ocim_direction"),
    }


def quote_from_row(row: dict) -> dict | None:
    symbol = row.get("symbol")
    bid = _finite(row.get("bid") if row.get("bid") is not None else row.get("bp"))
    ask = _finite(row.get("ask") if row.get("ask") is not None else row.get("ap"))
    quote_ts = _int(row.get("quote_ts") if row.get("quote_ts") is not None else row.get("t") or row.get("ns"))
    if not symbol or bid is None or ask is None or quote_ts is None:
        return None
    return {
        "kind": "quote",
        "symbol": str(symbol),
        "bid": bid,
        "ask": ask,
        "quote_ts": quote_ts,
        "quote_received_at": _int(row.get("quote_received_at") or row.get("received_at")),
        "window": row.get("window"),
    }


def trade_from_live_order(order: dict) -> dict | None:
    if not isinstance(order, dict):
        return None
    if order.get("multi") or len(order.get("legs") or []) != 1:
        return None
    leg = (order.get("legs") or [{}])[0]
    symbol = leg.get("symbol") or order.get("symbol")
    spec = parse_contract(str(symbol or ""))
    ns = _int(order.get("ns") or leg.get("ns"))
    price = _finite(leg.get("price") if leg.get("price") is not None else order.get("price"))
    size = _finite(leg.get("size") if leg.get("size") is not None else order.get("size"))
    if not symbol or ns is None or price is None:
        return None
    bid = _finite(leg.get("bid") if leg.get("bid") is not None else order.get("bid"))
    ask = _finite(leg.get("ask") if leg.get("ask") is not None else order.get("ask"))
    quote_ts = _int(leg.get("quote_ts") or order.get("quote_ts"))
    lag = order.get("quote_lag_ms") if order.get("quote_lag_ms") is not None else leg.get("quote_lag_ms")
    if quote_ts is None and lag is not None:
        try:
            quote_ts = int(ns - float(lag) * 1_000_000.0)
        except (TypeError, ValueError):
            quote_ts = None
    quotes = order.get("quotes") or {}
    packed = quotes.get(symbol) if isinstance(quotes, dict) else None
    if packed and (bid is None or ask is None or quote_ts is None):
        q_bid, q_ask, q_ns = None, None, None
        if isinstance(packed, (list, tuple)):
            q_bid = packed[0] if len(packed) > 0 else None
            q_ask = packed[1] if len(packed) > 1 else None
            q_ns = packed[2] if len(packed) > 2 else None
        bid = bid if bid is not None else _finite(q_bid)
        ask = ask if ask is not None else _finite(q_ask)
        quote_ts = quote_ts if quote_ts is not None else _int(q_ns)
    how = order.get("how") or order.get("tag") or ""
    return {
        "kind": "trade",
        "symbol": str(symbol),
        "right": spec.get("right") or leg.get("right"),
        "ns": ns,
        "price": price,
        "size": size if size is not None else 0.0,
        "bid": bid,
        "ask": ask,
        "quote_ts": quote_ts,
        "quote_source": (order.get("leg_quote_sources") or {}).get(symbol) or order.get("quote_source"),
        "how": how,
        "codes": order.get("codes") or leg.get("codes") or "",
        "multi": False,
        "event_key": order.get("event_key") or event_join_key({
            "symbol": symbol, "ns": ns, "price": price, "size": size or 0,
            "trade_id": order.get("trade_id"),
        }),
        "side": order.get("side"),
        "ocim_direction": order.get("ocim_direction"),
        "prev": leg.get("prev"),
    }


class SideEngine:
    """One classification state machine used by replay and live."""

    def __init__(self):
        self.tape = Tape([])
        self.tape.replay_history = True
        self.tape._allow_rest_snapshot = False
        self.quotes: dict[str, list] = defaultdict(list)
        self.seen: set[str] = set()

    def on_quote(self, quote: dict) -> None:
        packed = quote_from_row(quote) if quote.get("kind") != "quote" else quote
        if not packed:
            return
        symbol = packed["symbol"]
        self.quotes[symbol].append([packed["bid"], packed["ask"], packed["quote_ts"]])

    def _lookup_quote(self, trade: dict) -> list | None:
        history = self.quotes.get(trade["symbol"]) or []
        chosen = nbbo.lookup_causal_quote(history, int(trade["ns"]), max_age_ms=None)
        rec_bid, rec_ask, rec_ts = trade.get("bid"), trade.get("ask"), trade.get("quote_ts")
        recorded = None
        if rec_bid is not None and rec_ask is not None and rec_ts is not None:
            recorded = [float(rec_bid), float(rec_ask), int(rec_ts)]
        fallback = rest_snapshot_quote_ready({
            "quote_source": trade.get("quote_source"),
            "q": recorded or [None, None, None],
        })
        if recorded and (int(recorded[2]) <= int(trade["ns"]) or fallback):
            if chosen is None or int(recorded[2]) >= int(chosen[2]) or fallback:
                chosen = recorded
        if chosen and int(chosen[2]) > int(trade["ns"]) and not fallback:
            return None
        return chosen

    def on_trade(self, trade: dict) -> dict | None:
        row = trade if trade.get("kind") == "trade" and trade.get("right") else trade_from_ocim(trade)
        if row is None:
            row = trade_from_live_order(trade)
        if row is None:
            return None
        if row.get("multi"):
            return None
        key = row.get("event_key") or event_join_key(row)
        if key in self.seen:
            return None
        self.seen.add(key)
        self.tape._note_opt_print(row["symbol"], int(row["ns"]), float(row["price"]))
        quote = self._lookup_quote(row)
        classify_row = {
            "symbol": row["symbol"],
            "right": row.get("right"),
            "price": row["price"],
            "ns": row["ns"],
            "size": row.get("size"),
            "q": quote or [None, None, None],
            "prev": row.get("prev"),
            "multi": False,
            "side": "unk",
            "how": row.get("how") or "",
            "quote_source": row.get("quote_source"),
        }
        side = self.tape.classify_single_leg(classify_row)
        bid = ask = q_ns = None
        if quote:
            bid, ask, q_ns = quote
        fallback = rest_snapshot_quote_ready(classify_row)
        if q_ns is not None and int(q_ns) > int(row["ns"]) and not fallback:
            bid = ask = None
        elif q_ns is not None and (int(row["ns"]) - int(q_ns)) / 1_000_000.0 > PRIOR_QUOTE_MAX_MS and not fallback:
            bid = ask = None
        aggressor = option_aggressor({
            "price": row["price"],
            "bid": bid,
            "ask": ask,
            "prev": classify_row.get("prev"),
        })
        gated = gate_quote(
            int(row["ns"]),
            quote[0] if quote else None,
            quote[1] if quote else None,
            quote[2] if quote else None,
            max_age_ms=QUOTE_AGE_MS,
            trade_price=float(row["price"]),
        )
        quality = "CAUSAL_OK" if gated.ok else (gated.reason or "MISSING_QUOTE")
        source = aggressor.get("label") or ""
        if side == "unk" and not source:
            source = "?"
        elif not source:
            source = side
        return {
            "schema": SHADOW_SCHEMA,
            "k": key,
            "sym": row["symbol"],
            "ns": int(row["ns"]),
            "px": float(row["price"]),
            "sz": float(row.get("size") or 0),
            "right": row.get("right"),
            "side": side,
            "badge": badge_of(side),
            "src": source,
            "qq": quality,
            "bid": None if bid is None else float(bid),
            "ask": None if ask is None else float(ask),
            "q_ns": None if q_ns is None else int(q_ns),
            "prev": classify_row.get("prev"),
            "production_weight": PRODUCTION_WEIGHT,
        }


def events_from_ocim_rows(trades: list[dict], quotes: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    trade_events = []
    quote_events = []
    seen_quotes = set()
    for raw in quotes or ():
        q = quote_from_row(raw)
        if not q:
            continue
        marker = (q["symbol"], q["quote_ts"], q["bid"], q["ask"])
        if marker in seen_quotes:
            continue
        seen_quotes.add(marker)
        quote_events.append(q)
    for raw in trades or ():
        t = trade_from_ocim(raw)
        if t is None:
            continue
        trade_events.append(t)
        if t.get("bid") is not None and t.get("ask") is not None and t.get("quote_ts") is not None:
            q = {
                "kind": "quote",
                "symbol": t["symbol"],
                "bid": t["bid"],
                "ask": t["ask"],
                "quote_ts": t["quote_ts"],
            }
            marker = (q["symbol"], q["quote_ts"], q["bid"], q["ask"])
            if marker not in seen_quotes:
                seen_quotes.add(marker)
                quote_events.append(q)
    trade_events.sort(key=lambda r: (int(r["ns"]), str(r.get("event_key") or "")))
    quote_events.sort(key=lambda r: (int(r["quote_ts"]), r["symbol"]))
    return trade_events, quote_events


def load_replay_inputs(
    day: str,
    *,
    ocim01: str | Path | None = None,
    parquet_root: str | Path | None = None,
    quotes_path: str | Path | None = None,
) -> tuple[list[dict], list[dict]]:
    trades: list[dict] = []
    quotes: list[dict] = []
    path = Path(ocim01) if ocim01 else ocim01_sidecar_path(day)
    if path.is_file():
        trades.extend(load_jsonl(path))
    if parquet_root:
        from quant_lab.ocim_v3.archive import read_day_table

        root = Path(parquet_root)
        trades.extend(read_day_table(root / "option_ocim_trades", day))
        quotes.extend(read_day_table(root / "option_ocim_quotes", day))
    if quotes_path:
        qpath = Path(quotes_path)
        if qpath.is_file():
            quotes.extend(load_jsonl(qpath))
    # De-dupe trades by event_key, keep first causal-complete row.
    uniq = {}
    for row in trades:
        key = row.get("event_key") or event_join_key(row)
        if key not in uniq:
            uniq[key] = row
    return events_from_ocim_rows(list(uniq.values()), quotes)


def write_shadow(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def append_shadow(path: Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_shadow(path: Path) -> list[dict]:
    return load_jsonl(Path(path))


if HAS_CSP:

    @csp.node
    def classify_stream(trades: ts[object], quotes: ts[object]) -> ts[object]:
        with csp.state():
            s_engine = SideEngine()
        if csp.ticked(quotes):
            s_engine.on_quote(quotes)
        if csp.ticked(trades):
            out = s_engine.on_trade(trades)
            if out is not None:
                return out

    @csp.graph
    def replay_graph(trade_curve: list, quote_curve: list):
        trades = csp.curve(object, trade_curve) if trade_curve else csp.null_ts(object)
        quotes = csp.curve(object, quote_curve) if quote_curve else csp.null_ts(object)
        out = classify_stream(trades, quotes)
        csp.add_graph_output("sides", out)

    @csp.graph
    def live_graph(trade_adapter: object, quote_adapter: object):
        out = classify_stream(trade_adapter.out(), quote_adapter.out())
        csp.add_graph_output("sides", out)


def _curve_pairs(events: list[dict], ts_field: str) -> list[tuple[datetime, dict]]:
    pairs = []
    for ev in events:
        stamp = ev.get(ts_field)
        if stamp is None:
            continue
        pairs.append((ns_to_utc_naive(int(stamp)), ev))
    return pairs


def run_replay(trades: list[dict], quotes: list[dict]) -> list[dict]:
    require_csp()
    trade_curve = _curve_pairs(trades, "ns")
    quote_curve = _curve_pairs(quotes, "quote_ts")
    stamps = [p[0] for p in trade_curve + quote_curve]
    if not stamps:
        return []
    start = min(stamps)
    end = max(stamps) + timedelta(microseconds=1)
    got = csp.run(
        replay_graph,
        trade_curve,
        quote_curve,
        starttime=start,
        endtime=end,
        realtime=False,
    )
    rows = [tick[1] for tick in (got.get("sides") or [])]
    rows.sort(key=lambda r: (int(r["ns"]), str(r.get("k") or "")))
    return rows


def run_simulated_live(trades: list[dict], quotes: list[dict], *, settle_s: float = 0.15) -> list[dict]:
    """Push the same events through GenericPushAdapter; classify node is unchanged."""
    require_csp()
    trade_adapter = csp.GenericPushAdapter(object)
    quote_adapter = csp.GenericPushAdapter(object)
    runner = csp.run_on_thread(
        live_graph,
        trade_adapter,
        quote_adapter,
        starttime=datetime.now(timezone.utc).replace(tzinfo=None),
        endtime=timedelta(seconds=30),
        realtime=True,
    )
    trade_adapter.wait_for_start()
    quote_adapter.wait_for_start()
    merged = [("quote", q["quote_ts"], q) for q in quotes] + [("trade", t["ns"], t) for t in trades]
    merged.sort(key=lambda item: (int(item[1]), 0 if item[0] == "quote" else 1))
    for kind, _ts, payload in merged:
        if kind == "quote":
            quote_adapter.push_tick(payload)
        else:
            trade_adapter.push_tick(payload)
    time.sleep(settle_s)
    runner.stop_engine()
    got = runner.join()
    rows = [tick[1] for tick in ((got or {}).get("sides") or [])]
    rows.sort(key=lambda r: (int(r["ns"]), str(r.get("k") or "")))
    return rows


def fetch_live_orders(url: str = DEFAULT_FEED, timeout: float = 2.0) -> list[dict]:
    req = urllib.request.Request(url, headers={"Host": "127.0.0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return list(payload.get("options") or [])


def run_live_feed(
    *,
    day: str,
    out_path: Path,
    url: str = DEFAULT_FEED,
    poll_s: float = 0.75,
    seconds: float | None = None,
) -> int:
    """Poll the local 8765 /data snapshot and classify unseen single-leg prints."""
    require_csp()
    engine_trades = csp.GenericPushAdapter(object)
    engine_quotes = csp.GenericPushAdapter(object)
    stop = threading.Event()
    written = {"n": 0}

    @csp.node
    def sink(rows: ts[object]):
        if csp.ticked(rows):
            append_shadow(out_path, rows)
            written["n"] += 1

    @csp.graph
    def graph():
        out = classify_stream(engine_trades.out(), engine_quotes.out())
        sink(out)

    runner = csp.run_on_thread(
        graph,
        starttime=datetime.now(timezone.utc).replace(tzinfo=None),
        endtime=timedelta(hours=16),
        realtime=True,
    )
    engine_trades.wait_for_start()
    engine_quotes.wait_for_start()
    seen: set[str] = set()
    started = time.time()
    try:
        while not stop.is_set():
            if seconds is not None and (time.time() - started) >= float(seconds):
                break
            try:
                orders = fetch_live_orders(url)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
                time.sleep(poll_s)
                continue
            for order in orders:
                trade = trade_from_live_order(order)
                if trade is None:
                    continue
                key = trade["event_key"]
                if key in seen:
                    continue
                seen.add(key)
                if trade.get("bid") is not None and trade.get("ask") is not None and trade.get("quote_ts") is not None:
                    engine_quotes.push_tick({
                        "kind": "quote",
                        "symbol": trade["symbol"],
                        "bid": trade["bid"],
                        "ask": trade["ask"],
                        "quote_ts": trade["quote_ts"],
                    })
                engine_trades.push_tick(trade)
            time.sleep(poll_s)
    finally:
        time.sleep(0.1)
        runner.stop_engine()
        runner.join()
    return written["n"]


def tail_jsonl(path: Path, *, start_at_end: bool = False):
    path = Path(path)
    offset = path.stat().st_size if start_at_end and path.is_file() else 0
    while True:
        if not path.is_file():
            time.sleep(0.25)
            yield None
            continue
        with path.open("r", encoding="utf-8") as fh:
            fh.seek(offset)
            while True:
                line = fh.readline()
                if not line:
                    offset = fh.tell()
                    break
                offset = fh.tell()
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    yield row
        time.sleep(0.25)
        yield None


def run_live_tail(
    *,
    path: Path,
    out_path: Path,
    seconds: float | None = None,
    from_start: bool = True,
) -> int:
    require_csp()
    trade_adapter = csp.GenericPushAdapter(object)
    quote_adapter = csp.GenericPushAdapter(object)
    written = {"n": 0}

    @csp.node
    def sink(rows: ts[object]):
        if csp.ticked(rows):
            append_shadow(out_path, rows)
            written["n"] += 1

    @csp.graph
    def graph():
        out = classify_stream(trade_adapter.out(), quote_adapter.out())
        sink(out)

    runner = csp.run_on_thread(
        graph,
        starttime=datetime.now(timezone.utc).replace(tzinfo=None),
        endtime=timedelta(hours=16),
        realtime=True,
    )
    trade_adapter.wait_for_start()
    quote_adapter.wait_for_start()
    started = time.time()
    try:
        for row in tail_jsonl(path, start_at_end=not from_start):
            if seconds is not None and (time.time() - started) >= float(seconds):
                break
            if row is None:
                continue
            trade = trade_from_ocim(row)
            if trade is None:
                quote = quote_from_row(row)
                if quote:
                    quote_adapter.push_tick(quote)
                continue
            if trade.get("bid") is not None and trade.get("ask") is not None and trade.get("quote_ts") is not None:
                quote_adapter.push_tick({
                    "kind": "quote",
                    "symbol": trade["symbol"],
                    "bid": trade["bid"],
                    "ask": trade["ask"],
                    "quote_ts": trade["quote_ts"],
                })
            trade_adapter.push_tick(trade)
    finally:
        time.sleep(0.1)
        runner.stop_engine()
        runner.join()
    return written["n"]


def existing_live_sides(
    day: str,
    *,
    live_path: str | Path | None = None,
    nbbo_path: str | Path | None = None,
    ocim01: str | Path | None = None,
    data_url: str | None = None,
) -> list[dict]:
    """Load existing live_window / recorder sides for parity. Never invents labels."""
    rows: list[dict] = []
    if live_path:
        path = Path(live_path)
        if path.suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            raw = payload.get("options") if isinstance(payload, dict) else payload
            for item in raw or ():
                trade = trade_from_live_order(item) if isinstance(item, dict) else None
                if trade:
                    rows.append({
                        "event_key": trade["event_key"],
                        "symbol": trade["symbol"],
                        "ns": trade["ns"],
                        "price": trade["price"],
                        "size": trade["size"],
                        "side": normalize_side(trade.get("side") or trade.get("ocim_direction")),
                    })
        else:
            for item in load_jsonl(path):
                rows.append({
                    "event_key": item.get("event_key") or item.get("k") or event_join_key(item),
                    "symbol": item.get("symbol") or item.get("sym"),
                    "ns": item.get("ns") or item.get("execution_ts"),
                    "price": item.get("price") if item.get("price") is not None else item.get("px"),
                    "size": item.get("size") if item.get("size") is not None else item.get("sz"),
                    "side": normalize_side(item.get("side") or item.get("ocim_direction") or item.get("nbbo_lean")),
                })
        return rows
    if data_url:
        for order in fetch_live_orders(data_url):
            trade = trade_from_live_order(order)
            if trade:
                rows.append({
                    "event_key": trade["event_key"],
                    "symbol": trade["symbol"],
                    "ns": trade["ns"],
                    "price": trade["price"],
                    "size": trade["size"],
                    "side": normalize_side(order.get("side") or order.get("ocim_direction")),
                })
        return rows
    nbbo_file = Path(nbbo_path) if nbbo_path else nbbo.sidecar_path(day)
    if nbbo_file.is_file():
        for item in load_jsonl(nbbo_file):
            side = item.get("side") or item.get("ocim_direction")
            if side in (None, ""):
                continue
            rows.append({
                "event_key": item.get("event_key") or event_join_key(item),
                "symbol": item.get("symbol"),
                "ns": item.get("ns"),
                "price": item.get("price"),
                "size": item.get("size"),
                "side": normalize_side(side),
            })
        if rows:
            return rows
    # Fallback: re-score OCIM-01 with the existing live classifier (not a new rule).
    path = Path(ocim01) if ocim01 else ocim01_sidecar_path(day)
    if path.is_file():
        engine = SideEngine()
        trades, quotes = events_from_ocim_rows(load_jsonl(path), [])
        for q in quotes:
            engine.on_quote(q)
        for trade in trades:
            got = engine.on_trade(trade)
            if got:
                rows.append({
                    "event_key": got["k"],
                    "symbol": got["sym"],
                    "ns": got["ns"],
                    "price": got["px"],
                    "size": got["sz"],
                    "side": got["side"],
                })
    return rows


def compare_sides(shadow_rows: list[dict], live_rows: list[dict]) -> dict:
    live_map = {}
    for row in live_rows:
        live_map[event_join_key(row)] = normalize_side(row.get("side"))
        # also index a looser key used by NBBO sidecar
        loose = sides.key(
            str(row.get("symbol") or row.get("sym") or ""),
            int(row.get("ns") or row.get("execution_ts") or 0),
            float(row.get("price") if row.get("price") is not None else row.get("px") or 0),
            float(row.get("size") if row.get("size") is not None else row.get("sz") or 0),
        )
        live_map.setdefault(loose, normalize_side(row.get("side")))
    labels = list(SIDE_LABELS)
    matrix = {a: {b: 0 for b in labels} for a in labels}
    disagreements = []
    compared = 0
    agreed = 0
    unmatched_shadow = 0
    for row in shadow_rows:
        key = row.get("k") or event_join_key(row)
        live_side = live_map.get(key)
        if live_side is None:
            loose = sides.key(
                str(row.get("sym") or row.get("symbol") or ""),
                int(row.get("ns") or 0),
                float(row.get("px") if row.get("px") is not None else row.get("price") or 0),
                float(row.get("sz") if row.get("sz") is not None else row.get("size") or 0),
            )
            live_side = live_map.get(loose)
        if live_side is None:
            unmatched_shadow += 1
            continue
        shadow_side = normalize_side(row.get("side"))
        compared += 1
        matrix[live_side][shadow_side] += 1
        if live_side == shadow_side:
            agreed += 1
        else:
            disagreements.append({
                "k": key,
                "sym": row.get("sym") or row.get("symbol"),
                "ns": row.get("ns"),
                "live": live_side,
                "shadow": shadow_side,
                "src": row.get("src"),
                "qq": row.get("qq"),
            })
    agreement = None if compared == 0 else agreed / compared
    return {
        "compared": compared,
        "agreed": agreed,
        "agreement": agreement,
        "unmatched_shadow": unmatched_shadow,
        "live_n": len(live_rows),
        "shadow_n": len(shadow_rows),
        "confusion": matrix,
        "disagreements": disagreements,
        "production_weight": PRODUCTION_WEIGHT,
    }
