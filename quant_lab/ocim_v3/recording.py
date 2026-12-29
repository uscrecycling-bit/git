"""OCIM-01 detailed option recording. Observation only; PRODUCTION_WEIGHT stays 0.0.

Writes a dedicated JSONL sidecar. Does not change option_trades / option_tickets
CSV schemas, GitHub Actions schedules, or the existing $200k / $1M display filters.
Never fabricates quotes, IV, Greeks, OI, or native complex-order IDs.
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

from quant_lab.ocim_v3.constants import (
    MULTI_LEG_CODES,
    PRODUCTION_WEIGHT,
    QUOTE_AGE_MS,
    STOCK_TIED_CODES,
)

assert PRODUCTION_WEIGHT == 0.0

SCHEMA = "sqrc-ocim-01-v1"
DEFAULT_MULTIPLIER = 100.0
OCC = re.compile(r"^([A-Z]+)(\d{6})([CP])(\d{8})$")
LATE_REPORT_NS = 2_000_000_000  # received more than 2s after execution → late report
QUOTE_QUALITIES = ("CAUSAL_OK", "MISSING", "FUTURE", "STALE", "CROSSED", "LOCKED")

# OPRA option trade condition letters used by Alpaca. Unknown letters stay unflagged.
SWEEP_CODES = frozenset({"S"})  # ISO / sweep
FLOOR_CODES = frozenset({"F"})  # floor; letter f is multi-leg MLET, case-sensitive
CROSS_CODES = frozenset({"X"})
AUCTION_CODES = frozenset({"A", "B"})  # auction prints; cancel uses text / dedicated flags
CANCEL_CODES = frozenset({"C"})
CORRECTION_CODES = frozenset({"E"})
DELAYED_CODES = frozenset({"D"})

RECORD_FIELDS = (
    "schema",
    "source",
    "underlying",
    "root",
    "expiry",
    "strike",
    "right",
    "multiplier",
    "exchange",
    "trade_id",
    "native_complex_id",
    "native_complex_id_available",
    "condition",
    "condition_flags",
    "size",
    "price",
    "execution_ts",
    "report_ts",
    "received_at",
    "decision_time",
    "available_at",
    "record_status",
    "is_cancel",
    "is_correction",
    "is_duplicate",
    "is_late_report",
    "event_key",
    "occurrence_index",
    "sequence",
    "quote_ts",
    "quote_received_at",
    "trade_received_at",
    "bid",
    "ask",
    "bid_size",
    "ask_size",
    "quote_age_ms",
    "quote_quality",
    "post_trade_quote",
    "ewma_quote",
    "settlement",
    "adjusted_deliverable",
    "session_date",
    "underlying_price",
    "iv",
    "delta",
    "gamma",
    "vega",
    "theta",
    "oi",
    "oi_asof",
    "oi_available_at",
    "structure_confidence",
    "aggressor_confidence",
    "position_confidence",
    "block_reason",
    "residual",
    "data_quality",
    "symbol",
    "premium",
    "below_display_threshold",
    "production_weight",
)

_LOCK = threading.Lock()


def _finite(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def _int(value) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_contract(symbol: str) -> dict:
    """Standard OCC spec. Adjusted contracts stay unspecified rather than guessed."""
    m = OCC.match(str(symbol or ""))
    if not m:
        return {
            "root": None,
            "expiry": None,
            "right": None,
            "strike": None,
            "multiplier": None,
            "adjusted": True,
        }
    return {
        "root": m[1],
        "expiry": f"20{m[2][:2]}-{m[2][2:4]}-{m[2][4:]}",
        "right": m[3],
        "strike": int(m[4]) / 1000.0,
        "multiplier": DEFAULT_MULTIPLIER,
        "adjusted": False,
    }


def split_codes(codes) -> list[str]:
    if codes is None or codes == "":
        return []
    if isinstance(codes, str):
        text = codes.strip()
        if not text:
            return []
        if "," in text or " " in text:
            return [c for c in (x.strip() for x in text.replace(" ", ",").split(",")) if c]
        return [c for c in text if c.strip()]
    try:
        return [str(c).strip() for c in codes if str(c).strip()]
    except TypeError:
        return [str(codes)]


def condition_text(codes) -> str:
    parts = split_codes(codes)
    return ",".join(parts)


def parse_condition_flags(codes, texts=()) -> dict[str, bool]:
    letters = set(split_codes(codes))
    blob = " ".join(str(t or "") for t in ((codes,) + tuple(texts))).lower()
    flags = {
        "multi_leg": bool(letters & MULTI_LEG_CODES) or bool(re.search(r"multi", blob)),
        "stock_tied": bool(letters & STOCK_TIED_CODES) or bool(re.search(r"stock.?option|stock.?tied", blob)),
        "sweep": bool(letters & SWEEP_CODES) or "sweep" in blob or "iso" in blob,
        "floor": bool(letters & FLOOR_CODES) or "floor" in blob,
        "cross": bool(letters & CROSS_CODES) or "cross" in blob,
        "auction": bool(letters & AUCTION_CODES) or "auction" in blob,
        "delayed": bool(letters & DELAYED_CODES) or "late" in blob or "delay" in blob,
        "cancel": bool(letters & CANCEL_CODES) or bool(re.search(r"cancel|^canc\b", blob)),
        "correction": bool(letters & CORRECTION_CODES) or "correct" in blob,
    }
    return flags


def quote_age_ms(execution_ts, quote_ts) -> float | None:
    if execution_ts is None or quote_ts is None:
        return None
    return (int(execution_ts) - int(quote_ts)) / 1_000_000.0


def quote_quality(
    execution_ts,
    bid,
    ask,
    quote_ts,
    *,
    max_age_ms: float = QUOTE_AGE_MS,
    quote_received_at=None,
    trade_received_at=None,
) -> str:
    """Causal NBBO quality. Post-trade snapshots are FUTURE, never CAUSAL_OK."""
    bid_f, ask_f = _finite(bid), _finite(ask)
    q_ns = _int(quote_ts)
    t_ns = _int(execution_ts)
    if bid_f is None or ask_f is None or q_ns is None or t_ns is None:
        return "MISSING"
    if bid_f <= 0 or ask_f <= 0:
        return "MISSING"
    if q_ns > t_ns:
        return "FUTURE"
    age = quote_age_ms(t_ns, q_ns)
    if age is None or age > float(max_age_ms):
        return "STALE"
    if bid_f > ask_f:
        return "CROSSED"
    if bid_f == ask_f:
        return "LOCKED"
    q_recv, t_recv = _int(quote_received_at), _int(trade_received_at)
    if q_recv is not None and t_recv is not None and q_recv > t_recv:
        return "MISSING"
    return "CAUSAL_OK"


def session_date_utc_ns(ns) -> str | None:
    if ns is None:
        return None
    try:
        import pandas as pd

        return str(pd.Timestamp(int(ns), tz="UTC").tz_convert("America/New_York").date())
    except Exception:
        return None


def make_event_key(
    symbol: str,
    execution_ts,
    price,
    size,
    *,
    exchange=None,
    source=None,
    sequence=None,
    occurrence: int = 0,
    trade_id=None,
) -> str:
    from quant_lab.option_sides import event_key

    return event_key(
        str(symbol),
        int(execution_ts or 0),
        float(price or 0.0),
        float(size or 0.0),
        exchange=None if exchange in (None, "") else str(exchange),
        source=source,
        sequence=sequence,
        occurrence=int(occurrence),
        trade_id=None if trade_id in (None, "") else str(trade_id),
    )


def is_subthreshold_candidate(premium: float, codes, *, watched: bool, display_min: float) -> bool:
    """Keep watched multi-leg / stock-tied legs even when they fail the display filter."""
    flags = parse_condition_flags(codes)
    if premium >= float(display_min):
        return True
    return bool(watched and (flags["multi_leg"] or flags["stock_tied"]))


def default_ocim01_dir(root: str | Path | None = None) -> Path:
    env = os.environ.get("LIVE_WINDOW_OCIM01_DIR", "").strip()
    if env:
        return Path(env)
    base = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    return base / "data" / "live_window" / "ocim01"


def sidecar_path(day: str, root: str | Path | None = None) -> Path:
    return default_ocim01_dir(root) / f"{str(day)[:10]}.jsonl"


def _quality_block_reason(quality: str) -> str | None:
    return {
        "MISSING": "MISSING_QUOTE",
        "FUTURE": "FUTURE_QUOTE",
        "STALE": "STALE_QUOTE",
        "CROSSED": "CROSSED_QUOTE",
        "LOCKED": "LOCKED_QUOTE",
    }.get(quality)


def build_record(
    *,
    source: str,
    symbol: str,
    price,
    size,
    execution_ts,
    received_at,
    condition=None,
    exchange=None,
    trade_id=None,
    report_ts=None,
    decision_time=None,
    available_at=None,
    record_status: str = "preliminary",
    bid=None,
    ask=None,
    bid_size=None,
    ask_size=None,
    quote_ts=None,
    underlying=None,
    underlying_price=None,
    iv=None,
    delta=None,
    gamma=None,
    vega=None,
    theta=None,
    greeks_asof=None,
    oi=None,
    oi_asof=None,
    oi_available_at=None,
    structure_confidence=None,
    aggressor_confidence=None,
    position_confidence=None,
    residual=None,
    is_duplicate: bool = False,
    display_min: float = 200_000.0,
    extra_flags: list[str] | None = None,
    occurrence_index: int = 0,
    sequence=None,
    quote_received_at=None,
    trade_received_at=None,
    post_trade_quote=None,
    ewma_quote=None,
    settlement=None,
    adjusted_deliverable=None,
) -> dict:
    """Build one OCIM-01 JSONL row. Missing market fields stay null."""
    spec = parse_contract(symbol)
    flags = parse_condition_flags(condition)
    exec_ns = _int(execution_ts)
    recv_ns = _int(received_at)
    quality = quote_quality(
        exec_ns, bid, ask, quote_ts,
        quote_received_at=quote_received_at,
        trade_received_at=trade_received_at,
    )
    age = quote_age_ms(exec_ns, quote_ts)
    late_receive = (
        _int(quote_received_at) is not None
        and _int(trade_received_at) is not None
        and _int(quote_ts) is not None
        and exec_ns is not None
        and int(quote_ts) <= int(exec_ns)
        and int(quote_received_at) > int(trade_received_at)
    )
    session = session_date_utc_ns(exec_ns)
    quote_session = session_date_utc_ns(quote_ts)
    cross_day = bool(session and quote_session and session != quote_session)
    prem = None
    px, sz = _finite(price), _finite(size)
    if px is not None and sz is not None:
        shares = spec["multiplier"] if spec["multiplier"] is not None else DEFAULT_MULTIPLIER
        prem = abs(px * sz * float(shares))

    data_quality: list[str] = list(extra_flags or [])
    if spec["adjusted"]:
        data_quality.append("NONSTANDARD_OCC")
    if exchange in (None, ""):
        data_quality.append("EXCHANGE_UNAVAILABLE")
    if trade_id in (None, ""):
        data_quality.append("TRADE_ID_UNAVAILABLE")
    data_quality.append("NATIVE_COMPLEX_ID_UNAVAILABLE")
    if report_ts in (None, ""):
        data_quality.append("REPORT_TS_UNAVAILABLE")
    if quality != "CAUSAL_OK":
        data_quality.append(f"QUOTE_{quality}")
    if late_receive:
        data_quality.append("EARLY_QUOTE_LATE_RECEIVE")
        quality = "MISSING"
    if cross_day:
        data_quality.append("QUOTE_TRADE_CROSS_DAY")
        if quality == "CAUSAL_OK":
            quality = "STALE"

    pit_ok = True
    greeks_ns = _int(greeks_asof if greeks_asof is not None else quote_ts)
    if greeks_ns is not None and exec_ns is not None and greeks_ns > exec_ns:
        pit_ok = False
        data_quality.append("GREEKS_FUTURE")
    iv_v = _finite(iv) if pit_ok else None
    delta_v = _finite(delta) if pit_ok else None
    gamma_v = _finite(gamma) if pit_ok else None
    vega_v = _finite(vega) if pit_ok else None
    theta_v = _finite(theta) if pit_ok else None
    spot_v = _finite(underlying_price) if pit_ok else None
    if iv_v is None:
        data_quality.append("IV_UNAVAILABLE")
    if delta_v is None or gamma_v is None or vega_v is None or theta_v is None:
        data_quality.append("GREEKS_UNAVAILABLE")
    if spot_v is None:
        data_quality.append("UNDERLYING_PRICE_UNAVAILABLE")

    oi_v = _int(oi)
    oi_asof_s = None if oi_asof in (None, "") else str(oi_asof)[:10]
    oi_avail = _int(oi_available_at)
    if oi_asof_s and exec_ns is not None:
        # Date-only OI is usable only after that session; never treat same-day close OI as PIT.
        pass
    if oi_v is None:
        data_quality.append("OI_UNAVAILABLE")
    if oi_avail is not None and exec_ns is not None and oi_avail > exec_ns:
        data_quality.append("OI_NOT_YET_AVAILABLE")
        oi_v = None

    late = bool(flags["delayed"])
    if recv_ns is not None and exec_ns is not None and recv_ns - exec_ns > LATE_REPORT_NS:
        late = True
    status = record_status if record_status in {"preliminary", "final"} else "preliminary"
    block = _quality_block_reason(quality)
    if late_receive:
        block = "EARLY_QUOTE_LATE_RECEIVE"
    if flags["cancel"]:
        block = block or "CANCEL"
    if is_duplicate:
        block = block or "DUPLICATE"
    raw_ok = quality == "CAUSAL_OK"
    if quality == "FUTURE" and post_trade_quote is None and _int(quote_ts) is not None:
        post_trade_quote = {"bid": _finite(bid), "ask": _finite(ask), "quote_ts": _int(quote_ts),
                            "bid_size": _int(bid_size), "ask_size": _int(ask_size)}

    ek = make_event_key(
        symbol, exec_ns, px, sz,
        exchange=exchange, source=source, sequence=sequence,
        occurrence=occurrence_index, trade_id=trade_id,
    )
    rec = {
        "schema": SCHEMA,
        "event_key": ek,
        "occurrence_index": int(occurrence_index),
        "sequence": None if sequence in (None, "") else sequence,
        "source": source,
        "underlying": underlying or spec["root"],
        "root": spec["root"],
        "expiry": spec["expiry"],
        "strike": spec["strike"],
        "right": spec["right"],
        "multiplier": spec["multiplier"],
        "exchange": None if exchange in (None, "") else str(exchange),
        "trade_id": None if trade_id in (None, "") else str(trade_id),
        "native_complex_id": None,
        "native_complex_id_available": False,
        "condition": condition_text(condition),
        "condition_flags": flags,
        "size": None if sz is None else (int(sz) if float(sz).is_integer() else sz),
        "price": px,
        "execution_ts": exec_ns,
        "report_ts": _int(report_ts),
        "received_at": recv_ns,
        "decision_time": _int(decision_time if decision_time is not None else recv_ns),
        "available_at": _int(available_at if available_at is not None else recv_ns),
        "record_status": status,
        "is_cancel": bool(flags["cancel"]),
        "is_correction": bool(flags["correction"]),
        "is_duplicate": bool(is_duplicate),
        "is_late_report": late,
        "quote_ts": _int(quote_ts) if raw_ok else None,
        "quote_received_at": _int(quote_received_at),
        "trade_received_at": _int(trade_received_at if trade_received_at is not None else recv_ns),
        "bid": _finite(bid) if raw_ok else None,
        "ask": _finite(ask) if raw_ok else None,
        "bid_size": _int(bid_size) if raw_ok else None,
        "ask_size": _int(ask_size) if raw_ok else None,
        "quote_age_ms": None if age is None else round(age, 3),
        "quote_quality": quality,
        "post_trade_quote": post_trade_quote,
        "ewma_quote": ewma_quote,
        "settlement": settlement,
        "adjusted_deliverable": adjusted_deliverable,
        "session_date": session,
        "underlying_price": spot_v,
        "iv": iv_v,
        "delta": delta_v,
        "gamma": gamma_v,
        "vega": vega_v,
        "theta": theta_v,
        "oi": oi_v,
        "oi_asof": oi_asof_s,
        "oi_available_at": oi_avail,
        "structure_confidence": _finite(structure_confidence),
        "aggressor_confidence": _finite(aggressor_confidence),
        "position_confidence": _finite(position_confidence),
        "block_reason": block,
        "residual": residual,
        "data_quality": list(dict.fromkeys(data_quality)),
        "symbol": symbol,
        "premium": prem,
        "below_display_threshold": bool(prem is not None and prem < float(display_min)),
        "production_weight": PRODUCTION_WEIGHT,
    }
    return rec


def _causal_quote_ok(rec: dict | None) -> bool:
    if not isinstance(rec, dict):
        return False
    bid, ask, q_ns, exec_ns = rec.get("bid"), rec.get("ask"), rec.get("quote_ts"), rec.get("execution_ts")
    if bid is None or ask is None or q_ns is None or exec_ns is None:
        return False
    try:
        return int(q_ns) <= int(exec_ns) and float(bid) > 0 and float(ask) > 0
    except (TypeError, ValueError):
        return False


def _keep_causal_quote(old: dict | None, new: dict) -> dict:
    """Never overwrite a recorded causal pre-trade quote with None or a post-trade snapshot."""
    if not _causal_quote_ok(old):
        return new
    if _causal_quote_ok(new) and new.get("quote_quality") == "CAUSAL_OK":
        kept = dict(new)
        for field in ("quote_received_at", "trade_received_at", "received_at"):
            if kept.get(field) is None and old.get(field) is not None:
                kept[field] = old.get(field)
        return kept
    kept = dict(new)
    for field in (
        "bid", "ask", "bid_size", "ask_size", "quote_ts", "quote_quality", "quote_age_ms",
        "iv", "implied_volatility", "delta", "gamma", "vega", "theta", "rho", "greeks",
        "underlying_price", "quote_source",
        "quote_received_at", "trade_received_at", "received_at",
    ):
        if old.get(field) is not None:
            kept[field] = old.get(field)
    if old.get("quote_quality") == "CAUSAL_OK":
        kept["quote_quality"] = "CAUSAL_OK"
        kept["block_reason"] = old.get("block_reason")
    return kept


def record_key(rec: dict) -> str:
    if rec.get("event_key"):
        return str(rec["event_key"])
    return make_event_key(
        rec.get("symbol") or "",
        rec.get("execution_ts"),
        rec.get("price"),
        rec.get("size"),
        exchange=rec.get("exchange"),
        source=rec.get("source"),
        sequence=rec.get("sequence"),
        occurrence=int(rec.get("occurrence_index") or 0),
        trade_id=rec.get("trade_id"),
    )


def append_jsonl(path: Path, records: list[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in records]
    if not lines:
        return 0
    with _LOCK:
        with path.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    return len(lines)


def write_jsonl(path: Path, records: list[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in records]
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, path)
    return len(lines)


def iter_jsonl(path: Path):
    """Stream OCIM-01 JSONL / zstd sidecars one record at a time."""
    path = Path(path)
    try:
        from quant_lab.live_record_io import iter_sidecar
        yield from iter_sidecar(path)
        return
    except Exception:
        pass
    if not path.is_file():
        return
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if isinstance(row, dict):
                    yield row
    except Exception:
        return


def load_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    try:
        from quant_lab.live_record_io import load_sidecar
        return load_sidecar(path)
    except Exception:
        pass
    if not path.is_file():
        return []
    out = []
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


class OccurrenceIndex:
    """Count indistinguishable prints that share symbol/ns/price/size/exchange."""

    def __init__(self):
        self.lock = threading.Lock()
        self.counts: dict[str, int] = {}

    def next(self, symbol, ns, price, size, exchange=None) -> int:
        base = f"{symbol}|{int(ns)}|{float(price):g}|{int(size)}|{exchange or ''}"
        with self.lock:
            n = self.counts.get(base, 0)
            self.counts[base] = n + 1
            return n


class RecordBook:
    """In-memory OCIM-01 book. Display filters never delete sidecar rows."""

    def __init__(self):
        self.lock = threading.Lock()
        self.rows: dict[str, dict] = {}
        self.occurrences = OccurrenceIndex()

    def upsert(self, rec: dict) -> dict:
        rec = dict(rec)
        if rec.get("trade_id") in (None, "") and rec.get("occurrence_index") in (None, 0, "0"):
            occ = self.occurrences.next(
                rec.get("symbol"), rec.get("execution_ts") or 0, rec.get("price") or 0, rec.get("size") or 0, rec.get("exchange")
            )
            rec["occurrence_index"] = occ
            rec["event_key"] = make_event_key(
                rec.get("symbol") or "",
                rec.get("execution_ts"),
                rec.get("price"),
                rec.get("size"),
                exchange=rec.get("exchange"),
                source=rec.get("source"),
                sequence=rec.get("sequence"),
                occurrence=occ,
                trade_id=rec.get("trade_id"),
            )
            if occ > 0:
                rec["is_duplicate"] = True
                rec["indistinguishable_duplicate"] = True
                rec["block_reason"] = rec.get("block_reason") or "INDISTINGUISHABLE_DUPLICATE"
                flags = list(rec.get("data_quality") or [])
                flags.append("INDISTINGUISHABLE_DUPLICATE")
                rec["data_quality"] = list(dict.fromkeys(flags))
        key = record_key(rec)
        with self.lock:
            old = self.rows.get(key)
            if old is not None and rec.get("trade_id"):
                rec["is_duplicate"] = True
                rec["block_reason"] = rec.get("block_reason") or "DUPLICATE"
            rec = _keep_causal_quote(old, rec)
            self.rows[key] = rec
            return rec

    def values(self) -> list[dict]:
        with self.lock:
            return sorted(self.rows.values(), key=lambda r: (r.get("execution_ts") or 0, r.get("symbol") or ""))

    def mark_final(self, available_at: int | None = None) -> None:
        with self.lock:
            for rec in self.rows.values():
                rec["record_status"] = "final"
                if available_at is not None:
                    rec["available_at"] = int(available_at)
