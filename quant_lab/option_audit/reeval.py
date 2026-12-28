"""G03: Independent read-only option direction re-evaluator reusing quant_lab.ocim_v3.

Hardened Round-2 causality, notional, baseline, and lifecycle invariants:
1. Option vs Stock Multiplier Separation (P0-1):
   - OPRA `stock_tied` is a trade condition on an OPTION leg (`right in {"C", "P"}`, multiplier=100),
     NOT a 1-share stock leg. Only verified stock legs (`right == "S"` or explicit equity asset class)
     use 1-share multiplier. Missing stock legs on `stock_tied` option orders keep direction UNKNOWN
     (`STOCK_TIED_MISSING_STOCK_LEG`) and unknown Net Delta without shrinking option notional 100x.
2. Strict Spot / Quote / Greeks Causality (P0-2 & P0-3):
   - Uses exact integer nanosecond parsing (`parse_strict_int`) with ZERO float rounding.
   - Quotes enter `Print` ONLY if `evaluate_causal_quote` passes verified raw WS source whitelist,
     `quote_ts <= execution_ts`, and `quote_received_at <= trade_received_at`; distinguishes
     `REALTIME_CAUSAL_VERIFIED` from `EVENT_TIME_ONLY_RECEPTION_UNVERIFIED`.
   - Spot prices enter `Print` ONLY from independent timestamped causal observations (`spot_asof <= execution_ts`).
     `option_tickets` (which may use full-day parity median or latest fallback), same-day EOD kline,
     and un-timestamped `live/latest.csv` are strictly diagnostic-only and NEVER enter `Print.spot`.
   - Greeks enter `Print` ONLY when an explicit `greeks_asof <= execution_ts` exists.
3. Cancel/Correction Revocation, Authentic Baseline & Unbounded Tick State (P1-4):
   - `clean_raw_events` revokes/replaces matched original trades referenced by cancel/correction IDs
     and flags unresolved cancellations/corrections (`clean_truth_status = "UNRESOLVED_CANCEL_CORRECTION"`).
   - `_authentic_old_baseline` restricts `COMPARABLE_SINGLE` strictly to true `STANDALONE` non-multi
     orders (single-leg combo remnants are `NON_COMPARABLE_COMBO_LEG`).
   - Per-contract last-different-price tick tracker keeps O(1) exact state across arbitrary repeat
     identical-price trades without 32/16 list truncation.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from quant_lab.ocim_v3.archive import list_day_table_paths, read_day_table
from quant_lab.ocim_v3.classifier import classify_group
from quant_lab.ocim_v3.constants import (
    CLASSIFIER_VERSION,
    MULTI_LEG_CODES,
    PRODUCTION_WEIGHT,
    QUOTE_AGE_MS,
    STOCK_TIED_CODES,
)
from quant_lab.ocim_v3.pairing import conservation_report, pair_prints
from quant_lab.ocim_v3.recording import parse_condition_flags, parse_contract
from quant_lab.ocim_v3.types import Classification, PairGroup, Print
from quant_lab.option_audit.causality import (
    CausalSpotTimeline,
    evaluate_causal_greeks,
    evaluate_causal_quote,
    parse_strict_finite_float,
    parse_strict_int,
    resolve_causal_spot,
)

assert PRODUCTION_WEIGHT == 0.0

NY = ZoneInfo("America/New_York")

# Tiered large-order thresholds matching quant_lab/live_monitor.py (PR #348).
OPT_MIN_STOCK = 250_000.0
OPT_MIN_INDEX_ETF = 1_000_000.0
INDEX_ETF_TICKERS = frozenset({
    "SPY", "QQQ", "IWM", "DIA", "VOO", "VTI", "SPX", "SPXW", "NDX", "NDXP", "RUT", "RUTW",
    "VIX", "VIXW", "XSP", "SMH", "SOXX", "XLF", "XLK", "XLE", "XLV", "XLI", "XLU", "XLY",
    "XLP", "XLB", "XLRE", "XLC", "TQQQ", "SQQQ", "SOXL", "SOXS", "GLD", "SLV", "TLT", "HYG",
    "LQD", "EEM", "EFA", "FXI", "KWEB", "ARKK", "XBI", "IBIT",
})

OLD_DIR_MAP = {
    "看多": "BULL",
    "看空": "BEAR",
    "中间": "MID",
    "不明": "UNKNOWN",
    "bull": "BULL",
    "bear": "BEAR",
    "mid": "MID",
    "pin": "NEUT",
    "neut": "NEUT",
    "unk": "UNKNOWN",
    "BULL": "BULL",
    "BEAR": "BEAR",
    "NEUT": "NEUT",
    "UNKNOWN": "UNKNOWN",
    "MID": "MID",
}

_CANCEL_REF_KEYS = (
    "orig_trade_id",
    "original_trade_id",
    "cancel_trade_id",
    "corrected_trade_id",
    "ref_trade_id",
    "orig_event_key",
    "original_event_key",
    "target_event_key",
    "target_trade_id",
)


def ticket_threshold_for(underlying: str) -> float:
    u = str(underlying or "").strip().upper()
    return OPT_MIN_INDEX_ETF if u in INDEX_ETF_TICKERS else OPT_MIN_STOCK


def _float(v: Any) -> float | None:
    return parse_strict_finite_float(v)


def _int(v: Any) -> int | None:
    return parse_strict_int(v)


def _et_time_to_ns(day: str, hhmmss: str) -> int | None:
    text = str(hhmmss or "").strip()
    if not text or not day:
        return None
    try:
        parts = text.split(":")
        hh = int(parts[0])
        mm = int(parts[1])
        sec_part = parts[2] if len(parts) > 2 else "0"
        if "." in sec_part:
            ss_s, frac_s = sec_part.split(".", 1)
            ss = int(ss_s)
            ns_frac = int((frac_s + "000000000")[:9])
        else:
            ss = int(sec_part)
            ns_frac = 0
        d = datetime.strptime(str(day)[:10], "%Y-%m-%d").date()
        dt = datetime(d.year, d.month, d.day, hh, mm, ss, 0, tzinfo=NY)
        epoch_sec = int(dt.astimezone(timezone.utc).timestamp())
        return epoch_sec * 1_000_000_000 + ns_frac
    except Exception:
        return None


def _ns_to_et_str(ns: int | None) -> str:
    if ns is None:
        return ""
    sec, rem = divmod(int(ns), 1_000_000_000)
    dt = datetime.fromtimestamp(sec, tz=timezone.utc).astimezone(NY)
    return f"{dt.strftime('%H:%M:%S')}.{rem // 1_000_000:03d}"


def _parse_hhmm(hhmm: str | None) -> time | None:
    if not hhmm:
        return None
    parts = str(hhmm).strip().split(":")
    hh = int(parts[0])
    mm = int(parts[1]) if len(parts) > 1 else 0
    ss = int(parts[2]) if len(parts) > 2 else 0
    return time(hh, mm, ss)


def load_causal_spot_timeline(data_root: Path, day: str) -> tuple[CausalSpotTimeline, dict[str, float]]:
    """Return `(causal_timeline, diagnostic_spots)`.

    Strict P0-2 causality invariant:
    - `causal_timeline` ONLY accepts independent timestamped intraday underlying observations proven
      available at `obs_ts <= execution_ts` (e.g., an explicit `underlying_quotes/<day>` table if
      ever archived). It NEVER ingests `option_tickets/<day>.csv` (whose `现价` may use full-day
      SPX/NDX parity_ratio medians or latest-price fallback), NEVER ingests same-day EOD `kline`
      Close, and NEVER ingests un-timestamped `live/latest.csv`.
    - `diagnostic_spots` holds prior-day kline closes and diagnostic ticket prices strictly for
      G02 display bucketing (NEVER passed into G03 `Print.spot` or Delta calculations).
    """
    day = str(day)[:10]
    timeline = CausalSpotTimeline()
    diag_spots: dict[str, float] = {}

    # Prior trading day kline Close (strictly date < day): diagnostic-only reference
    kline_dir = data_root / "kline"
    if kline_dir.is_dir():
        for csv_path in kline_dir.glob("*.csv"):
            t = csv_path.stem.upper()
            try:
                lines = csv_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if len(lines) < 2:
                    continue
                hdr = lines[0].split(",")
                c_idx = hdr.index("Close") if "Close" in hdr else -1
                if c_idx < 0:
                    continue
                for ln in reversed(lines[1:]):
                    cols = ln.split(",")
                    if len(cols) > c_idx and cols[0][:10] < day:
                        px = _float(cols[c_idx])
                        if px and px > 0:
                            diag_spots[t] = px
                            break
            except Exception:
                continue

    # Diagnostic-only fallback from option_tickets (NEVER inserted into CausalSpotTimeline!)
    tickets_csv = data_root / "option_tickets" / f"{day}.csv"
    if tickets_csv.is_file():
        with tickets_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                if str(row.get("日期") or day)[:10] != day:
                    continue
                t = str(row.get("代码") or "").strip().upper()
                px = _float(row.get("现价"))
                if t and px and px > 0 and t not in diag_spots:
                    diag_spots[t] = px

    return timeline, diag_spots


def _index_csv_old_labels(data_root: Path, day: str, *, include_market: bool = True) -> dict[tuple, list[dict[str, Any]]]:
    """Index original recorded CSV labels as collision-preserving lists (never overwrites collisions)."""
    buckets: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    paths = [data_root / "option_trades" / f"{day}.csv"]
    if include_market:
        paths.append(data_root / "option_market" / f"{day}.csv")
    for cp in paths:
        if not cp.is_file():
            continue
        with cp.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh), start=1):
                sym = str(row.get("合约") or "").strip()
                ts_ns = _et_time_to_ns(day, row.get("时间") or "")
                px = _float(row.get("价格")) or 0.0
                sz = _int(row.get("张数")) or 0
                raw_dir = str(row.get("推断方向") or "").strip()
                if sym and ts_ns is not None:
                    buckets[(sym, ts_ns // 1_000_000, round(px, 4), sz)].append({
                        "direction": OLD_DIR_MAP.get(raw_dir, "UNKNOWN") if raw_dir else "OLD_UNAVAILABLE",
                        "source": cp.parent.name,
                        "row_id": f"{cp.parent.name}:{day}:{idx}",
                        "multi": str(row.get("组合单") or "").strip() in {"是", "True", "true", "1"},
                    })
    return buckets


def _resolve_old_label_from_bucket(
    rec: dict[str, Any],
    csv_buckets: dict[tuple, list[dict[str, Any]]],
) -> tuple[str, str, str, bool]:
    """Return `(old_direction, old_match_status, old_source, old_multi)` without fabricating labels."""
    for k in ("old_direction", "ocim_direction", "saved_direction"):
        val = rec.get(k)
        if val is not None and str(val).strip() != "":
            mapped = OLD_DIR_MAP.get(str(val).strip(), str(val).strip().upper())
            return mapped, "RECORD_SAVED", str(rec.get("old_source") or rec.get("source") or "record"), bool(rec.get("old_multi") or rec.get("multi"))

    sym = str(rec.get("symbol") or "")
    ts_ns = _int(rec.get("execution_ts"))
    px = _float(rec.get("price")) or 0.0
    sz = _int(rec.get("size")) or 0
    if sym and ts_ns is not None:
        hits = csv_buckets.get((sym, ts_ns // 1_000_000, round(px, 4), sz), [])
        if len(hits) == 1:
            return hits[0]["direction"], "CSV_UNIQUE_MATCH", hits[0]["source"], bool(hits[0]["multi"])
        if len(hits) > 1:
            uniq_dirs = {h["direction"] for h in hits}
            any_multi = any(h["multi"] for h in hits)
            if len(uniq_dirs) == 1:
                return next(iter(uniq_dirs)), "CSV_COLLISION_SAME_LABEL", hits[0]["source"], any_multi
            return "OLD_AMBIGUOUS", "AMBIGUOUS_COLLISION", "collision", any_multi

    return "OLD_UNAVAILABLE", "OLD_UNAVAILABLE", "none", False


def load_day_records(
    data_root: Path,
    day: str,
    *,
    prefer_ocim: bool = True,
    include_market: bool = True,
) -> tuple[list[dict[str, Any]], str, str]:
    """Load option trades read-only from sqrc-data.

    Returns `(records, format_name, data_completeness)`:
    - `format_name`: `"ocim01"` or `"option_trades_csv"`
    - `data_completeness`: `"OCIM01_ARCHIVE"` or `"INCOMPLETE_CSV_FALLBACK"`
    """
    day = str(day)[:10]
    ocim_dir = data_root / "option_ocim_trades"
    if prefer_ocim and list_day_table_paths(ocim_dir, day):
        raw_rows = read_day_table(ocim_dir, day)
        csv_buckets = _index_csv_old_labels(data_root, day, include_market=include_market)
        records: list[dict[str, Any]] = []
        for idx, r in enumerate(raw_rows):
            sym = str(r.get("symbol") or "")
            ts_ns = _int(r.get("execution_ts"))
            und = str(r.get("underlying") or "").upper()
            if not und and sym:
                spec = parse_contract(sym)
                und = str(spec.get("root") or "").upper()
            old_dir, old_status, old_src, old_multi = _resolve_old_label_from_bucket(r, csv_buckets)
            rec = dict(r)
            rec["underlying"] = und
            rec["old_direction"] = old_dir
            rec["old_match_status"] = old_status
            rec["old_source"] = old_src
            rec["old_multi"] = old_multi
            rec["print_id"] = str(r.get("event_key") or f"OCIM-{idx:07d}")
            rec["trade_time_et"] = _ns_to_et_str(ts_ns)
            rec["session_date"] = str(r.get("session_date") or day)
            records.append(rec)
        return records, "ocim01", "OCIM01_ARCHIVE"

    csv_paths = [data_root / "option_trades" / f"{day}.csv"]
    if include_market:
        mkt = data_root / "option_market" / f"{day}.csv"
        if mkt.is_file():
            csv_paths.append(mkt)
    records = []
    idx = 0
    for cp in csv_paths:
        if not cp.is_file():
            continue
        with cp.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                idx += 1
                sym = str(row.get("合约") or "").strip()
                spec = parse_contract(sym)
                und = str(row.get("代码") or spec.get("root") or "").strip().upper()
                right_raw = str(row.get("类型") or "").strip()
                right = "C" if right_raw in {"看涨", "C", "Call"} else "P" if right_raw in {"看跌", "P", "Put"} else spec.get("right")
                ts_ns = _et_time_to_ns(day, row.get("时间") or "")
                q_time_s = str(row.get("报价时间") or "").strip()
                q_delay = _float(row.get("报价延迟ms"))
                q_ns = _et_time_to_ns(day, q_time_s) if q_time_s else None
                if q_ns is None and ts_ns is not None and q_delay is not None:
                    q_ns = ts_ns + int(round(q_delay * 1_000_000))
                codes = str(row.get("条件码") or "").strip()
                how = str(row.get("成交方式") or "").strip()
                multi = str(row.get("组合单") or "").strip() in {"是", "True", "true", "1"} or bool(set(codes) & (MULTI_LEG_CODES | STOCK_TIED_CODES))
                px = _float(row.get("价格")) or 0.0
                sz = _int(row.get("张数")) or 0
                prem = _float(row.get("成交额"))
                if prem is None:
                    prem = abs(px * sz * 100.0)
                bid = _float(row.get("买价"))
                ask = _float(row.get("卖价"))
                raw_old = str(row.get("推断方向") or "").strip()
                old_dir = OLD_DIR_MAP.get(raw_old, "OLD_UNAVAILABLE") if raw_old else "OLD_UNAVAILABLE"
                flags = parse_condition_flags(codes, (how,))
                if multi:
                    flags["multi_leg"] = True
                records.append({
                    "print_id": f"CSV-{cp.parent.name}-{idx:07d}",
                    "event_key": f"csv:{day}:{idx}:{sym}:{ts_ns}",
                    "source": cp.parent.name,
                    "session_date": day,
                    "trade_time_et": str(row.get("时间") or "").strip(),
                    "underlying": und,
                    "symbol": sym,
                    "root": spec.get("root") or und,
                    "expiry": str(row.get("到期") or spec.get("expiry") or ""),
                    "strike": _float(row.get("行权价")) or spec.get("strike") or 0.0,
                    "right": right or "",
                    "multiplier": spec.get("multiplier") or 100.0,
                    "price": px,
                    "size": sz,
                    "premium": prem,
                    "execution_ts": ts_ns,
                    "condition": codes,
                    "condition_flags": flags,
                    "how": how,
                    "multi": multi,
                    "old_multi": multi,
                    "bid": bid,
                    "ask": ask,
                    "quote_ts": q_ns,
                    "quote_delay_ms_csv": q_delay,
                    "daily_volume": _int(row.get("当日总量")),
                    "old_direction": old_dir,
                    "old_match_status": "CSV_NATIVE_ROW" if old_dir != "OLD_UNAVAILABLE" else "OLD_UNAVAILABLE",
                    "old_source": cp.parent.name,
                    "quote_source": "csv_recorded" if bid is not None and ask is not None else "none",
                })
    return records, "option_trades_csv", "INCOMPLETE_CSV_FALLBACK"


def _extract_ref_ids(rec: dict[str, Any]) -> list[tuple[str, str]]:
    """Extract candidate target identifiers referenced by a cancel or correction message."""
    refs: list[tuple[str, str]] = []
    sym = str(rec.get("symbol") or "").strip()
    for k in _CANCEL_REF_KEYS:
        val = rec.get(k)
        if val is not None and str(val).strip() != "":
            s = str(val).strip()
            refs.append(("id", s))
            if sym:
                refs.append(("sym_id", f"{sym}|{s}"))
    tid = rec.get("trade_id")
    if tid is not None and str(tid).strip() != "":
        s = str(tid).strip()
        if sym:
            refs.append(("sym_id", f"{sym}|{s}"))
        refs.append(("tid", s))
    return refs


def clean_raw_events(records: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter duplicates/invalid rows AND revoke/replace original trades referenced by cancel/corrections.

    - If a cancel message references a trade ID / event_key present in the stream, BOTH the cancel
      message AND the referenced original trade are excluded (`revoked_original_by_cancel`).
    - If a correction message references an existing trade ID / event_key, the original trade is
      revoked (`revoked_original_by_correction`), and if the correction carries explicit replacement
      fields (`corrected_price` / `replacement_price` > 0), a clean replacement record is emitted.
    - If a cancel or correction has NO resolvable target in the stream, it is counted under
      `unresolved_cancels` / `unresolved_corrections` and `clean_truth_status` is explicitly marked
      `"UNRESOLVED_CANCEL_CORRECTION"` (never claiming clean ground truth).
    """
    raw_list = list(records)
    excluded: Counter[str] = Counter()

    # Pass 1: index normal trade records by event_key, print_id, trade_id, and (symbol, trade_id)
    normal_indices: list[int] = []
    cancel_indices: list[int] = []
    correction_indices: list[int] = []
    id_to_indices: dict[tuple[str, str], list[int]] = defaultdict(list)

    for idx, rec in enumerate(raw_list):
        flags = rec.get("condition_flags") or {}
        if rec.get("is_cancel") or flags.get("cancel"):
            cancel_indices.append(idx)
            continue
        if rec.get("is_correction") or flags.get("correction"):
            correction_indices.append(idx)
            continue
        normal_indices.append(idx)
        sym = str(rec.get("symbol") or "").strip()
        for k in ("event_key", "print_id", "trade_id"):
            v = rec.get(k)
            if v is not None and str(v).strip() != "":
                s = str(v).strip()
                id_to_indices[("id", s)].append(idx)
                if k == "trade_id":
                    id_to_indices[("tid", s)].append(idx)
                    if sym:
                        id_to_indices[("sym_id", f"{sym}|{s}")].append(idx)
                elif sym:
                    id_to_indices[("sym_id", f"{sym}|{s}")].append(idx)

    revoked_indices: set[int] = set()
    replacements: list[dict[str, Any]] = []
    unresolved_cancels = 0
    unresolved_corrections = 0
    revoked_by_cancel = 0
    revoked_by_correction = 0
    replaced_by_correction = 0

    for c_idx in cancel_indices:
        excluded["cancel_msg"] += 1
        rec = raw_list[c_idx]
        matched: set[int] = set()
        for ref in _extract_ref_ids(rec):
            for target_idx in id_to_indices.get(ref, ()):
                if target_idx not in revoked_indices:
                    matched.add(target_idx)
        if matched:
            revoked_indices.update(matched)
            revoked_by_cancel += len(matched)
            excluded["revoked_original_by_cancel"] += len(matched)
        else:
            unresolved_cancels += 1

    for corr_idx in correction_indices:
        excluded["correction_msg"] += 1
        rec = raw_list[corr_idx]
        matched = set()
        for ref in _extract_ref_ids(rec):
            for target_idx in id_to_indices.get(ref, ()):
                if target_idx not in revoked_indices:
                    matched.add(target_idx)
        if matched:
            revoked_indices.update(matched)
            revoked_by_correction += len(matched)
            excluded["revoked_original_by_correction"] += len(matched)
            # Emit replacement if correction carries explicit replacement price/size
            rep_px = _float(rec.get("corrected_price") if rec.get("corrected_price") is not None else rec.get("replacement_price"))
            rep_sz = _int(rec.get("corrected_size") if rec.get("corrected_size") is not None else rec.get("replacement_size"))
            if rep_px is not None and rep_px > 0:
                base_orig = dict(raw_list[min(matched)])
                base_orig["price"] = rep_px
                if rep_sz is not None and rep_sz > 0:
                    base_orig["size"] = rep_sz
                base_orig["is_correction"] = False
                base_orig["is_cancel"] = False
                if isinstance(base_orig.get("condition_flags"), dict):
                    cf = dict(base_orig["condition_flags"])
                    cf["correction"] = False
                    cf["cancel"] = False
                    base_orig["condition_flags"] = cf
                base_orig["corrected_from_event_key"] = base_orig.get("event_key")
                base_orig["event_key"] = f"{base_orig.get('event_key')}:corrected:{corr_idx}"
                base_orig["print_id"] = str(base_orig["event_key"])
                replacements.append(base_orig)
                replaced_by_correction += 1
        else:
            unresolved_corrections += 1

    # Pass 2: deduplicate and validate remaining active records (+ replacements)
    kept: list[dict[str, Any]] = []
    seen_event_keys: set[str] = set()
    candidates = [raw_list[i] for i in normal_indices if i not in revoked_indices] + replacements

    for rec in candidates:
        if rec.get("is_duplicate"):
            excluded["duplicate_flag"] += 1
            continue
        ek = rec.get("event_key")
        if ek:
            ek_s = str(ek)
            if ek_s in seen_event_keys:
                excluded["duplicate_event_key"] += 1
                continue
            seen_event_keys.add(ek_s)
        ts_ns = _int(rec.get("execution_ts"))
        px = _float(rec.get("price"))
        sz = _int(rec.get("size"))
        if ts_ns is None or px is None or px <= 0 or sz is None or sz <= 0:
            excluded["invalid_trade_fields"] += 1
            continue
        kept.append(rec)

    truth_status = (
        "UNRESOLVED_CANCEL_CORRECTION"
        if (unresolved_cancels > 0 or unresolved_corrections > 0)
        else "CLEAN"
    )
    summary = {
        "input_records": len(raw_list),
        "valid_kept": len(kept),
        "excluded_total": sum(excluded.values()),
        "excluded_breakdown": dict(excluded),
        "revoked_original_by_cancel": revoked_by_cancel,
        "revoked_original_by_correction": revoked_by_correction,
        "replaced_by_correction": replaced_by_correction,
        "unresolved_cancels": unresolved_cancels,
        "unresolved_corrections": unresolved_corrections,
        "clean_truth_status": truth_status,
    }
    return kept, summary


def filter_records(
    records: Iterable[dict[str, Any]],
    *,
    tickers: Iterable[str] | None = None,
    start_et: str | None = None,
    end_et: str | None = None,
    buffer_ms: int = 0,
) -> list[dict[str, Any]]:
    """Filter normalized records by underlying tickers and ET window (with optional ±buffer_ms)."""
    want = {str(t).strip().upper() for t in (tickers or ()) if str(t).strip()}
    t_start = _parse_hhmm(start_et)
    t_end = _parse_hhmm(end_et)
    out: list[dict[str, Any]] = []
    for rec in records:
        if want and str(rec.get("underlying") or "").upper() not in want:
            continue
        if t_start is not None or t_end is not None:
            ns = _int(rec.get("execution_ts"))
            if ns is None:
                continue
            sec = ns // 1_000_000_000
            dt_et = datetime.fromtimestamp(sec, tz=timezone.utc).astimezone(NY)
            d = dt_et.date()
            if t_start is not None:
                s_ns = int(datetime.combine(d, t_start, tzinfo=NY).astimezone(timezone.utc).timestamp()) * 1_000_000_000 - buffer_ms * 1_000_000
                if ns < s_ns:
                    continue
            if t_end is not None:
                e_ns = int(datetime.combine(d, t_end, tzinfo=NY).astimezone(timezone.utc).timestamp()) * 1_000_000_000 + buffer_ms * 1_000_000
                if ns > e_ns:
                    continue
        out.append(rec)
    return out


def _is_verified_stock_leg(rec: dict[str, Any], right: str) -> bool:
    """Return True ONLY for an actual equity/stock leg, NEVER for a stock-tied option contract."""
    if right == "S":
        return True
    ac = str(rec.get("asset_class") or rec.get("leg_type") or "").strip().lower()
    return ac in {"stock", "equity", "share"} and right not in {"C", "P"}


def _records_to_prints(
    records: list[dict[str, Any]],
    *,
    spot_timeline: CausalSpotTimeline | None = None,
    max_age_ms: float = QUOTE_AGE_MS,
) -> tuple[list[Print], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Convert cleaned records into strictly causal OCIM V3 `Print` objects.

    - Quotes are gated via `evaluate_causal_quote` BEFORE populating `Print.bid/ask/quote_ts_ns`.
    - Spot is resolved strictly causally via `resolve_causal_spot` (independent `spot_asof <= execution_ts`).
    - Greeks are gated via `evaluate_causal_greeks` (never fabricates `greeks_asof`).
    - `stock_leg` on `Print` is ONLY True for verified stock legs (`right == "S"`), NOT for option
      contracts carrying the OPRA `stock_tied` condition code (which stays in `causal_meta["stock_tied"]`).
    - Adjacent tick `prev_price` maintains O(1) exact timestamp-batched `(last_px, prev_diff_px)` per
      contract so arbitrary streaks of equal-price trades NEVER evict the earlier different price.
    """
    ordered = sorted(records, key=lambda r: (_int(r.get("execution_ts")) or 0, str(r.get("print_id") or "")))
    # Per symbol: [pending_ts_ns, pending_distinct_prices, committed_last_px, committed_prev_diff_px]
    tick_state: dict[str, list[Any]] = {}

    prints: list[Print] = []
    rec_by_id: dict[str, dict[str, Any]] = {}
    causal_meta: dict[str, dict[str, Any]] = {}

    for i, r in enumerate(ordered):
        pid = str(r.get("print_id") or f"P{i:07d}")
        sym = str(r.get("symbol") or "")
        und = str(r.get("underlying") or "").upper()
        right = str(r.get("right") or "").upper()
        ts_ns = _int(r.get("execution_ts")) or 0
        px = _float(r.get("price")) or 0.0
        sz = _int(r.get("size")) or 0
        flags = r.get("condition_flags") or {}
        codes = str(r.get("condition") or "")
        stock_tied_cond = bool(flags.get("stock_tied") or r.get("stock_tied") or (set(codes) & STOCK_TIED_CODES))
        is_stock_leg = _is_verified_stock_leg(r, right)
        multi = bool(r.get("multi") or flags.get("multi_leg") or stock_tied_cond)

        # Unbounded O(1) strictly-earlier DIFFERENT-price tick tracker (no 32/16 list truncation)
        prev_px: float | None = None
        if ts_ns > 0 and px > 0 and sym:
            st = tick_state.get(sym)
            if st is None:
                tick_state[sym] = [ts_ns, [px], None, None]
                last_px, prev_diff_px = None, None
            else:
                p_ts, p_prices, last_px, prev_diff_px = st
                if ts_ns > p_ts:
                    for old_p in p_prices:
                        if last_px is None:
                            last_px = old_p
                        elif old_p != last_px:
                            prev_diff_px = last_px
                            last_px = old_p
                    tick_state[sym] = [ts_ns, [px], last_px, prev_diff_px]
                else:
                    if not p_prices or p_prices[-1] != px:
                        p_prices.append(px)
            if last_px is not None and last_px != px:
                prev_px = last_px
            elif prev_diff_px is not None and prev_diff_px != px:
                prev_px = prev_diff_px

        # Unified strict causal gates (G02 == G03)
        q_check = evaluate_causal_quote(r, max_age_ms=max_age_ms)
        g_check = evaluate_causal_greeks(r)
        spot, spot_src = resolve_causal_spot(r, spot_timeline)

        p = Print(
            print_id=pid,
            underlying=und,
            symbol=sym,
            expiry=str(r.get("expiry") or ""),
            strike=_float(r.get("strike")) or 0.0,
            right=right,
            size=sz,
            price=px,
            ts_ns=ts_ns,
            multiplier=1.0 if is_stock_leg else (_float(r.get("multiplier")) or 100.0),
            settlement=str(r.get("settlement") or "PM"),
            condition=str(r.get("how") or ""),
            codes=codes,
            multi=multi,
            native_combo_id=r.get("native_complex_id"),
            native_combo_id_verified=bool(r.get("native_complex_id_available")),
            exchange=r.get("exchange"),
            bid=q_check.bid if q_check.ok else None,
            ask=q_check.ask if q_check.ok else None,
            quote_ts_ns=q_check.quote_ts if q_check.ok else None,
            iv=g_check.iv,
            delta=g_check.delta,
            greeks_asof_ns=g_check.greeks_asof_ns,
            greeks_source=g_check.greeks_source,
            spot=spot,
            stock_leg=is_stock_leg,
            prev_price=prev_px,
        )
        prints.append(p)
        rec_by_id[pid] = r
        causal_meta[pid] = {
            "quote_ok": q_check.ok,
            "quote_reason": q_check.reason,
            "quote_source": q_check.quote_source,
            "causal_tier": q_check.causal_tier,
            "realtime_causal_verified": q_check.realtime_causal_verified,
            "diagnostic_rejected_quote": q_check.diagnostic_rejected_quote,
            "greeks_reason": g_check.reason,
            "spot_source": spot_src,
            "stock_tied": stock_tied_cond,
            "is_verified_stock_leg": is_stock_leg,
            "prev_tick_price": prev_px,
        }
    return prints, rec_by_id, causal_meta


def _strategy_display(clf: Classification, group: PairGroup) -> str:
    st = clf.structure_type
    if st == "VERTICAL" and len(group.prints) == 2:
        right = group.prints[0].right
        if clf.direction_label == "BULL":
            return "Bull Call Spread" if right == "C" else "Bull Put Spread"
        if clf.direction_label == "BEAR":
            return "Bear Call Spread" if right == "C" else "Bear Put Spread"
        return "Call Vertical (Unresolved)" if right == "C" else "Put Vertical (Unresolved)"
    if st == "SYNTHETIC":
        if clf.direction_label == "BULL":
            return "Synthetic Long"
        if clf.direction_label == "BEAR":
            return "Synthetic Short"
        return "Synthetic (Unresolved)"
    if st == "CALENDAR":
        if len(group.prints) == 2 and group.prints[0].expiry != group.prints[1].expiry:
            return "Calendar Spread / Potential Roll"
        return "Calendar Spread"
    return st


def _allocated_notional(group: PairGroup) -> float:
    """Compute ticket gross notional strictly from allocated leg quantities.

    P0-1 invariant: ONLY verified stock legs (`p.right == "S"` or `p.stock_leg` which is only set
    for verified stock legs) use 1-share multiplier; option legs with `stock_tied` condition use
    their contract multiplier (`100.0`).
    """
    by_id = {p.print_id: p for p in group.prints}
    total = 0.0
    for alloc in group.allocations:
        p = by_id.get(alloc.print_id)
        if p is None:
            continue
        is_stock = (p.right == "S") or (p.stock_leg and p.right not in {"C", "P"})
        shares = 1.0 if is_stock else p.multiplier
        total += abs(float(alloc.quantity) * float(p.price) * float(shares))
    return total


def _authentic_old_baseline(group: PairGroup, rec_by_id: dict[str, dict[str, Any]]) -> tuple[str, str, list[str]]:
    """Return `(old_direction, old_match_status, old_leg_directions)` without fabricating baselines.

    P1-4 invariant: ONLY true `STANDALONE` non-multi single-leg orders confirmed as standalone in
    the old record qualify as `COMPARABLE_SINGLE`. Single-leg combo remnants (`COMBO_LEG`) are
    explicitly marked `NON_COMPARABLE_COMBO_LEG`.
    """
    leg_dirs: list[str] = []
    leg_statuses: list[str] = []
    for p in group.prints:
        r = rec_by_id.get(p.print_id) or {}
        d = str(r.get("old_direction") or "OLD_UNAVAILABLE")
        st = str(r.get("old_match_status") or ("OLD_UNAVAILABLE" if d == "OLD_UNAVAILABLE" else "RECORD_SAVED"))
        leg_dirs.append(d)
        leg_statuses.append(st)

    if any(d == "OLD_AMBIGUOUS" or st == "AMBIGUOUS_COLLISION" for d, st in zip(leg_dirs, leg_statuses)):
        return "OLD_AMBIGUOUS", "AMBIGUOUS", leg_dirs
    if all(d == "OLD_UNAVAILABLE" for d in leg_dirs):
        return "OLD_UNAVAILABLE", "OLD_UNAVAILABLE", leg_dirs

    if len(group.prints) == 1:
        p0 = group.prints[0]
        r0 = rec_by_id.get(p0.print_id) or {}
        if group.kind == "STANDALONE" and not p0.multi and not r0.get("multi") and not r0.get("old_multi"):
            return leg_dirs[0], "COMPARABLE_SINGLE", leg_dirs
        return "LEG_LEVEL_ONLY", "NON_COMPARABLE_COMBO_LEG", leg_dirs

    return "LEG_LEVEL_ONLY", "NON_COMPARABLE_LEG_ONLY", leg_dirs


def reevaluate_orders(
    records: list[dict[str, Any]],
    *,
    spot_timeline: CausalSpotTimeline | None = None,
    quote_age_ms: float = QUOTE_AGE_MS,
    start_et: str | None = None,
    end_et: str | None = None,
    tickers: Iterable[str] | None = None,
    apply_ticket_threshold: bool = True,
    data_completeness: str = "OCIM01_ARCHIVE",
) -> dict[str, Any]:
    """Run independent strictly-causal OCIM V3 re-evaluation."""
    cleaned, cleaning_summary = clean_raw_events(records)
    prints, rec_by_id, causal_meta = _records_to_prints(
        cleaned, spot_timeline=spot_timeline, max_age_ms=quote_age_ms
    )
    all_groups = pair_prints(prints)
    conservation = conservation_report(prints, all_groups)
    conservation_violations = {k: v for k, v in conservation.items() if v != 0}

    want_tickers = {str(t).strip().upper() for t in (tickers or ()) if str(t).strip()}
    t_start = _parse_hhmm(start_et)
    t_end = _parse_hhmm(end_et)

    def _in_window(g: PairGroup) -> bool:
        if not g.prints:
            return False
        und = g.prints[0].underlying.upper()
        if want_tickers and und not in want_tickers:
            return False
        ts_ns = max(p.ts_ns for p in g.prints)
        if t_start is not None or t_end is not None:
            et_t = datetime.fromtimestamp(ts_ns // 1_000_000_000, tz=timezone.utc).astimezone(NY).time()
            if t_start is not None and et_t < t_start:
                return False
            if t_end is not None and et_t > t_end:
                return False
        return True

    window_groups = [g for g in all_groups if _in_window(g)]
    pre_filter_groups = len(window_groups)
    pre_filter_legs = sum(len(g.prints) for g in window_groups)
    pre_filter_notional = sum(_allocated_notional(g) for g in window_groups)

    kept_groups: list[PairGroup] = []
    dropped_below_threshold = 0
    for g in window_groups:
        alloc_notional = _allocated_notional(g)
        und = g.prints[0].underlying if g.prints else ""
        if apply_ticket_threshold and alloc_notional < ticket_threshold_for(und):
            dropped_below_threshold += 1
            continue
        kept_groups.append(g)

    comparisons: list[dict[str, Any]] = []
    strategy_counts: Counter[str] = Counter()
    old_dir_counts: Counter[str] = Counter()
    new_dir_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    causal_reject_counts: Counter[str] = Counter()
    causal_tier_counts: Counter[str] = Counter()
    by_ticker_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "orders": 0,
        "legs": 0,
        "gross_premium": 0.0,
        "bull_notional": 0.0,
        "bear_notional": 0.0,
        "neut_notional": 0.0,
        "unknown_notional": 0.0,
        "net_delta_known": 0.0,
        "dollar_delta_known": 0.0,
        "comparable_orders": 0,
        "old_identified_comparable": 0,
        "new_identified": 0,
        "newly_identified_comparable": 0,
        "disagreements_comparable": 0,
    })

    total_orders = 0
    total_legs = 0
    total_notional = 0.0
    comparable_orders = 0
    comparable_notional = 0.0
    old_id_comp = 0
    old_id_comp_notional = 0.0
    new_id_orders = 0
    new_id_notional = 0.0
    new_id_legs = 0
    single_orders = 0
    single_id_orders = 0
    single_notional = 0.0
    single_id_notional = 0.0
    combo_orders = 0
    combo_id_orders = 0
    combo_notional = 0.0
    combo_id_notional = 0.0
    newly_id_comp = 0
    disagreements_comp = 0
    direction_changed_comp = 0
    min_et_ns: int | None = None
    max_et_ns: int | None = None

    for g in kept_groups:
        clf = classify_group(g, quote_age_ms=quote_age_ms)
        total_orders += 1
        total_legs += len(g.prints)
        alloc_notional = _allocated_notional(g)
        total_notional += alloc_notional

        und = g.prints[0].underlying if g.prints else ""
        ts_ns = max((p.ts_ns for p in g.prints), default=0)
        if ts_ns > 0:
            min_et_ns = ts_ns if min_et_ns is None else min(min_et_ns, ts_ns)
            max_et_ns = ts_ns if max_et_ns is None else max(max_et_ns, ts_ns)

        old_dir, old_status, old_leg_dirs = _authentic_old_baseline(g, rec_by_id)

        # P0-1 stock_tied option leg guard: missing stock leg stays UNKNOWN with full option notional preserved
        has_stock_tied_cond = any(causal_meta.get(p.print_id, {}).get("stock_tied") for p in g.prints)
        has_verified_stock = any(causal_meta.get(p.print_id, {}).get("is_verified_stock_leg") for p in g.prints)
        if has_stock_tied_cond and not has_verified_stock:
            new_dir = "UNKNOWN"
            structure_code = "STOCK_TIED"
            strategy_name = "STOCK_TIED"
            econ_class = "POTENTIAL_HEDGE_STOCK_TIED"
            direction_evidence = "UNKNOWN|grade=U|stock_tied_missing_stock_leg"
            confidence = 0.0
            unknown_reason = "STOCK_TIED_MISSING_STOCK_LEG"
            net_debit_credit = None
            net_delta = None
            delta_lower = None
            delta_upper = None
            dollar_delta = None
        else:
            new_dir = clf.direction_label
            structure_code = clf.structure_type
            strategy_name = _strategy_display(clf, g)
            direction_evidence = f"{clf.direction_source}|grade={clf.evidence_grade}|vol={clf.volatility_label}"
            confidence = clf.direction_confidence
            net_debit_credit = None if clf.net_debit_credit is None else round(clf.net_debit_credit, 2)
            net_delta = None if clf.net_delta is None else round(clf.net_delta, 2)
            delta_lower = None if clf.delta_lower is None else round(clf.delta_lower, 2)
            delta_upper = None if clf.delta_upper is None else round(clf.delta_upper, 2)
            dollar_delta = None if clf.dollar_delta is None else round(clf.dollar_delta, 2)
            if clf.financing_candidate or clf.structure_type == "BOX":
                econ_class = "FINANCING_BOX"
            elif clf.structure_type == "STOCK_TIED":
                econ_class = "POTENTIAL_HEDGE_STOCK_TIED"
            elif clf.structure_type == "CALENDAR":
                econ_class = "ROLL_OR_CALENDAR"
            elif clf.volatility_label in {"LONG_VOL", "SHORT_VOL"}:
                econ_class = f"VOLATILITY_{clf.volatility_label}"
            elif new_dir == "NEUT":
                econ_class = "TRUE_NEUTRAL"
            elif new_dir in {"BULL", "BEAR"}:
                econ_class = "DIRECTIONAL"
            else:
                econ_class = "UNRESOLVED"
            unknown_reason = ""

        # Track upstream causal rejections and quote verification tiers
        leg_causal_reasons = []
        leg_tiers = []
        for p in g.prints:
            cm = causal_meta.get(p.print_id, {})
            tier = cm.get("causal_tier") or "UNUSABLE"
            causal_tier_counts[tier] += 1
            leg_tiers.append(tier)
            if not cm.get("quote_ok"):
                qr = cm.get("quote_reason") or "MISSING_QUOTE"
                causal_reject_counts[qr] += 1
                leg_causal_reasons.append(qr)

        is_single = g.kind == "STANDALONE" and len(g.prints) == 1 and not has_stock_tied_cond
        new_resolved = new_dir in {"BULL", "BEAR", "NEUT"}
        if is_single:
            single_orders += 1
            single_notional += alloc_notional
            if new_resolved:
                single_id_orders += 1
                single_id_notional += alloc_notional
        else:
            combo_orders += 1
            combo_notional += alloc_notional
            if new_resolved:
                combo_id_orders += 1
                combo_id_notional += alloc_notional

        if new_resolved:
            new_id_orders += 1
            new_id_notional += alloc_notional
            new_id_legs += len(g.prints)

        is_comparable = old_status == "COMPARABLE_SINGLE"
        old_resolved = is_comparable and old_dir in {"BULL", "BEAR", "NEUT"}
        newly_id = False
        disagreement = False
        disagreement_reason = ""
        changed = False

        if is_comparable:
            comparable_orders += 1
            comparable_notional += alloc_notional
            if old_resolved:
                old_id_comp += 1
                old_id_comp_notional += alloc_notional
            newly_id = (not old_resolved) and new_resolved
            if newly_id:
                newly_id_comp += 1
            if old_resolved and new_resolved and old_dir != new_dir:
                disagreement = True
                disagreement_reason = f"DIRECTION_FLIP:{old_dir}->{new_dir}"
            elif old_resolved and not new_resolved:
                disagreement = True
                disagreement_reason = f"OLD_LABEL_UNSUPPORTED_BY_CAUSAL_EVIDENCE:{old_dir}->UNKNOWN({unknown_reason or clf.reason_code})"
            if disagreement:
                disagreements_comp += 1
            changed = old_dir != new_dir
            if changed:
                direction_changed_comp += 1

        strategy_counts[strategy_name] += 1
        old_dir_counts[old_dir] += 1
        new_dir_counts[new_dir] += 1
        if not new_resolved:
            if not unknown_reason:
                unknown_reason = clf.reason_code or "UNKNOWN"
                if unknown_reason in {"SINGLE_LEG_UNCONFIRMED", "MISSING_QUOTE"} and leg_causal_reasons:
                    unknown_reason = leg_causal_reasons[0]
            reason_counts[unknown_reason] += 1

        alloc_by_pid = {a.print_id: a.quantity for a in g.allocations}
        leg_desc = " + ".join(
            f"{p.symbol}({alloc_by_pid.get(p.print_id, p.size)}/{p.size}x@{p.price:.2f}"
            + (f",b={p.bid:.2f}/a={p.ask:.2f}" if p.bid is not None and p.ask is not None else ",no_causal_ba")
            + (",stock_tied" if causal_meta.get(p.print_id, {}).get("stock_tied") else "")
            + ")"
            for p in g.prints
        )

        spot_sources = sorted({causal_meta.get(p.print_id, {}).get("spot_source", "MISSING_CAUSAL_SPOT") for p in g.prints})
        row = {
            "group_id": clf.group_id,
            "trade_time_et": _ns_to_et_str(ts_ns),
            "underlying": und,
            "leg_count": len(g.prints),
            "contract_and_legs": leg_desc,
            "strategy": strategy_name,
            "structure_code": structure_code,
            "economic_class": econ_class,
            "stock_tied_flag": has_stock_tied_cond,
            "notional": round(alloc_notional, 2),
            "net_debit_credit": net_debit_credit,
            "net_delta": net_delta,
            "delta_lower": delta_lower,
            "delta_upper": delta_upper,
            "dollar_delta": dollar_delta,
            "spot_sources": "|".join(spot_sources),
            "quote_causal_tiers": "|".join(sorted(set(leg_tiers))),
            "old_direction": old_dir,
            "old_match_status": old_status,
            "old_leg_directions": "|".join(old_leg_dirs),
            "new_direction": new_dir,
            "direction_evidence": direction_evidence,
            "confidence": confidence,
            "unknown_reason": unknown_reason,
            "direction_changed": changed,
            "newly_identified": newly_id,
            "evidence_conflict": disagreement,
            "conflict_reason": disagreement_reason,
            "quote_age_ms": None if clf.quote_age_ms is None else round(clf.quote_age_ms, 2),
            "classifier_version": clf.classifier_version,
        }
        comparisons.append(row)

        ts = by_ticker_stats[und]
        ts["orders"] += 1
        ts["legs"] += len(g.prints)
        ts["gross_premium"] += alloc_notional
        if new_dir == "BULL":
            ts["bull_notional"] += alloc_notional
        elif new_dir == "BEAR":
            ts["bear_notional"] += alloc_notional
        elif new_dir == "NEUT":
            ts["neut_notional"] += alloc_notional
        else:
            ts["unknown_notional"] += alloc_notional
        if net_delta is not None:
            ts["net_delta_known"] += float(net_delta)
        if dollar_delta is not None:
            ts["dollar_delta_known"] += float(dollar_delta)
        if is_comparable:
            ts["comparable_orders"] += 1
        if old_resolved:
            ts["old_identified_comparable"] += 1
        if new_resolved:
            ts["new_identified"] += 1
        if newly_id:
            ts["newly_identified_comparable"] += 1
        if disagreement:
            ts["disagreements_comparable"] += 1

    ticker_summary = {}
    for t, d in sorted(by_ticker_stats.items(), key=lambda kv: -kv[1]["gross_premium"]):
        ticker_summary[t] = {
            **d,
            "gross_premium": round(d["gross_premium"], 2),
            "bull_notional": round(d["bull_notional"], 2),
            "bear_notional": round(d["bear_notional"], 2),
            "neut_notional": round(d["neut_notional"], 2),
            "unknown_notional": round(d["unknown_notional"], 2),
            "net_delta_known": round(d["net_delta_known"], 2),
            "dollar_delta_known": round(d["dollar_delta_known"], 2),
        }

    return {
        "classifier_version": CLASSIFIER_VERSION,
        "production_weight": PRODUCTION_WEIGHT,
        "data_completeness": data_completeness,
        "apply_ticket_threshold": apply_ticket_threshold,
        "actual_time_range_et": {"start": _ns_to_et_str(min_et_ns), "end": _ns_to_et_str(max_et_ns)},
        "accuracy": "N/A",
        "accuracy_note": "识别覆盖率不等于真实准确率；在缺少交易所原生主动方真值前，准确率严格标注 N/A。",
        "conservation_ok": len(conservation_violations) == 0,
        "conservation_violations": conservation_violations,
        "cleaning_summary": cleaning_summary,
        "grouping_and_filter_diff": {
            "window_pre_filter_groups": pre_filter_groups,
            "window_pre_filter_legs": pre_filter_legs,
            "window_pre_filter_notional": round(pre_filter_notional, 2),
            "dropped_below_ticket_threshold_groups": dropped_below_threshold,
            "post_filter_groups": total_orders,
            "post_filter_legs": total_legs,
            "post_filter_notional": round(total_notional, 2),
        },
        "totals": {
            "raw_legs": total_legs,
            "orders": total_orders,
            "gross_notional": round(total_notional, 2),
            "raw_leg_identified_coverage": round(new_id_legs / total_legs, 4) if total_legs else None,
            "comparable_orders": comparable_orders,
            "comparable_notional": round(comparable_notional, 2),
            "old_identified_comparable": old_id_comp,
            "old_count_coverage_comparable": round(old_id_comp / comparable_orders, 4) if comparable_orders else None,
            "old_notional_coverage_comparable": round(old_id_comp_notional / comparable_notional, 4) if comparable_notional > 0 else None,
            "new_identified_orders": new_id_orders,
            "new_count_coverage": round(new_id_orders / total_orders, 4) if total_orders else None,
            "new_notional_coverage": round(new_id_notional / total_notional, 4) if total_notional > 0 else None,
            "single_leg_orders": single_orders,
            "single_leg_identified": single_id_orders,
            "single_leg_count_coverage": round(single_id_orders / single_orders, 4) if single_orders else None,
            "single_leg_notional_coverage": round(single_id_notional / single_notional, 4) if single_notional > 0 else None,
            "combo_orders": combo_orders,
            "combo_identified": combo_id_orders,
            "combo_count_coverage": round(combo_id_orders / combo_orders, 4) if combo_orders else None,
            "combo_notional_coverage": round(combo_id_notional / combo_notional, 4) if combo_notional > 0 else None,
            "newly_identified_comparable": newly_id_comp,
            "disagreements_comparable": disagreements_comp,
            "direction_changed_comparable": direction_changed_comp,
        },
        "causal_quote_rejections": dict(causal_reject_counts.most_common()),
        "causal_quote_tiers": dict(causal_tier_counts.most_common()),
        "strategy_counts": dict(strategy_counts.most_common()),
        "old_direction_counts": dict(old_dir_counts.most_common()),
        "new_direction_counts": dict(new_dir_counts.most_common()),
        "unknown_reasons": dict(reason_counts.most_common()),
        "by_ticker": ticker_summary,
        "comparisons": comparisons,
    }
