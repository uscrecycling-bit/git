"""G01: Option raw recording completeness checker (trades, quotes, risk & OI).

Read-only diagnostic module. Missing vendor fields remain explicitly flagged
with their Alpaca/OPRA boundary reason and are never fabricated.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

# G01 required field checklist grouped by domain.
# tuple: (canonical_name, ocim_keys, csv_keys, vendor_boundary)
G01_CHECKLIST: dict[str, tuple[tuple[str, tuple[str, ...], tuple[str, ...], str], ...]] = {
    "trade": (
        ("underlying", ("underlying",), ("代码",), "available"),
        ("contract_symbol", ("symbol",), ("合约",), "available"),
        ("right_call_put", ("right",), ("类型",), "available"),
        ("strike", ("strike",), ("行权价",), "available"),
        ("expiry", ("expiry",), ("到期",), "available"),
        ("multiplier", ("multiplier",), (), "standard_100_default_adjusted_unavailable"),
        ("price", ("price",), ("价格",), "available"),
        ("size", ("size",), ("张数",), "available"),
        ("notional_premium", ("premium",), ("成交额",), "available"),
        ("raw_trade_id", ("trade_id",), (), "alpaca_opra_often_null"),
        ("sequence", ("sequence",), (), "alpaca_opra_optional"),
        ("exchange", ("exchange",), (), "available_on_ws_rest_dropped_in_csv"),
        ("execution_ts", ("execution_ts",), ("时间",), "available_ns_in_ocim_ms_in_csv"),
        ("report_ts", ("report_ts",), (), "alpaca_opra_rarely_populated"),
        ("received_at", ("received_at", "trade_received_at"), (), "local_clock_ns"),
        ("condition_codes", ("condition",), ("条件码",), "available"),
        ("condition_flags_multileg_sweep_floor_cross_auction_stock", ("condition_flags",), ("组合单", "成交方式"), "derived_from_condition"),
        ("cancel_correction_late_duplicate_flags", ("is_cancel", "is_correction", "is_late_report", "is_duplicate"), (), "derived_in_ocim01_absent_in_csv"),
    ),
    "quote": (
        ("bid_price", ("bid",), ("买价",), "available_when_subscribed_or_polled"),
        ("ask_price", ("ask",), ("卖价",), "available_when_subscribed_or_polled"),
        ("bid_size", ("bid_size",), (), "available_on_opra_dropped_in_csv"),
        ("ask_size", ("ask_size",), (), "available_on_opra_dropped_in_csv"),
        ("bid_ask_exchange", ("bid_exchange", "ask_exchange", "bx", "ax"), (), "available_on_opra_not_persisted_yet"),
        ("quote_event_ts", ("quote_ts",), ("报价时间",), "available_when_recorded"),
        ("quote_received_at", ("quote_received_at",), (), "local_clock_ns_often_null"),
        ("pre_post_trade_quote_change", ("post_trade_quote",), (), "partial_post_trade_only_no_full_window"),
        ("quote_latency_and_quality_flags", ("quote_age_ms", "quote_quality"), ("报价延迟ms",), "derived_in_ocim01"),
        ("raw_nbbo_vs_rest_snapshot_separated", ("quote_source", "ewma_quote"), (), "quote_source_missing_in_ocim01_schema"),
    ),
    "risk_and_oi": (
        ("underlying_realtime_price", ("underlying_price",), (), "requires_snapshot_prewarm"),
        ("implied_volatility", ("iv",), (), "requires_snapshot_prewarm"),
        ("greeks_delta_gamma_vega_theta", ("delta", "gamma", "vega", "theta"), (), "requires_snapshot_prewarm"),
        ("dte_and_settlement", ("expiry", "settlement"), ("到期",), "settlement_often_null_in_ocim01"),
        ("prev_day_oi", ("oi",), (), "prev_day_snapshot_or_csv"),
        ("next_day_oi", ("next_day_oi",), (), "requires_t_plus_1_join_option_oi"),
        ("daily_volume", ("daily_volume", "cum_vol"), ("当日总量",), "csv_eod_only_absent_in_ocim01"),
        ("data_source_and_asof_and_missing_reason", ("source", "available_at", "oi_asof", "data_quality"), (), "available_in_ocim01_absent_in_csv"),
    ),
}


def _is_present(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, str):
        return val.strip() != "" and val.strip().lower() not in {"nan", "none", "null"}
    if isinstance(val, float) and val != val:
        return False
    return True


def audit_records_schema(
    records: Iterable[dict[str, Any]],
    *,
    format_kind: str = "ocim01",
) -> dict[str, Any]:
    """Measure field completeness across OCIM-01 JSONL rows or 19-col option_trades CSV rows."""
    rows = list(records)
    total = len(rows)
    key_idx = 1 if format_kind == "ocim01" else 2

    domains: dict[str, list[dict[str, Any]]] = {}
    missing_summary: list[str] = []

    for domain, specs in G01_CHECKLIST.items():
        items: list[dict[str, Any]] = []
        for canonical, ocim_keys, csv_keys, boundary in specs:
            keys = ocim_keys if key_idx == 1 else csv_keys
            if not keys:
                items.append({
                    "field": canonical,
                    "keys_checked": [],
                    "present_count": 0,
                    "present_rate": 0.0 if total else None,
                    "status": "SCHEMA_ABSENT",
                    "boundary": boundary,
                })
                missing_summary.append(f"{domain}.{canonical}:SCHEMA_ABSENT")
                continue

            # Normalized records from load_day_records use canonical ocim_keys; raw CSV dicts use csv_keys.
            check_sets = (ocim_keys, csv_keys) if key_idx != 1 else (ocim_keys,)
            present = 0
            for r in rows:
                if any(ks and all(_is_present(r.get(k)) for k in ks) for ks in check_sets):
                    present += 1
            rate = round(present / total, 4) if total else None
            if total == 0:
                status = "NO_RECORDS"
            elif present == total:
                status = "COMPLETE"
            elif present == 0:
                status = "ALL_NULL"
                missing_summary.append(f"{domain}.{canonical}:ALL_NULL")
            else:
                status = "PARTIAL"
            items.append({
                "field": canonical,
                "keys_checked": list(keys),
                "present_count": present,
                "present_rate": rate,
                "status": status,
                "boundary": boundary,
            })
        domains[domain] = items

    return {
        "format": format_kind,
        "total_records": total,
        "domains": domains,
        "missing_or_absent_fields": missing_summary,
    }


def audit_codebase_recording(repo_root: str | Path) -> list[dict[str, Any]]:
    """Static G01/G02 code-level defect audit on recorder & live_tape modules."""
    root = Path(repo_root)
    findings: list[dict[str, Any]] = []

    rec_py = root / "scripts" / "option_side_recorder.py"
    if rec_py.is_file():
        txt = rec_py.read_text(encoding="utf-8", errors="replace")
        if re.search(r"companion\s+or\s+True", txt):
            findings.append({
                "id": "G01-REC-01",
                "severity": "P0",
                "file": "scripts/option_side_recorder.py",
                "issue": "Unconditional `or True` in `_ocim01_capture` keeps every watched-root print, inflating daily OCIM archives (>100 MB jsonl.gz / ~2.09 GiB snapshot).",
                "fix": "Do NOT blindly drop `or True` (policy is capture complete candidate legs first); measure small-leg loss & storage under PR #356 zstd Parquet and indexed `quote_window` before designing any retention filter.",
            })
        if "bx" not in txt and "bid_exchange" not in txt:
            findings.append({
                "id": "G01-REC-02",
                "severity": "P1",
                "file": "scripts/option_side_recorder.py",
                "issue": "OPRA quote bid/ask exchange codes (`bx`/`ax`) are dropped in `_ingest_stream_quote` and `snap`.",
                "fix": "Capture `bx` and `ax` into `quote_events` and `RECORD_FIELDS` (`bid_exchange`, `ask_exchange`).",
            })
        if re.search(r"len\(self\.quote_events\)\s*>\s*20000", txt):
            findings.append({
                "id": "G02-REC-03",
                "severity": "P0",
                "file": "scripts/option_side_recorder.py",
                "issue": "`self.quote_events` ring buffer truncates to 12,000 events in memory, discarding morning/midday pre- & post-trade ±2s quote windows before EOD archive.",
                "fix": "Move raw quote capture to a bounded rolling disk journal after resolving PR #345 open P0 review items (encrypted bytes/JSON format & full reread).",
            })

    nbbo_py = root / "quant_lab" / "live_nbbo.py"
    if nbbo_py.is_file():
        txt = nbbo_py.read_text(encoding="utf-8", errors="replace")
        if re.search(r"PREWARM_DTE_MAX\s*=\s*60\b", txt):
            findings.append({
                "id": "G02-NBBO-01",
                "severity": "P0",
                "file": "quant_lab/live_nbbo.py",
                "issue": "`PREWARM_DTE_MAX = 60` excludes all far-dated contracts (DTE > 60, e.g. quarterly/LEAPS) from snapshot pre-warming.",
                "fix": "Add a rotating secondary pre-warm pass for active far-dated/LEAPS expiries (>60 DTE) prioritized by intraday large-order volume.",
            })
        if re.search(r"PREWARM_STRIKE_BAND\s*=\s*0\.15\b", txt):
            findings.append({
                "id": "G02-NBBO-02",
                "severity": "P0",
                "file": "quant_lab/live_nbbo.py",
                "issue": "`PREWARM_STRIKE_BAND = 0.15` excludes deep ITM and deep OTM strikes (>±15% from spot) from pre-warming.",
                "fix": "Promote any contract that prints a large trade (or open-interest top contracts) immediately into the 1,000-slot WS subscription list without strike-band filtering.",
            })

    tape_py = root / "quant_lab" / "live_tape.py"
    if tape_py.is_file():
        txt = tape_py.read_text(encoding="utf-8", errors="replace")
        if re.search(r"q_ns\s*>\s*int\(row\[\"ns\"\]\)\s*and\s*not\s*fallback", txt):
            findings.append({
                "id": "G02-TAPE-01",
                "severity": "P0",
                "file": "quant_lab/live_tape.py",
                "issue": "Post-trade REST snapshot (`quote_ts > trade_ts`, up to 120s late) bypasses causal gate in `judge()` and overwrites raw `bid/ask/quote_ts` in `_overlay_ocim01_rest_fallback()`.",
                "fix": "Strictly enforce `quote_ts <= trade_ts` for direction & raw NBBO; store post-trade REST snapshots only in `post_trade_quote` for diagnostics.",
            })
        if re.search(r"if\s+classified\s+and\s+got\.get\(\"multi\"\):", txt):
            findings.append({
                "id": "G03-TAPE-02",
                "severity": "P0",
                "file": "quant_lab/live_tape.py",
                "issue": "When `classify_rows` returns multiple disjoint combos (`len(classified) > 1`), `live_tape` collapses the entire cluster to `UNKNOWN / COMPETING_CANDIDATES`.",
                "fix": "Emit each disjoint `PairGroup` from `pair_prints` as its own ticket rather than collapsing multi-combo clusters into one row.",
            })

    rec_schema = root / "quant_lab" / "ocim_v3" / "recording.py"
    if rec_schema.is_file():
        txt = rec_schema.read_text(encoding="utf-8", errors="replace")
        if '"quote_source"' not in txt:
            findings.append({
                "id": "G01-SCHEMA-01",
                "severity": "P1",
                "file": "quant_lab/ocim_v3/recording.py",
                "issue": "`RECORD_FIELDS` lacks explicit `quote_source` (OPRA WS NBBO vs REST snapshot) and `bid_exchange`/`ask_exchange`.",
                "fix": "Add `quote_source`, `bid_exchange`, `ask_exchange`, and `daily_volume` to `RECORD_FIELDS` without altering 19-col CSV.",
            })

    return findings
