"""End-to-end, unit, and adversarial counterexample tests for SQRC option audit (G01-G05).

Covers Round-1 & Round-2 ChatGPT review invariants:
- G01: Trade / Quote / Risk & OI schema completeness + static recorder defect detection.
- G02: Quote coverage by ticker / DTE / moneyness / single-vs-multi, unified causal gate,
       post-trade leak, late-receive, fallback/unverified source rejection & legacy key collisions.
- G03: Strict causal re-evaluation reusing quant_lab.ocim_v3:
       * P0-1: `stock_tied` option leg keeps 100x contract multiplier (NEVER 1-share stock),
         retains `STOCK_TIED` + `UNKNOWN` when stock leg is absent (single-leg & multi-leg).
       * P0-2: Independent `spot_asof <= execution_ts` required (NEVER substitutes `quote_ts` or
         `greeks_asof`; `option_tickets` / EOD kline / `live/latest.csv` stay diagnostic-only).
       * P0-3: Exact nanosecond integer parsing (`+1ns` future quote rejected), verified raw WS
         source whitelist (`unverified_source` rejected, never defaulted to `raw_nbbo`), and
         `REALTIME_CAUSAL_VERIFIED` vs `EVENT_TIME_ONLY_RECEPTION_UNVERIFIED` split.
       * P1-4: Cancel/correction revokes/replaces referenced original trade & flags unresolved
         messages; `COMPARABLE_SINGLE` restricted strictly to `STANDALONE` non-multi orders;
         unbounded O(1) last-different-price tick tracker survives 60+ identical-price repeats.
- G04: Private archive shard size (< 50 MiB / < 100 MB), SHA-256 & manifest completeness,
       quality summary SHA/counts, cross-table timestamp & session-date consistency, ocim_ok vs csv_ok.
- G05: Static payload/HTML contract audit explicitly separated from runtime 8765 probe.
- CLI Security & Governance: programmatic refusal of public repo `--out-dir` (direct & symlink),
  non-zero BLOCKED exit on missing data / failed archive, PRODUCTION_WEIGHT == 0.0, accuracy == "N/A".
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab.ocim_v3.archive import matches_from_trades, write_archive  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.ocim_v3.templates import match_structure  # noqa: E402
from quant_lab.ocim_v3.types import Print  # noqa: E402
from quant_lab.option_audit.archive_audit import audit_private_day_archive, audit_workflow_isolation  # noqa: E402
from quant_lab.option_audit.causality import (  # noqa: E402
    CausalSpotTimeline,
    evaluate_causal_greeks,
    evaluate_causal_quote,
    parse_strict_int,
    resolve_causal_spot,
)
from quant_lab.option_audit.coverage_audit import audit_quote_coverage, classify_dte, classify_moneyness  # noqa: E402
from quant_lab.option_audit.live_window_audit import audit_live_window_contract  # noqa: E402
from quant_lab.option_audit.reeval import (  # noqa: E402
    clean_raw_events,
    load_causal_spot_timeline,
    load_day_records,
    reevaluate_orders,
)
from quant_lab.option_audit.schema_audit import audit_codebase_recording, audit_records_schema  # noqa: E402
import option_direction_audit as cli  # noqa: E402


TS_1500_NS = 1798488000_000_000_000  # 2026-12-28 15:00:00 ET (20:00:00 UTC)
TS_1505_NS = 1798488300_000_000_000  # 2026-12-28 15:05:00 ET (20:05:00 UTC)
TS_1600_NS = 1798491600_000_000_000  # 2026-12-28 16:00:00 ET (21:00:00 UTC)


def _rec(
    *,
    pid: str,
    und: str = "NVDA",
    sym: str = "NVDA270115C00140000",
    expiry: str = "2027-01-15",
    strike: float = 140.0,
    right: str = "C",
    price: float = 5.0,
    size: int = 1000,
    ts_ns: int = TS_1505_NS,
    trade_rx_ns: int | None = None,
    omit_rx: bool = False,
    bid: float | None = 4.8,
    ask: float | None = 5.0,
    q_ns: int | None = TS_1505_NS - 100_000_000,
    q_rx_ns: int | None = None,
    quote_source: str | None = None,
    quote_quality: str | None = None,
    multi: bool = False,
    codes: str = "I",
    old_dir: str | None = "UNKNOWN",
    spot: float | None = 140.0,
    spot_asof: int | None = None,
    omit_spot_asof: bool = False,
    iv: float | None = 0.45,
    delta: float | None = None,
    greeks_asof: int | None = None,
    stock_tied: bool = False,
    is_cancel: bool = False,
    is_correction: bool = False,
    is_duplicate: bool = False,
    trade_id: str | None = None,
    extra: dict | None = None,
) -> dict:
    t_rx = None if omit_rx else ((ts_ns + 5_000_000) if trade_rx_ns is None else trade_rx_ns)
    q_rx = None if omit_rx else (q_rx_ns if q_rx_ns is not None else (q_ns + 2_000_000 if q_ns is not None else None))
    q_src = quote_source if quote_source is not None else ("opra_ws" if bid is not None else "none")
    q_qual = quote_quality if quote_quality is not None else (
        "CAUSAL_OK" if (bid and ask and q_ns is not None and q_ns <= ts_ns) else "MISSING"
    )
    eff_spot_asof = None if omit_spot_asof else (spot_asof if spot_asof is not None else (ts_ns - 50_000_000 if spot is not None else None))
    out = {
        "schema": "sqrc-ocim-01-v1",
        "print_id": pid,
        "event_key": pid,
        "trade_id": trade_id,
        "source": "cloud_recorder",
        "session_date": "2026-12-28",
        "underlying": und,
        "symbol": sym,
        "root": und,
        "expiry": expiry,
        "strike": strike,
        "right": right,
        "multiplier": 1.0 if right == "S" else 100.0,
        "price": price,
        "size": size,
        "premium": abs(price * size * (1.0 if right == "S" else 100.0)),
        "execution_ts": ts_ns,
        "received_at": t_rx,
        "trade_received_at": t_rx,
        "available_at": t_rx,
        "condition": codes,
        "condition_flags": {"multi_leg": multi, "stock_tied": stock_tied},
        "is_cancel": is_cancel,
        "is_correction": is_correction,
        "is_late_report": False,
        "is_duplicate": is_duplicate,
        "multi": multi,
        "bid": bid,
        "ask": ask,
        "bid_size": 100 if bid is not None else None,
        "ask_size": 120 if ask is not None else None,
        "quote_ts": q_ns,
        "quote_received_at": q_rx,
        "quote_age_ms": None if q_ns is None else (ts_ns - q_ns) / 1_000_000.0,
        "quote_quality": q_qual,
        "underlying_price": spot,
        "underlying_price_asof": eff_spot_asof,
        "iv": iv,
        "delta": delta,
        "greeks_asof": greeks_asof,
        "gamma": 0.03 if delta is not None else None,
        "vega": 0.12 if delta is not None else None,
        "theta": -0.05 if delta is not None else None,
        "oi": 5000,
        "oi_asof": "2026-12-24",
        "data_quality": [],
        "quote_source": q_src,
    }
    if old_dir is not None:
        out["old_direction"] = old_dir
        out["old_match_status"] = "RECORD_SAVED"
    if extra:
        out.update(extra)
    return out


def test_g01_schema_completeness_and_static_audit():
    assert PRODUCTION_WEIGHT == 0.0
    rows = [_rec(pid="OCIM-1", delta=0.52, greeks_asof=TS_1505_NS - 50_000_000)]
    res = audit_records_schema(rows, format_kind="ocim01")
    assert res["total_records"] == 1
    trade_map = {x["field"]: x["status"] for x in res["domains"]["trade"]}
    assert trade_map["contract_symbol"] == "COMPLETE"
    assert trade_map["price"] == "COMPLETE"
    quote_map = {x["field"]: x["status"] for x in res["domains"]["quote"]}
    assert quote_map["bid_price"] == "COMPLETE"
    assert quote_map["bid_ask_exchange"] == "ALL_NULL"
    assert isinstance(audit_codebase_recording(ROOT), list)


def test_g02_quote_coverage_dte_moneyness_and_leak_detection():
    assert classify_dte("2026-12-28", "2026-12-28") == (0, "0DTE")
    assert classify_dte("2026-12-28", "2027-03-19")[1] == "61-180D"
    assert classify_moneyness("C", 100.0, 140.0)[1] == "Deep ITM (>15%)"
    assert classify_moneyness("P", 140.0, 140.0)[1] == "ATM (±5%)"

    rows = [
        _rec(pid="T1", sym="NVDA270102C00140000", expiry="2027-01-02", strike=140.0, spot=140.0, bid=4.8, ask=5.0, q_ns=TS_1505_NS - 200_000_000),
        _rec(pid="T2", sym="NVDA270618C00140000", expiry="2027-06-18", strike=140.0, spot=140.0, bid=None, ask=None, q_ns=None),
        _rec(pid="T3", sym="NVDA270115C00100000", expiry="2027-01-15", strike=100.0, spot=140.0, bid=41.0, ask=41.5, q_ns=TS_1505_NS + 500_000_000),
        _rec(pid="T4", sym="NVDA270102C00140000", expiry="2027-01-02", strike=140.0, spot=140.0, bid=4.8, ask=5.0, q_ns=TS_1505_NS - 200_000_000),
    ]
    cov = audit_quote_coverage(rows, day="2026-12-28", spots={"NVDA": 140.0})
    assert cov["overall"]["count"] == 4
    assert cov["overall"]["causal_ok_count"] == 2
    assert cov["overall"]["realtime_causal_verified_count"] == 2
    assert cov["anomalies"]["post_trade_quote_leak_count"] == 1
    assert cov["anomalies"]["legacy_ms_key_collision_extra_rows"] == 1
    assert cov["by_dte"]["61-180D"]["missing_quote_count"] == 1
    assert cov["by_moneyness"]["Deep ITM (>15%)"]["future_quote_count"] == 1


def test_adversarial_p0_1_stock_tied_option_multiplier_single_and_combo():
    """Round-2 P0-1: stock_tied is an option trade condition (100x multiplier), NEVER a 1-share stock leg."""
    # Single-leg stock-tied Call: 1000x @ $5.00 = $500,000 (MUST NOT shrink to $5,000 and drop below $250k!)
    single_st = _rec(
        pid="ST-SINGLE",
        sym="NVDA270115C00140000",
        right="C",
        price=5.0,
        size=1000,
        codes="h",
        multi=True,
        stock_tied=True,
        ts_ns=TS_1505_NS,
    )
    res_single = reevaluate_orders([single_st], apply_ticket_threshold=True)
    assert res_single["totals"]["orders"] == 1
    r0 = res_single["comparisons"][0]
    assert r0["notional"] == 500_000.0
    assert r0["stock_tied_flag"] is True
    assert r0["strategy"] == "STOCK_TIED"
    assert r0["new_direction"] == "UNKNOWN"
    assert r0["unknown_reason"] == "STOCK_TIED_MISSING_STOCK_LEG"
    assert r0["net_delta"] is None

    # Multi-leg stock-tied Call Spread: 1000x @ $5.00 + 1000x @ $2.00 = $700,000; missing stock leg stays UNKNOWN
    combo_st = [
        _rec(pid="ST-C1", sym="NVDA270115C00140000", strike=140.0, right="C", price=5.0, size=1000, codes="h", multi=True, stock_tied=True, ts_ns=TS_1505_NS + 10_000_000_000, q_ns=TS_1505_NS + 9_900_000_000),
        _rec(pid="ST-C2", sym="NVDA270115C00150000", strike=150.0, right="C", price=2.0, size=1000, codes="h", multi=True, stock_tied=True, ts_ns=TS_1505_NS + 10_000_000_000, q_ns=TS_1505_NS + 9_900_000_000, bid=2.0, ask=2.2),
    ]
    res_combo = reevaluate_orders(combo_st, apply_ticket_threshold=True)
    assert res_combo["totals"]["orders"] == 1
    rc = res_combo["comparisons"][0]
    assert rc["notional"] == 700_000.0
    assert rc["leg_count"] == 2
    assert rc["stock_tied_flag"] is True
    assert rc["new_direction"] == "UNKNOWN"
    assert rc["unknown_reason"] == "STOCK_TIED_MISSING_STOCK_LEG"

    # Verified stock leg (right=="S") uses 1-share multiplier while option leg keeps 100x
    verified_pair = [
        _rec(pid="VS-OPT", sym="NVDA270115C00140000", right="C", price=5.0, size=100, codes="h", multi=True, stock_tied=True, ts_ns=TS_1505_NS),
        _rec(pid="VS-STK", sym="NVDA", right="S", strike=0.0, expiry="", price=140.0, size=5000, codes="h", multi=True, stock_tied=True, ts_ns=TS_1505_NS, bid=139.9, ask=140.1),
    ]
    res_vs = reevaluate_orders(verified_pair, apply_ticket_threshold=False)
    assert res_vs["totals"]["gross_notional"] == 50_000.0 + 700_000.0


def test_adversarial_p0_2_spot_causality_blocks_unverified_spot_and_option_tickets(tmp_path: Path):
    """Round-2 P0-2: NEVER substitute quote_ts/greeks_asof for spot_asof; NEVER trust option_tickets for causal spot."""
    # Un-timestamped underlying_price=999 with valid quote_ts & greeks_asof MUST be rejected!
    unverified_spot_rec = _rec(
        pid="UNV-SPOT",
        spot=999.0,
        omit_spot_asof=True,
        q_ns=TS_1505_NS - 10_000_000,
        greeks_asof=TS_1505_NS - 10_000_000,
    )
    val, src = resolve_causal_spot(unverified_spot_rec)
    assert val is None and src == "MISSING_CAUSAL_SPOT"

    # Future spot_asof (+1ns!) MUST be rejected!
    future_spot_rec = _rec(pid="FUT-SPOT", spot=999.0, spot_asof=TS_1505_NS + 1)
    assert resolve_causal_spot(future_spot_rec)[0] is None

    # Explicit independent causal spot_asof <= execution_ts IS accepted
    ok_spot_rec = _rec(pid="OK-SPOT", spot=140.0, spot_asof=TS_1505_NS - 1)
    assert resolve_causal_spot(ok_spot_rec)[0] == 140.0

    # option_tickets/<day>.csv, same-day EOD kline, and live/latest.csv MUST NOT populate CausalSpotTimeline!
    day = "2026-12-28"
    (tmp_path / "option_tickets").mkdir(parents=True)
    with (tmp_path / "option_tickets" / f"{day}.csv").open("w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=["日期", "时间", "代码", "现价"])
        w.writeheader()
        w.writerow({"日期": day, "时间": "15:00:00", "代码": "NVDA", "现价": "100.0"})
        w.writerow({"日期": day, "时间": "16:00:00", "代码": "NVDA", "现价": "120.0"})
    (tmp_path / "kline").mkdir(parents=True)
    (tmp_path / "kline" / "TSLA.csv").write_text("Date,Close\n2026-12-28,450.0\n", encoding="utf-8")
    (tmp_path / "live").mkdir(parents=True)
    (tmp_path / "live" / "latest.csv").write_text("ticker,price\nTSLA,460.0\n", encoding="utf-8")

    timeline, diag_spots = load_causal_spot_timeline(tmp_path, day)
    assert timeline.lookup("NVDA", TS_1500_NS)[0] is None
    assert timeline.lookup("NVDA", TS_1600_NS)[0] is None
    assert timeline.lookup("TSLA", TS_1505_NS)[0] is None
    assert "TSLA" not in diag_spots
    # Diagnostic display still has NVDA from option_tickets (strictly diagnostic-only)
    assert diag_spots.get("NVDA") == 100.0

    # Independent verified timeline obeys strict obs_ts <= execution_ts
    verified_tl = CausalSpotTimeline()
    verified_tl.add("NVDA", TS_1500_NS, 100.0, "SIP_NBBO_MID")
    verified_tl.add("NVDA", TS_1600_NS, 120.0, "SIP_NBBO_MID")
    assert verified_tl.lookup("NVDA", TS_1500_NS - 1)[0] is None
    assert verified_tl.lookup("NVDA", TS_1500_NS)[0] == 100.0
    assert verified_tl.lookup("NVDA", TS_1600_NS - 1)[0] == 100.0
    assert verified_tl.lookup("NVDA", TS_1600_NS)[0] == 120.0


def test_adversarial_p0_3_exact_ns_precision_source_whitelist_and_reception_tier():
    """Round-2 P0-3: +1ns future quote rejected, unverified_source rejected, reception tier split."""
    # Exact nanosecond precision checks
    assert parse_strict_int(TS_1505_NS + 1) == TS_1505_NS + 1
    assert parse_strict_int(str(TS_1505_NS + 1)) == TS_1505_NS + 1
    assert parse_strict_int(float(TS_1505_NS)) is None  # lossy float >= 2^53 rejected
    assert parse_strict_int(float("nan")) is None
    assert parse_strict_int(float("inf")) is None
    assert parse_strict_int(True) is None
    assert parse_strict_int("123.45") is None

    # Exact +1ns future quote (int AND string) MUST be rejected as FUTURE_QUOTE
    plus_1ns_int = _rec(pid="P1NS-INT", ts_ns=TS_1505_NS, q_ns=TS_1505_NS + 1, quote_quality="CAUSAL_OK")
    plus_1ns_str = _rec(pid="P1NS-STR", ts_ns=TS_1505_NS, q_ns=TS_1505_NS, quote_quality="CAUSAL_OK")
    plus_1ns_str["execution_ts"] = str(TS_1505_NS)
    plus_1ns_str["quote_ts"] = str(TS_1505_NS + 1)
    assert evaluate_causal_quote(plus_1ns_int).ok is False
    assert evaluate_causal_quote(plus_1ns_int).reason == "FUTURE_QUOTE"
    assert evaluate_causal_quote(plus_1ns_str).ok is False
    assert evaluate_causal_quote(plus_1ns_str).reason == "FUTURE_QUOTE"

    # Unknown / blank quote_source MUST be rejected and NEVER defaulted to "raw_nbbo"
    unv_src = _rec(pid="UNV-SRC", quote_source="unverified_source")
    blank_src = _rec(pid="BLK-SRC", quote_source="")
    q_unv = evaluate_causal_quote(unv_src)
    q_blk = evaluate_causal_quote(blank_src)
    assert q_unv.ok is False and q_unv.reason == "UNVERIFIED_QUOTE_SOURCE" and q_unv.quote_source == "unverified_source"
    assert q_blk.ok is False and q_blk.reason == "UNVERIFIED_QUOTE_SOURCE" and q_blk.quote_source == "unknown"

    # Verified WS source with reception timestamps -> REALTIME_CAUSAL_VERIFIED
    rt_ok = _rec(pid="RT-OK", quote_source="opra_ws")
    q_rt = evaluate_causal_quote(rt_ok)
    assert q_rt.ok is True and q_rt.causal_tier == "REALTIME_CAUSAL_VERIFIED" and q_rt.realtime_causal_verified is True

    # Verified WS source WITHOUT reception timestamps -> EVENT_TIME_ONLY_RECEPTION_UNVERIFIED
    et_only = _rec(pid="ET-ONLY", quote_source="opra_ws", omit_rx=True)
    q_et = evaluate_causal_quote(et_only)
    assert q_et.ok is True
    assert q_et.causal_tier == "EVENT_TIME_ONLY_RECEPTION_UNVERIFIED"
    assert q_et.event_time_usable is True
    assert q_et.realtime_causal_verified is False
    assert evaluate_causal_quote(et_only, require_reception_ts=True).ok is False

    # Late receive, REST/EWMA fallback, and missing/future greeks_asof still blocked
    late_rx = _rec(pid="LATE-RX", trade_rx_ns=TS_1505_NS + 5_000_000, q_ns=TS_1505_NS - 50_000_000, q_rx_ns=TS_1505_NS + 20_000_000)
    rest_fb = _rec(pid="REST-FB", quote_source="rest_snapshot_fallback")
    ewma_fb = _rec(pid="EWMA-FB", quote_source="ewma_fallback")
    assert evaluate_causal_quote(late_rx).reason == "EARLY_QUOTE_LATE_RECEIVE"
    assert evaluate_causal_quote(rest_fb).reason == "REST_FALLBACK_DISALLOWED"
    assert evaluate_causal_quote(ewma_fb).reason == "EWMA_FALLBACK_DISALLOWED"

    no_asof = _rec(pid="G-NO", delta=0.55, iv=0.40, greeks_asof=None)
    fut_asof = _rec(pid="G-FUT", delta=0.55, iv=0.40, greeks_asof=TS_1505_NS + 1)
    assert evaluate_causal_greeks(no_asof).delta is None and evaluate_causal_greeks(no_asof).reason == "MISSING_GREEKS_ASOF"
    assert evaluate_causal_greeks(fut_asof).delta is None and evaluate_causal_greeks(fut_asof).reason == "POST_TRADE_GREEKS_REJECTED"

    res = reevaluate_orders([plus_1ns_int, unv_src, late_rx, rest_fb, ewma_fb], apply_ticket_threshold=True)
    assert len(res["comparisons"]) == 5
    assert all(r["new_direction"] == "UNKNOWN" for r in res["comparisons"])


def test_adversarial_p1_4_cancel_revocation_standalone_baseline_and_unbounded_tick():
    """Round-2 P1-4: cancel revokes original trade, COMBO_LEG excluded from COMPARABLE_SINGLE, 60+ repeats preserve tick."""
    # 1. Cancel revokes original trade; correction replaces original; orphan cancel flags unresolved truth
    t_orig = _rec(pid="EV-1", trade_id="TID-100", price=5.0, size=1000)
    t_cancel = _rec(pid="EV-1-CXL", is_cancel=True, extra={"orig_trade_id": "TID-100"})
    t_corr_orig = _rec(pid="EV-2", trade_id="TID-200", price=5.0, size=1000, ts_ns=TS_1505_NS + 1_000_000_000, q_ns=TS_1505_NS + 900_000_000)
    t_corr_msg = _rec(pid="EV-2-CORR", is_correction=True, extra={"orig_trade_id": "TID-200", "corrected_price": 5.5, "corrected_size": 1000})
    t_orphan_cxl = _rec(pid="EV-ORPHAN", is_cancel=True, extra={"orig_trade_id": "TID-NONEXISTENT"})

    kept, csum = clean_raw_events([t_orig, t_cancel, t_corr_orig, t_corr_msg, t_orphan_cxl])
    assert csum["revoked_original_by_cancel"] == 1
    assert csum["revoked_original_by_correction"] == 1
    assert csum["replaced_by_correction"] == 1
    assert csum["unresolved_cancels"] == 1
    assert csum["clean_truth_status"] == "UNRESOLVED_CANCEL_CORRECTION"
    assert len(kept) == 1
    assert kept[0]["price"] == 5.5  # replaced trade only; EV-1 was fully revoked!

    # 2. Single-leg COMBO_LEG MUST NOT enter COMPARABLE_SINGLE
    combo_remnant = _rec(pid="CL-1", multi=True, codes="f", old_dir="BULL", price=5.0, size=1000)
    res_cl = reevaluate_orders([combo_remnant], apply_ticket_threshold=True)
    assert res_cl["totals"]["orders"] == 1
    assert res_cl["totals"]["comparable_orders"] == 0
    assert res_cl["comparisons"][0]["old_match_status"] == "NON_COMPARABLE_COMBO_LEG"

    # 3. Unbounded O(1) last-different-price tick tracker: 60 repeated trades at 3.20 after 3.00 still resolve BULL!
    tick_rows = [
        _rec(pid="TK-INIT", sym="NVDA270115C00145000", strike=145.0, price=3.00, size=10, ts_ns=TS_1500_NS - 10_000_000_000, q_ns=TS_1500_NS - 10_050_000_000, bid=2.90, ask=3.10, old_dir="MID"),
    ]
    for k in range(60):
        tick_rows.append(
            _rec(
                pid=f"TK-REP-{k:03d}",
                sym="NVDA270115C00145000",
                strike=145.0,
                price=3.20,
                size=1000 if k == 59 else 10,
                ts_ns=TS_1505_NS + k * 100_000_000,
                q_ns=TS_1505_NS + k * 100_000_000 - 20_000_000,
                bid=3.10,
                ask=3.30,
                old_dir="MID",
            )
        )
    res_tk = reevaluate_orders(tick_rows, start_et="15:05", apply_ticket_threshold=True)
    assert res_tk["totals"]["orders"] == 1
    assert res_tk["comparisons"][0]["new_direction"] == "BULL"
    assert "SINGLE_LEG_TICK" in res_tk["comparisons"][0]["direction_evidence"]


def test_adversarial_authentic_old_baseline_and_boundary_companion(tmp_path: Path):
    """Verify collision-safe OLD_AMBIGUOUS / OLD_UNAVAILABLE and boundary companion pairing."""
    day = "2026-12-28"
    (tmp_path / "option_trades").mkdir(parents=True)
    with (tmp_path / "option_trades" / f"{day}.csv").open("w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=["时间", "合约", "代码", "类型", "行权价", "到期", "价格", "张数", "成交额", "推断方向"])
        w.writeheader()
        w.writerow({"时间": "15:05:00.000", "合约": "NVDA270115C00140000", "代码": "NVDA", "类型": "看涨", "行权价": "140", "到期": "2027-01-15", "价格": "5.0", "张数": "1000", "成交额": "500000", "推断方向": "看多"})
        w.writerow({"时间": "15:05:00.000", "合约": "NVDA270115C00140000", "代码": "NVDA", "类型": "看涨", "行权价": "140", "到期": "2027-01-15", "价格": "5.0", "张数": "1000", "成交额": "500000", "推断方向": "看空"})

    trades = [
        _rec(pid="OC-COLLIDE", sym="NVDA270115C00140000", price=5.0, size=1000, ts_ns=TS_1505_NS, old_dir=None),
        _rec(pid="OC-MISSING", sym="NVDA270115C00150000", strike=150.0, price=3.0, size=1000, ts_ns=TS_1505_NS + 5_000_000_000, q_ns=TS_1505_NS + 4_900_000_000, bid=2.8, ask=3.0, old_dir=None),
        # Boundary companion pair: 14:59:59.999 + 15:00:00.002
        _rec(pid="BND-1", sym="NVDA270115C00140000", strike=140.0, price=5.0, size=500, ts_ns=TS_1500_NS - 1_000_000, q_ns=TS_1500_NS - 50_000_000, bid=4.8, ask=5.0, multi=True, codes="f", old_dir=None),
        _rec(pid="BND-2", sym="NVDA270115C00150000", strike=150.0, price=2.0, size=500, ts_ns=TS_1500_NS + 2_000_000, q_ns=TS_1500_NS - 50_000_000, bid=2.0, ask=2.2, multi=True, codes="f", old_dir=None),
    ]
    write_archive(tmp_path, day, trades=trades, quotes=[], matches=matches_from_trades(trades), combos=[], format="jsonl")
    loaded, fmt, comp = load_day_records(tmp_path, day, prefer_ocim=True)
    assert fmt == "ocim01" and comp == "OCIM01_ARCHIVE"
    by_pid = {r["print_id"]: r for r in loaded}
    assert by_pid["OC-COLLIDE"]["old_direction"] == "OLD_AMBIGUOUS"
    assert by_pid["OC-MISSING"]["old_direction"] == "OLD_UNAVAILABLE"

    res = reevaluate_orders(loaded, start_et="15:00", apply_ticket_threshold=True)
    assert res["conservation_ok"] is True
    assert res["totals"]["comparable_orders"] == 0
    assert res["totals"]["orders"] == 3
    spreads = [r for r in res["comparisons"] if r["leg_count"] == 2]
    assert len(spreads) == 1 and spreads[0]["strategy"] == "Bull Call Spread" and spreads[0]["new_direction"] == "BULL"


def test_g03_strategy_templates_and_same_ms_conservation():
    """Verify OCIM V3 template recognition across canonical multi-leg families & zero double allocation."""
    def _p(pid, strike, right, exp="2027-01-15", size=100, price=5.0, stock=False):
        return Print(pid, "SPY", f"SPY_{exp}_{right}_{strike}", exp, strike, right, size, price, TS_1505_NS, multi=True, codes="f", stock_leg=stock)

    assert match_structure([_p("a", 700, "C"), _p("b", 710, "C")]).structure_type == "VERTICAL"
    assert match_structure([_p("a", 700, "C", size=100), _p("b", 710, "C", size=200)]).structure_type == "RATIO"
    assert match_structure([_p("a", 700, "C", "2027-01-15"), _p("b", 700, "C", "2027-02-19")]).structure_type == "CALENDAR"
    assert match_structure([_p("a", 700, "C", "2027-01-15"), _p("b", 710, "C", "2027-02-19")]).structure_type == "DIAGONAL"
    assert match_structure([_p("a", 700, "C"), _p("b", 700, "P")]).structure_type == "STRADDLE_OR_SYNTHETIC"
    assert match_structure([_p("a", 690, "P"), _p("b", 710, "C")]).structure_type == "STRANGLE_OR_RISK_REVERSAL"
    assert match_structure([_p("a", 690, "C", size=100), _p("b", 700, "C", size=200), _p("c", 710, "C", size=100)]).structure_type == "BUTTERFLY"
    assert match_structure([_p("a", 680, "P"), _p("b", 690, "P"), _p("c", 710, "C"), _p("d", 720, "C")]).structure_type == "IRON_CONDOR"
    assert match_structure([_p("a", 690, "C"), _p("b", 690, "P"), _p("c", 710, "C"), _p("d", 710, "P")]).structure_type == "BOX"
    assert match_structure([_p("a", 700, "C", stock=True)]).structure_type == "STOCK_TIED"

    rows = [
        _rec(pid="M1", und="SPY", sym="SPY270115C00700000", strike=700.0, size=1500, price=5.0, bid=4.8, ask=5.0, multi=True, codes="f", spot=700.0),
        _rec(pid="M2", und="SPY", sym="SPY270115C00710000", strike=710.0, size=1500, price=2.0, bid=2.0, ask=2.2, multi=True, codes="f", spot=700.0),
        _rec(pid="M3", und="SPY", sym="SPY270115P00680000", strike=680.0, right="P", size=2000, price=4.0, bid=3.8, ask=4.0, multi=True, codes="f", spot=700.0),
        _rec(pid="M4", und="SPY", sym="SPY270115P00670000", strike=670.0, right="P", size=2000, price=1.5, bid=1.5, ask=1.7, multi=True, codes="f", spot=700.0),
    ]
    res = reevaluate_orders(rows, apply_ticket_threshold=True)
    assert res["conservation_ok"] is True
    assert res["totals"]["raw_legs"] == 4


def test_adversarial_g04_archive_manifest_quality_and_cross_table_checks(tmp_path: Path):
    """G04 detects missing manifest table, quality SHA/count tamper, cross-table TS & missing CSV."""
    day = "2026-12-28"
    trades = [
        _rec(
            pid=f"EK-{i:04d}",
            sym=f"NVDA270115C00{130 + i:03d}000",
            strike=130.0 + i,
            price=5.0 + i * 0.1,
            size=100,
            ts_ns=TS_1505_NS + i * 1_000_000,
            q_ns=TS_1505_NS + i * 1_000_000 - 100_000_000,
        )
        for i in range(40)
    ]
    matches = matches_from_trades(trades)
    write_archive(tmp_path, day, trades=trades, quotes=[], matches=matches, combos=[], max_shard_bytes=1200, format="jsonl")

    rep = audit_private_day_archive(tmp_path, day)
    assert rep["ocim_ok"] is True, rep["ocim_issues"]
    assert rep["csv_ok"] is False
    assert audit_private_day_archive(tmp_path, day, strict_csv=True)["ok"] is False
    assert rep["quality_summary"]["manifest_sha_match"] is True
    assert rep["quality_summary"]["counts_match"] is True

    # Tamper 1: delete required table from manifest["files"]
    mf_path = tmp_path / "option_ocim_quality" / f"{day}.manifest.json"
    orig_mf = mf_path.read_text(encoding="utf-8")
    mf_obj = json.loads(orig_mf)
    del mf_obj["files"]["option_ocim_trades"]
    mf_path.write_text(json.dumps(mf_obj), encoding="utf-8")
    assert audit_private_day_archive(tmp_path, day)["ocim_ok"] is False
    mf_path.write_text(orig_mf, encoding="utf-8")

    # Tamper 2: modify option_ocim_quality/<day>.json trade_count
    q_path = tmp_path / "option_ocim_quality" / f"{day}.json"
    orig_q = q_path.read_text(encoding="utf-8")
    q_obj = json.loads(orig_q)
    q_obj["trade_count"] = 9999
    q_path.write_text(json.dumps(q_obj), encoding="utf-8")
    assert audit_private_day_archive(tmp_path, day)["ocim_ok"] is False
    q_path.write_text(orig_q, encoding="utf-8")

    # Tamper 3: cross-table timestamp mismatch
    bad_dir = tmp_path / "cross_ts"
    bad_matches = [dict(m, execution_ts=int(m["execution_ts"]) + 5_000_000_000) for m in matches]
    write_archive(bad_dir, day, trades=trades, quotes=[], matches=bad_matches, combos=[], format="jsonl")
    assert audit_private_day_archive(bad_dir, day)["ocim_ok"] is False
    assert audit_workflow_isolation(ROOT)["present"] is True


def test_g05_static_vs_runtime_probe_and_cli_security_and_blocked_exit(tmp_path: Path):
    """G05 static/runtime separation, symlink-safe private out-dir guard, BLOCKED exit."""
    g05 = audit_live_window_contract(ROOT)
    assert g05["production_weight"] == 0.0
    assert g05["html_present"] is True
    assert g05["unknown_always_has_reason_in_payload"] is True
    assert g05["runtime_8765_probe"]["status"] == "NOT_PROBED"
    assert audit_live_window_contract(ROOT, live_url="http://127.0.0.1:1/unreachable", timeout_s=0.2)["runtime_8765_probe"]["status"] == "UNREACHABLE"

    day = "2026-12-28"
    trades = [_rec(pid="CLI-1", price=5.0, size=600, bid=4.8, ask=5.0)]
    data_dir = tmp_path / "private_data"
    out_dir = tmp_path / "private_out"
    write_archive(data_dir, day, trades=trades, quotes=[], matches=matches_from_trades(trades), combos=[], format="jsonl")

    # Direct & symlink public-repo outputs refused with exit 2
    assert cli.main(["--data-root", str(data_dir), "--repo-root", str(ROOT), "--date", day, "--out-dir", str(ROOT / "_never")]) == cli.EXIT_BLOCKED
    sym_link = tmp_path / "sneaky_symlink"
    os.symlink(ROOT, sym_link)
    assert cli.main(["--data-root", str(data_dir), "--repo-root", str(ROOT), "--date", day, "--out-dir", str(sym_link / "_never")]) == cli.EXIT_BLOCKED
    assert not (ROOT / "_never").exists()

    # Missing target day -> exit 2 + BLOCKED
    blocked_out = tmp_path / "blocked_out"
    assert cli.main(["--data-root", str(data_dir), "--repo-root", str(ROOT), "--date", "2026-12-29", "--out-dir", str(blocked_out)]) == cli.EXIT_BLOCKED
    assert json.loads((blocked_out / "audit_summary_2026-12-29.json").read_text(encoding="utf-8"))["status"] == "BLOCKED"

    # Valid OCIM-01 run -> exit 0
    assert cli.main(["--data-root", str(data_dir), "--repo-root", str(ROOT), "--date", day, "--tickers", "NVDA,TSLA", "--start-et", "15:00", "--out-dir", str(out_dir)]) == cli.EXIT_OK
    summary = json.loads((out_dir / f"audit_summary_{day}.json").read_text(encoding="utf-8"))
    assert summary["status"] == "OK" and summary["production_weight"] == 0.0 and summary["g03_reeval_all"]["accuracy"] == "N/A"

    # CSV-only fallback without --allow-csv-baseline -> BLOCKED; with flag -> OK_CSV_BASELINE
    csv_only_dir = tmp_path / "csv_only_data"
    (csv_only_dir / "option_trades").mkdir(parents=True)
    with (csv_only_dir / "option_trades" / "2026-12-24.csv").open("w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=["时间", "合约", "代码", "类型", "行权价", "到期", "价格", "张数", "成交额", "买价", "卖价", "报价延迟ms", "推断方向"])
        w.writeheader()
        w.writerow({"时间": "15:05:00", "合约": "NVDA270115C00140000", "代码": "NVDA", "类型": "看涨", "行权价": "140", "到期": "2027-01-15", "价格": "5.0", "张数": "600", "成交额": "300000", "买价": "4.8", "卖价": "5.0", "报价延迟ms": "-100", "推断方向": "看多"})
    assert cli.main(["--data-root", str(csv_only_dir), "--repo-root", str(ROOT), "--date", "2026-12-24"]) == cli.EXIT_BLOCKED
    assert cli.main(["--data-root", str(csv_only_dir), "--repo-root", str(ROOT), "--date", "2026-12-24", "--allow-csv-baseline", "--out-dir", str(tmp_path / "csv_out")]) == cli.EXIT_OK
