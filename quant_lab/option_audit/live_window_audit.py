"""G05: SQRC 看盘 (port 8765) static payload contract and optional runtime probe verifier.

Explicitly separates:
1. `static_contract_audit`: verifies `quant_lab.ocim_v3.live.apply_classification` payload fields
   and `scripts/live_window.html` rendering tokens, plus UNKNOWN reason enforcement.
2. `runtime_8765_probe`: read-only HTTP probe to a live port 8765 `/data` endpoint when explicitly
   requested via `live_url`; otherwise explicitly reports `status = "NOT_PROBED"` so static checks
   are never mistaken for live runtime verification.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from quant_lab.ocim_v3.constants import CLASSIFIER_VERSION, PRODUCTION_WEIGHT
from quant_lab.ocim_v3.live import apply_classification
from quant_lab.ocim_v3.types import Classification

assert PRODUCTION_WEIGHT == 0.0

G05_UI_CHECKLIST = (
    ("strategy_structure", "策略结构", ("ocim_structure", "name"), ("r.name", "c.name")),
    ("leg_qty_and_side", "各腿数量及买卖方向", ("legs",), ("l.act", "l.size")),
    ("raw_trade_price", "原始成交价格", ("legs",), ("l.price",)),
    ("pre_trade_bid_ask", "成交前 Bid/Ask", ("legs",), ("l.bid", "l.ask")),
    ("quote_age", "报价年龄", ("quote_age_ms",), ("quote_lag_ms", "quote_age_ms")),
    ("combo_net_price", "组合净成交价格", ("net_debit_credit",), ("net_debit_credit", "STAT_EN")),
    ("net_delta", "净Delta", ("net_delta", "dollar_delta"), ("net_delta", "dollar_delta")),
    ("direction_evidence_and_confidence", "方向证据及置信度", ("direction_source", "ocim_tier", "confidence"), ("c.confidence", "direction_source")),
    ("explicit_unknown_reason", "无法分辨的具体原因", ("ocim_reason", "reason"), ("c.reason", "r.reason")),
    ("data_time_and_algorithm_version", "数据时间与算法版本", ("classified_at", "ocim_engine"), ("c.ocim_engine", "classified_at")),
)


def probe_live_window_runtime(live_url: str | None = None, *, timeout_s: float = 2.0) -> dict[str, Any]:
    """Read-only HTTP probe of a live SQRC 看盘 (port 8765) endpoint.

    Never starts a server and never claims live verification if `live_url` is omitted or unreachable.
    """
    if not live_url:
        return {
            "status": "NOT_PROBED",
            "url": None,
            "reason": "仅执行静态合约与前端模板检查；未在本运行环境探测本地 8765 实时服务。",
            "sample_orders_checked": 0,
            "unknown_missing_reason_count": None,
        }
    try:
        req = urllib.request.Request(live_url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status_code = getattr(resp, "status", 200)
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {
            "status": "UNREACHABLE",
            "url": live_url,
            "reason": f"实时 8765 端点不可达或返回非 JSON：{exc}",
            "sample_orders_checked": 0,
            "unknown_missing_reason_count": None,
        }

    orders: list[dict[str, Any]] = []
    if isinstance(payload, list):
        orders = [x for x in payload if isinstance(x, dict)]
    elif isinstance(payload, dict):
        for k in ("options", "orders", "items", "data"):
            val = payload.get(k)
            if isinstance(val, list):
                orders = [x for x in val if isinstance(x, dict)]
                break

    unk_no_reason = 0
    for o in orders:
        side = str(o.get("side") or o.get("ocim_direction") or "").strip().lower()
        if side in {"unk", "unknown", "?"}:
            if not (o.get("ocim_reason") or o.get("reason")):
                unk_no_reason += 1

    return {
        "status": "PROBED_OK",
        "url": live_url,
        "http_status": status_code,
        "sample_orders_checked": len(orders),
        "unknown_missing_reason_count": unk_no_reason,
    }


def audit_live_window_contract(
    repo_root: str | Path,
    *,
    live_url: str | None = None,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Verify static `apply_classification` + `live_window.html` contract AND optional 8765 runtime probe."""
    root = Path(repo_root)
    html_path = root / "scripts" / "live_window.html"
    html_txt = html_path.read_text(encoding="utf-8", errors="replace") if html_path.is_file() else ""

    sample_clf = Classification(
        classifier_version=CLASSIFIER_VERSION,
        group_id="G0001",
        structure_type="VERTICAL",
        direction_label="BULL",
        direction_source="SYNTHETIC_NET_QUOTE",
        evidence_grade="C",
        direction_confidence=0.55,
        structure_confidence=0.80,
        volatility_label="NONE",
        greeks_source="BLACK_SCHOLES",
        quote_age_ms=120.5,
        net_delta=4500.0,
        delta_lower=4200.0,
        delta_upper=4800.0,
        known_ratio=1.0,
        gross_premium=500000.0,
        net_debit_credit=125000.0,
        dollar_delta=630000.0,
        classified_at="2026-12-28T20:15:00Z",
        available_at="2026-12-28T20:15:00Z",
        reason_code="OK",
        print_ids=("P1", "P2"),
        allocated_quantities=(100, 100),
        quote_source="SYNTHETIC_NET_QUOTE",
    )
    sample_order = {
        "id": 1,
        "ticker": "NVDA",
        "multi": True,
        "side": "unk",
        "name": "Call Spread",
        "legs": [
            {"right": "C", "strike": 140.0, "size": 100, "price": 5.0, "bid": 4.9, "ask": 5.1},
            {"right": "C", "strike": 150.0, "size": 100, "price": 2.5, "bid": 2.4, "ask": 2.6},
        ],
    }
    overlaid = apply_classification(sample_order, sample_clf, sample_order["legs"])

    unk_clf = Classification(
        classifier_version=CLASSIFIER_VERSION,
        group_id="G0002",
        structure_type="COMBO_LEG_OTHERS_NOT_SEEN",
        direction_label="UNKNOWN",
        direction_source="UNKNOWN",
        evidence_grade="U",
        direction_confidence=0.0,
        structure_confidence=0.1,
        volatility_label="NONE",
        greeks_source="NONE",
        quote_age_ms=None,
        net_delta=None,
        delta_lower=None,
        delta_upper=None,
        known_ratio=None,
        gross_premium=300000.0,
        net_debit_credit=None,
        dollar_delta=None,
        classified_at="2026-12-28T20:16:00Z",
        available_at="2026-12-28T20:16:00Z",
        reason_code="COMBO_LEG_OTHERS_NOT_SEEN",
        print_ids=("P3",),
        allocated_quantities=(50,),
    )
    unk_overlaid = apply_classification(sample_order, unk_clf, sample_order["legs"][:1])
    unknown_has_reason = bool(unk_overlaid.get("ocim_reason") and unk_overlaid.get("reason"))

    items: list[dict[str, Any]] = []
    missing_payload: list[str] = []
    missing_ui: list[str] = []

    for key, label, payload_keys, html_tokens in G05_UI_CHECKLIST:
        p_present = [k for k in payload_keys if k in overlaid and overlaid[k] is not None]
        p_missing = [k for k in payload_keys if k not in p_present]
        u_present = [t for t in html_tokens if t in html_txt]
        u_missing = [t for t in html_tokens if t not in u_present]
        if p_missing:
            missing_payload.extend(f"{key}:{m}" for m in p_missing)
        if not u_present:
            missing_ui.append(f"{key}:{','.join(html_tokens)}")
        items.append({
            "item": key,
            "label": label,
            "payload_ok": len(p_missing) == 0,
            "payload_missing": p_missing,
            "ui_rendered": len(u_present) > 0,
            "ui_tokens_found": u_present,
            "ui_tokens_missing": u_missing,
        })

    static_audit = {
        "html_present": html_path.is_file(),
        "unknown_always_has_reason_in_payload": unknown_has_reason,
        "items": items,
        "missing_payload_fields": missing_payload,
        "missing_ui_displays": missing_ui,
        "pass_count": sum(1 for x in items if x["payload_ok"] and x["ui_rendered"]),
        "total_items": len(items),
    }
    runtime_probe = probe_live_window_runtime(live_url, timeout_s=timeout_s)

    return {
        "production_weight": PRODUCTION_WEIGHT,
        "static_contract_audit": static_audit,
        "runtime_8765_probe": runtime_probe,
        # Top-level aliases for convenience
        "html_present": static_audit["html_present"],
        "unknown_always_has_reason_in_payload": static_audit["unknown_always_has_reason_in_payload"],
        "items": static_audit["items"],
        "missing_payload_fields": static_audit["missing_payload_fields"],
        "missing_ui_displays": static_audit["missing_ui_displays"],
        "pass_count": static_audit["pass_count"],
        "total_items": static_audit["total_items"],
    }
