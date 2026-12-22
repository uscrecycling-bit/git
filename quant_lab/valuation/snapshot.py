"""估值输入 → sqrc.data_snapshot.v1 字典。字段和哈希算法与 PR #168 的 DataSnapshot 一致，合并后可以直接构造；不依赖、不修改 #168 的文件。"""
from __future__ import annotations

import hashlib
import json
import math

from .facts import Facts

REQUIRED = ("rev", "gross", "ebit", "ni", "cash", "debt", "equity", "fcf", "da", "rev_yoy", "eps_yoy", "beta")


def _clean(v):
    if isinstance(v, float):
        return round(v, 8) if math.isfinite(v) else None
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    return [_clean(x) for x in v] if isinstance(v, (list, tuple)) else v


def _hash(x) -> str:
    return hashlib.sha256(json.dumps(_clean(x), sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode()).hexdigest()


def to_snapshot(f: Facts, generated_at: str) -> dict:
    need = tuple(k for k in REQUIRED if not (f.business in ("bank", "reit") and k in ("gross", "ebit", "cash", "debt", "fcf", "da")))
    miss = [k for k in need if getattr(f, k) is None]
    cov = round(1 - len(miss) / len(need), 4)
    status = "ok" if not miss and not f.notes else "partial"
    d = {"instrument_id": f"US.{f.symbol}", "symbol": f.symbol, "dataset": "valuation_fundamentals", "frequency": "quarterly_ttm", "session": "regular",
         "as_of": f.price_as_of, "event_time": f.period_end, "available_at": f.available_from, "source": f.sources.get("财报", "SEC"), "provider": "SEC EDGAR + SQRC", "feed": "companyfacts",
         "adjustment": "split_adjusted_to_as_of", "units": "USD_bn;USD_per_share;shares_bn"}
    payload = _clean(f.to_dict())
    h = _hash(d | {"quality_status": status, "coverage": cov, "missing_fields": miss, "payload": payload})
    return {"schema_version": "sqrc.data_snapshot.v1", "snapshot_id": f"snap:valuation_fundamentals:{f.symbol}:{f.price_as_of}:{h[:16]}", "content_hash": h, "manifest_version": "c01.v2",
            "asset_class": "equity", "timezone": "America/New_York", "calendar_version": "XNYS", "generated_at": generated_at, "license_scope": "public_filings_and_derived", "corporate_action_version": "alpaca.splits.v1",
            **d, "quality": {"status": status, "coverage": cov, "missing_fields": miss, "reason": "；".join(f.notes), "checked_at": generated_at, "is_realtime": False}, "payload": payload}
