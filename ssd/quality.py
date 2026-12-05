"""Non-mutating validation for SSD metadata and per-symbol daily OHLCV files."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .data_access import _root


def _check_ohlcv(path: Path) -> dict:
    result = {"file": str(path), "rows": 0, "errors": [], "warnings": []}
    try:
        frame = pd.read_csv(path)
    except Exception as exc:  # malformed/unreadable file is reported, never repaired
        result["errors"].append(f"read_error:{type(exc).__name__}")
        return result
    result["rows"] = int(len(frame))
    date_col = next((c for c in ("Date", "date", "日期", "timestamp", "time") if c in frame), None)
    if date_col is None:
        result["errors"].append("missing_date_column")
    else:
        dates = pd.to_datetime(frame[date_col], errors="coerce", utc=True)
        if dates.isna().any():
            result["errors"].append("invalid_dates")
        if dates.duplicated().any():
            result["errors"].append("duplicate_timestamps")
        if not dates.dropna().is_monotonic_increasing:
            result["warnings"].append("timestamps_not_sorted")
    lower = {str(c).lower(): c for c in frame.columns}
    if all(k in lower for k in ("open", "high", "low", "close")):
        cols = {k: pd.to_numeric(frame[lower[k]], errors="coerce") for k in ("open", "high", "low", "close")}
        if any(v.isna().any() for v in cols.values()):
            result["errors"].append("non_numeric_ohlc")
        if ((cols["high"] < cols["low"]) | (cols["high"] < cols["open"]) |
                (cols["high"] < cols["close"]) | (cols["low"] > cols["open"]) |
                (cols["low"] > cols["close"])).any():
            result["errors"].append("invalid_ohlc_order")
    if "volume" in lower and (pd.to_numeric(frame[lower["volume"]], errors="coerce") < 0).any():
        result["errors"].append("negative_volume")
    if frame.empty:
        result["warnings"].append("empty_dataset")
    return result


def audit(root: str | Path | None = None, *, max_files: int | None = None) -> dict:
    """Audit the existing registry and data/kline files; does not modify data."""
    base = _root(root)
    data = base / "data"
    report = {"schema_version": 1, "canonical_store": "data/", "datasets": [], "files_checked": 0,
              "errors": [], "warnings": []}
    manifest_path = data / "prices_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for name, item in manifest.get("files", {}).items():
                if not isinstance(item.get("tickers"), int) or item["tickers"] <= 0:
                    report["errors"].append(f"price_manifest_invalid_tickers:{name}")
                if item.get("first_session") and item.get("last_session") and item["first_session"] > item["last_session"]:
                    report["errors"].append(f"price_manifest_invalid_range:{name}")
                report["datasets"].append({"name": name, "tickers": item.get("tickers"),
                                           "first_session": item.get("first_session"), "last_session": item.get("last_session")})
        except Exception as exc:
            report["errors"].append(f"price_manifest_unreadable:{type(exc).__name__}")
    else:
        report["warnings"].append("price_manifest_missing")
    files = sorted((data / "kline").glob("*.csv")) if (data / "kline").is_dir() else []
    if max_files is not None:
        files = files[:max_files]
    for path in files:
        item = _check_ohlcv(path)
        report["files_checked"] += 1
        report["errors"].extend(f"{path.name}:{e}" for e in item["errors"])
        report["warnings"].extend(f"{path.name}:{w}" for w in item["warnings"])
    if not files:
        report["warnings"].append("no_local_kline_files")
    report["status"] = "error" if report["errors"] else "ok"
    return report

