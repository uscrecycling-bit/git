"""Shared SQM published-result reader for downstream report consumers."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

def load_formal_results(path: Path) -> dict[str, dict]:
    """Read the latest published SQM CSV without inventing a fallback decision."""
    path = Path(path)
    if not path.is_file():
        return {}
    frame = pd.read_csv(path, dtype={"代码": str})
    required = {"代码", "price_as_of", "统一结论", "统一仓位", "正式状态"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"SQM result is missing columns: {sorted(missing)}")
    frame = frame.copy()
    frame["代码"] = frame["代码"].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)
    if frame["代码"].duplicated().any():
        raise ValueError("SQM result contains duplicate ticker rows")
    parsed = pd.to_datetime(frame["price_as_of"], errors="coerce")
    result = {}
    for (_, row), stamp in zip(frame.iterrows(), parsed):
        position = pd.to_numeric(row["统一仓位"], errors="coerce")
        result[row["代码"]] = {"as_of": None if pd.isna(stamp) else stamp.date().isoformat(),
                               "conclusion": None if pd.isna(row["统一结论"]) else str(row["统一结论"]),
                               "position": float(position) if pd.notna(position) else 0.0,
                               "source_status": str(row["正式状态"]).strip()}
    return result

def current_result(results: dict[str, dict], ticker: str, as_of) -> dict:
    """Return a formal result only when its source bar matches the requested session."""
    item = results.get(str(ticker).strip().upper().replace(".", "-"))
    expected = pd.Timestamp(as_of).date().isoformat()
    if item is None:
        return {"status": "missing", "as_of": None, "conclusion": None, "position": 0.0}
    if item.get("as_of") != expected or item.get("source_status", "current") != "current" or not item.get("conclusion"):
        return {"status": "stale", "as_of": item.get("as_of"), "conclusion": None, "position": 0.0}
    return {"status": "current", **item}
