"""DPIM 标签旁路表：只合并新标签，不改原始成交文件。

键：代码 + 纳秒时间 + 价格 + 股数。已有标签不覆盖。
没有有效 NBBO 时标签为 ?，不用 tick 硬猜。
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_NY = ZoneInfo("America/New_York")

PRODUCTION_WEIGHT = 0.0


def _norm_num(value) -> str:
    if value is None or value == "":
        return ""
    try:
        return format(float(value), ".10g")
    except (TypeError, ValueError):
        return str(value)


def print_key(row: dict) -> str:
    ticker = str(row.get("ticker") or row.get("symbol") or row.get("代码") or "").upper()
    ns = row.get("ns")
    price = row.get("price") if row.get("price") is not None else row.get("价格")
    size = row.get("size") if row.get("size") is not None else row.get("股数")
    trade_id = str(row.get("trade_id") or row.get("成交编号") or "")
    return f"{ticker}|{ns}|{_norm_num(price)}|{_norm_num(size)}|{trade_id}"


def fallback_key(row: dict) -> str:
    ticker = str(row.get("ticker") or row.get("symbol") or row.get("代码") or "").upper()
    ns = row.get("ns")
    price = row.get("price") if row.get("price") is not None else row.get("价格")
    size = row.get("size") if row.get("size") is not None else row.get("股数")
    return f"{ticker}|{ns}|{_norm_num(price)}|{_norm_num(size)}|"


def trade_id_of(row: dict | None) -> str:
    if not row:
        return ""
    return str(row.get("trade_id") or row.get("成交编号") or "")


def resolve_label_day(preferred, rows=None) -> str:
    """Prefer a YYYY-MM-DD session day; otherwise use the first trade's ET date."""
    day = str(preferred or "")[:10]
    if _DAY.fullmatch(day):
        return day
    for row in rows or []:
        ns = row.get("ns") if isinstance(row, dict) else None
        if ns in (None, ""):
            continue
        try:
            return datetime.fromtimestamp(int(ns) / 1e9, tz=_NY).date().isoformat()
        except (TypeError, ValueError, OSError, OverflowError):
            continue
    return ""


def label_mtime(folder: Path, day: str) -> float:
    if not day:
        return -1.0
    path = label_path(folder, day)
    try:
        return path.stat().st_mtime
    except OSError:
        return -1.0


def lookup_label(row: dict, *maps: dict[str, dict] | None) -> dict | None:
    """Exact trade_id key first. Short-key fallback only if the two trade_ids do not both exist and differ."""
    key = print_key(row)
    for mapping in maps:
        if mapping and key in mapping:
            return mapping[key]
    short = fallback_key(row)
    row_tid = trade_id_of(row)
    for mapping in maps:
        if not mapping:
            continue
        cand = mapping.get(short)
        if not cand:
            continue
        cand_tid = trade_id_of(cand)
        if row_tid and cand_tid and row_tid != cand_tid:
            continue
        return cand
    return None


_INDEX_CACHE: dict[tuple[str, str], tuple[float, dict[str, dict]]] = {}


def label_index(folder: Path, day: str) -> dict[str, dict]:
    """Load labels once per file mtime. Keys include trade_id and a fallback without it."""
    folder = Path(folder)
    day = str(day)[:10]
    path = label_path(folder, day)
    mtime = path.stat().st_mtime if path.is_file() else -1.0
    cache_key = (str(folder), day)
    hit = _INDEX_CACHE.get(cache_key)
    if hit and hit[0] == mtime:
        return hit[1]
    index: dict[str, dict] = {}
    for row in load_labels(folder, day).values():
        full = print_key(row)
        short = fallback_key(row)
        index[full] = row
        # 没有 trade_id 的展示行用短键；短键冲突时不覆盖，避免错配。
        if short not in index:
            index[short] = row
        stored = str(row.get("key") or "")
        if stored and stored not in index:
            index[stored] = row
    _INDEX_CACHE[cache_key] = (mtime, index)
    return index


def label_path(folder: Path, day: str) -> Path:
    return Path(folder) / f"{str(day)[:10]}.jsonl"


def _front_of(row: dict) -> str:
    front = str(row.get("front") or row.get("label") or "?")
    mapped = {"BULL": "BUY", "BEAR": "SELL"}.get(front, front)
    return mapped if mapped in ("BUY", "SELL", "MID", "?") else "?"


def load_labels(folder: Path, day: str) -> dict[str, dict]:
    path = label_path(folder, day)
    out: dict[str, dict] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = str(row.get("key") or "")
        if not key:
            continue
        prev = out.get(key)
        # 后写的非 ? 可以升级先前的 ?；已有明确方向不改。文件只追加。
        if prev is None or (_front_of(prev) == "?" and _front_of(row) != "?"):
            out[key] = row
    return out


def merge_labels(folder: Path, day: str, rows: list[dict]) -> int:
    """Append new labels. A later non-? may upgrade an earlier ?. Never rewrite the file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    existing = load_labels(folder, day)
    fresh = []
    for row in rows:
        key = str(row.get("key") or print_key(row))
        if not key:
            continue
        item = dict(row)
        item["key"] = key
        if not item.get("front"):
            item["front"] = "?"
        if not item.get("grade"):
            item["grade"] = "U"
        prev = existing.get(key)
        if prev is not None and not (_front_of(prev) == "?" and _front_of(item) != "?"):
            continue
        fresh.append(item)
        existing[key] = item
    if not fresh:
        return 0
    path = label_path(folder, day)
    with path.open("a", encoding="utf-8") as fh:
        for item in fresh:
            fh.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(fresh)


def overlay_after_close(row: dict, labels: dict[str, dict] | None = None, store_rows: dict[str, dict] | None = None) -> dict:
    """If the live label is missing or ?, use the after-close label. Read-time only."""
    dpim = dict(row.get("dpim") or {})
    front = str(dpim.get("front") or "")
    if front and front != "?":
        dpim.setdefault("source", "live")
        row["dpim"] = dpim
        return row
    lab = lookup_label(row, labels, store_rows)
    if lab and str(lab.get("front") or "?") != "?":
        merged = dict(dpim)
        for field in ("front", "grade", "side", "position", "position_zh", "reason", "reason_zh", "attributes"):
            if lab.get(field) is not None:
                merged[field] = lab.get(field)
        if merged.get("reason") and not merged.get("reason_zh"):
            from quant_lab.dpim_resolve import REASON_ZH
            parts = [REASON_ZH.get(p, p) for p in str(merged.get("reason") or "").split(",") if p]
            merged["reason_zh"] = " / ".join(parts)
        merged["source"] = "after_close"
        row["dpim"] = merged
    else:
        dpim.setdefault("source", "live")
        row["dpim"] = dpim
    return row


def day_counts(folder: Path, day: str) -> dict:
    labels = load_labels(folder, day)
    fronts = {"BUY": 0, "SELL": 0, "MID": 0, "?": 0}
    grades = {"A": 0, "B": 0, "C": 0, "U": 0, "X": 0}
    for row in labels.values():
        front = row.get("front") if row.get("front") in fronts else "?"
        grade = row.get("grade") if row.get("grade") in grades else "U"
        fronts[front] += 1
        grades[grade] += 1
    return {"day": str(day)[:10], "n": len(labels), "front": fronts, "grade": grades}
