"""DPIM 标签旁路表：只合并新标签，不改原始成交文件。

键：代码 + 纳秒时间 + 价格 + 股数。已有标签不覆盖。
没有有效 NBBO 时标签为 ?，不用 tick 硬猜。
"""
from __future__ import annotations

import json
from pathlib import Path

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
    front = str(row.get("front") or "?")
    return front if front in ("BUY", "SELL", "MID", "?") else "?"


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
    key = print_key(row)
    short = fallback_key(row)
    lab = (labels or {}).get(key) or (store_rows or {}).get(key)
    if not lab:
        lab = (labels or {}).get(short) or (store_rows or {}).get(short)
    if lab and str(lab.get("front") or "?") != "?":
        merged = dict(dpim)
        for field in ("front", "grade", "side", "position", "reason", "attributes"):
            if lab.get(field) is not None:
                merged[field] = lab.get(field)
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
