"""DPIM 标签旁路表：只合并新标签，不改原始成交文件。

键：代码 + 纳秒时间 + 价格 + 股数。已有标签不覆盖。
没有有效 NBBO 时标签为 ?，不用 tick 硬猜。
"""
from __future__ import annotations

import json
from pathlib import Path

PRODUCTION_WEIGHT = 0.0


def print_key(row: dict) -> str:
    ticker = str(row.get("ticker") or row.get("代码") or "").upper()
    ns = row.get("ns")
    price = row.get("price") if row.get("price") is not None else row.get("价格")
    size = row.get("size") if row.get("size") is not None else row.get("股数")
    trade_id = str(row.get("trade_id") or row.get("成交编号") or "")
    return f"{ticker}|{ns}|{price}|{size}|{trade_id}"


def label_path(folder: Path, day: str) -> Path:
    return Path(folder) / f"{str(day)[:10]}.jsonl"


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
        if key and key not in out:
            out[key] = row
    return out


def merge_labels(folder: Path, day: str, rows: list[dict]) -> int:
    """Append labels whose keys are not already stored. Never rewrite or delete the file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    existing = load_labels(folder, day)
    fresh = []
    for row in rows:
        key = str(row.get("key") or print_key(row))
        if not key or key in existing:
            continue
        item = dict(row)
        item["key"] = key
        if not item.get("front"):
            item["front"] = "?"
        if not item.get("grade"):
            item["grade"] = "U"
        fresh.append(item)
        existing[key] = item
    if not fresh:
        return 0
    path = label_path(folder, day)
    with path.open("a", encoding="utf-8") as fh:
        for item in fresh:
            fh.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(fresh)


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
