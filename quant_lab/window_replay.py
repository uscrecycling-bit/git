"""Open-burst replay for the 8766 trial gate. Local files or synthetic rows only.

Never opens OPRA / SIP. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

ET = ZoneInfo("America/New_York")
BURST_START = (9, 25)
BURST_END = (9, 45)
VOLUME_MULT = 3
PAGE_STALL_S = 2.0
DEFAULT_MEMORY_CAP_MB = 2048.0


def _ns_on(day: str, hour: int, minute: int, second: int = 0) -> int:
    stamp = datetime(int(day[:4]), int(day[5:7]), int(day[8:10]), hour, minute, second, tzinfo=ET)
    return int(stamp.timestamp() * 1_000_000_000)


def in_burst_window(ns: int, day: str) -> bool:
    start = _ns_on(day, *BURST_START)
    end = _ns_on(day, *BURST_END)
    return start <= int(ns) <= end


def _iter_jsonl(path: Path):
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def day_option_files(data_root: Path) -> list[tuple[str, Path, int]]:
    folder = Path(data_root) / "ocim01"
    found = []
    if not folder.is_dir():
        return found
    for path in folder.rglob("*.jsonl"):
        day = ""
        for part in path.parts:
            if len(part) == 10 and part[4] == "-" and part[7] == "-":
                day = part
                break
        if not day and path.stem[:10].count("-") == 2:
            day = path.stem[:10]
        if not day:
            continue
        try:
            n = sum(1 for _ in path.open(encoding="utf-8", errors="ignore"))
        except OSError:
            n = 0
        found.append((day, path, n))
    return found


def pick_heavy_day(data_root: Path) -> str | None:
    counts: dict[str, int] = {}
    for day, _path, n in day_option_files(data_root):
        counts[day] = counts.get(day, 0) + n
    dark = Path(data_root) / "dark"
    if dark.is_dir():
        for path in dark.glob("*.jsonl"):
            day = path.stem[:10]
            try:
                counts[day] = counts.get(day, 0) + sum(1 for _ in path.open(encoding="utf-8", errors="ignore"))
            except OSError:
                pass
    if not counts:
        return None
    return max(counts, key=counts.get)


def load_burst_records(data_root: Path, day: str | None = None) -> dict:
    root = Path(data_root)
    chosen = day or pick_heavy_day(root)
    options, dark = [], []
    if chosen:
        for d, path, _n in day_option_files(root):
            if d != chosen:
                continue
            for row in _iter_jsonl(path):
                ns = row.get("time") or row.get("ns") or row.get("t")
                try:
                    ns = int(ns)
                except (TypeError, ValueError):
                    continue
                if in_burst_window(ns, chosen):
                    options.append(row)
        dark_path = root / "dark" / f"{chosen}.jsonl"
        for row in _iter_jsonl(dark_path):
            ns = row.get("ns") or row.get("time")
            try:
                ns = int(ns)
            except (TypeError, ValueError):
                continue
            if in_burst_window(ns, chosen):
                dark.append(row)
    synthetic = False
    if not options:
        chosen = chosen or datetime.now(ET).date().isoformat()
        options = synthesize_burst(chosen)
        dark = synthesize_dark_burst(chosen)
        synthetic = True
    return {
        "day": chosen,
        "options": options,
        "dark": dark,
        "synthetic": synthetic,
        "base_option_n": len(options),
        "base_dark_n": len(dark),
    }


def synthesize_burst(day: str, n: int = 900) -> list[dict]:
    """Heavy open: 09:25–09:45, mix of combo and single-leg large prints."""
    start = _ns_on(day, 9, 25)
    span = 20 * 60 * 1_000_000_000
    rows = []
    tickers = ("SPY", "QQQ", "NVDA", "TSLA")
    for i in range(n):
        ns = start + int(i * span / max(1, n))
        ticker = tickers[i % len(tickers)]
        strike = 500 + (i % 40)
        right = "C" if i % 2 == 0 else "P"
        symbol = f"{ticker}270115{right}{strike * 1000:08d}"
        price, size = 5.0, 2200 + (i % 50)
        rows.append({
            "symbol": symbol,
            "price": price,
            "size": size,
            "premium": price * size * 100,
            "codes": ["I"] if i % 3 else ["I", "f"],
            "time": ns,
            "exchange": "C",
            "trade_id": f"burst-{i}",
            "replay": True,
        })
    return rows


def synthesize_dark_burst(day: str, n: int = 120) -> list[dict]:
    start = _ns_on(day, 9, 25)
    span = 20 * 60 * 1_000_000_000
    rows = []
    for i in range(n):
        ns = start + int(i * span / max(1, n))
        price = 100.0 + (i % 7) * 0.01
        size = 20_000
        rows.append({
            "id": f"dburst-{i}",
            "ns": ns,
            "time": datetime.fromtimestamp(ns / 1e9, ET).strftime("%H:%M:%S"),
            "ticker": ("SPY", "QQQ", "NVDA")[i % 3],
            "price": price,
            "size": size,
            "money": price * size,
            "exchange": "D",
            "replay": True,
        })
    return rows


def amplify(rows: list[dict], mult: int = VOLUME_MULT) -> list[dict]:
    """Repeat the burst so trial volume is at least 3x the source window."""
    out = []
    copies = max(1, int(mult))
    for copy in range(copies):
        for i, row in enumerate(rows):
            item = dict(row)
            tid = str(item.get("trade_id") or item.get("id") or i)
            item["trade_id"] = f"{tid}-x{copy}"
            item["id"] = f"{item.get('id') or tid}-x{copy}"
            item["replay"] = True
            try:
                item["time"] = int(item.get("time") or item.get("ns") or 0) + copy
            except (TypeError, ValueError):
                pass
            if "ns" in item:
                try:
                    item["ns"] = int(item["ns"]) + copy
                except (TypeError, ValueError):
                    pass
            out.append(item)
    return out


def option_trades_from_records(rows: list[dict]) -> list[dict]:
    trades = []
    for row in rows:
        symbol = row.get("symbol") or ((row.get("legs") or [{}])[0].get("symbol") if row.get("legs") else None)
        if not symbol:
            continue
        price = float(row.get("price") or ((row.get("legs") or [{}])[0].get("price") or 0) or 0)
        size = float(row.get("size") or ((row.get("legs") or [{}])[0].get("size") or 0) or 0)
        ns = row.get("time") or row.get("ns")
        try:
            ns = int(ns)
        except (TypeError, ValueError):
            continue
        trades.append({
            "symbol": symbol,
            "price": price,
            "size": size,
            "premium": float(row.get("premium") or row.get("money") or price * size * 100),
            "codes": row.get("codes") or ["I"],
            "time": ns,
            "exchange": row.get("exchange") or "C",
            "trade_id": str(row.get("trade_id") or row.get("event_key") or ns),
            "replay": True,
        })
    return trades
