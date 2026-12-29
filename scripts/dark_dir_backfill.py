"""Off-hours: re-resolve unresolved dark-pool rows for one session date from Alpaca SIP.

Uses each row's exact nanosecond timestamp. Observation only. Not investment advice.

The dark sidecar is named by the stock session day, which rolls at 20:00 ET
(not by UTC date). Evening prints on ET 2026-12-28 after 20:00 live in
``data/live_window/dark/2026-12-29.jsonl`` (or that day's hourly shards).

  python scripts/dark_dir_backfill.py --day 2026-12-29

``--day 2026-12-28`` also scans the adjacent session files so those evening
prints are not missed. After backfill, 8765 reloads the sidecar (restart, or
the next persist cycle merges resolved BUY/SELL into /data).

Keys come from the environment: APCA_API_KEY_ID / APCA_API_SECRET_KEY.
This script never prints those values.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import dark_side_resolve as dsr  # noqa: E402
from quant_lab.live_flow_view import dark_side  # noqa: E402
from quant_lab.live_record_io import load_sidecar, write_day_records  # noqa: E402
from quant_lab.live_tape import dark_print_key, dedupe_found, slim_dark  # noqa: E402


def _dark_dir(data_root: Path) -> Path:
    return Path(data_root) / "dark"


def session_scan_days(day: str) -> list[str]:
    """Requested session day plus the adjacent calendar days (20:00 ET rollover / UTC filename)."""
    base = pd.Timestamp(str(day)[:10])
    return [str((base + pd.Timedelta(days=delta)).date()) for delta in (-1, 0, 1)]


def load_day_rows(data_root: Path, day: str) -> list[dict]:
    path = _dark_dir(data_root) / f"{day}.jsonl"
    rows = load_sidecar(path)
    found = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        ticker, ns, price, size = row.get("ticker"), row.get("ns"), row.get("price"), row.get("size")
        if not ticker or ns is None or price is None or size is None:
            continue
        key = dark_print_key(ticker, ns, price, size, row.get("exchange") or "", row.get("trade_id") or "")
        found.append((key, dict(row)))
    return [row for _, row in dedupe_found(found)]


def _serializable(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if str(k).startswith("_"):
            continue
        if k == "at":
            continue
        if isinstance(v, pd.Timestamp):
            out[k] = v.isoformat()
        elif isinstance(v, tuple):
            out[k] = list(v)
        else:
            out[k] = v
    return out


def unresolved(row: dict) -> bool:
    slim = slim_dark(row | {"id": row.get("id") or 0, "ultra": bool(row.get("ultra"))})
    return dark_side(slim).get("dir") not in ("buy", "sell")


def _resolve_rows(rows: list[dict], cache: dsr.DirCache, *, allow_network: bool) -> tuple[int, int]:
    resolved = failed = 0
    for row in rows:
        if row.get("ns") is not None and row.get("at") is None:
            row["at"] = pd.Timestamp(int(row["ns"]), tz="UTC").tz_convert(ad.NY)
        if not unresolved(row):
            dsr.apply_side_fields(row)
            continue
        try:
            dsr.resolve_row(row, cache=cache, allow_network=allow_network)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"dark resolve failed {row.get('ticker')} ns={row.get('ns')}: {type(exc).__name__}", flush=True)
            dsr.apply_side_fields(row)
            continue
        if unresolved(row):
            failed += 1
        else:
            resolved += 1
    return resolved, failed


def backfill_day(day: str, data_root: Path, *, allow_network: bool = True) -> dict:
    if allow_network and not ad.has_keys():
        raise SystemExit("missing APCA_API_KEY_ID / APCA_API_SECRET_KEY in the environment")
    cache = dsr.DirCache(_dark_dir(data_root).parent / "dark_dir")
    scanned = []
    totals = {"rows": 0, "unresolved_before": 0, "resolved": 0, "unresolved_after": 0,
              "failed": 0, "buy": 0, "sell": 0}
    for scan_day in session_scan_days(day):
        rows = load_day_rows(data_root, scan_day)
        if not rows:
            continue
        scanned.append(scan_day)
        before = sum(1 for r in rows if unresolved(r))
        resolved, failed = _resolve_rows(rows, cache, allow_network=allow_network)
        write_day_records(_dark_dir(data_root), scan_day, [_serializable(r) for r in rows])
        after = sum(1 for r in rows if unresolved(r))
        buy = sum(1 for r in rows if dark_side(slim_dark(r | {"id": 0, "ultra": False})).get("dir") == "buy")
        sell = sum(1 for r in rows if dark_side(slim_dark(r | {"id": 0, "ultra": False})).get("dir") == "sell")
        totals["rows"] += len(rows)
        totals["unresolved_before"] += before
        totals["resolved"] += resolved
        totals["unresolved_after"] += after
        totals["failed"] += failed
        totals["buy"] += buy
        totals["sell"] += sell
        print(f"scanned dark/{scan_day} rows={len(rows)} unresolved {before} -> {after}", flush=True)
    cache.save()
    return {"day": day, "scanned": scanned, **totals}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Re-resolve unresolved dark-pool directions for one ET date")
    p.add_argument("--day", required=True,
                   help="Stock session date YYYY-MM-DD (rolls at 20:00 ET). Adjacent day files are also scanned.")
    p.add_argument("--data-root", default=str(ROOT / "data" / "live_window"),
                   help="live_window data root (default: data/live_window)")
    args = p.parse_args(argv)
    day = str(args.day)[:10]
    stats = backfill_day(day, Path(args.data_root), allow_network=True)
    print(
        f"{stats['day']} scanned={','.join(stats.get('scanned') or [])} rows={stats['rows']} "
        f"unresolved {stats['unresolved_before']} -> {stats['unresolved_after']} "
        f"resolved={stats['resolved']} buy={stats['buy']} sell={stats['sell']} failed={stats['failed']}",
        flush=True,
    )
    return 0 if stats["unresolved_after"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
