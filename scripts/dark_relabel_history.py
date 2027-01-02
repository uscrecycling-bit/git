"""Re-label historical dark-pool ? prints with Method 1 (SIP NBBO 60/40).

Runs on the home PC. Reads local dark sidecars and local quotes. After the
close, missing quotes may be fetched from Alpaca SIP with cache and rate
limits (APCA_API_KEY_ID / APCA_API_SECRET_KEY). Writes a separate labels file
that 看盘 reads. Never overwrites raw prints, never uses a tick test, never
commits ticks, quotes, or labels.

  python scripts/dark_relabel_history.py --data-root data/live_window --dry-run
  python scripts/dark_relabel_history.py --data-root data/live_window --after-close

Observation only. PRODUCTION_WEIGHT stays 0.0. Not investment advice.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab.dark_quote_label import (  # noqa: E402
    apply_method1_if_unknown,
    canonical_label,
    classify_row_quote_6040,
    resolution_summary,
    stamp_session,
)
from quant_lab.dpim_labels import label_index, lookup_label, merge_labels, print_key  # noqa: E402
from quant_lab.dpim_resolve import (  # noqa: E402
    QUOTE_FETCH_LOOKBACK_S,
    QuoteIndex,
    acquire_dark_budget,
    attach_dpim,
    dark_budget_kind,
    fetch_quotes_window,
    latest_prior_quote,
    sip_history_ready,
)
from quant_lab.live_record_io import load_sidecar  # noqa: E402
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0

NY = ZoneInfo("America/New_York")
FREE_TIER_PER_MIN = 200
MIN_INTERVAL_S = 60.0 / FREE_TIER_PER_MIN


def _data_root(raw: str) -> Path:
    return Path(raw)


def _iter_dark_rows(data_root: Path):
    dark = Path(data_root) / "dark"
    if not dark.is_dir():
        return
    seen = set()
    paths = list(sorted(dark.glob("*.jsonl"))) + list(sorted(dark.glob("*.jsonl.zst")))
    for day_dir in sorted(p for p in dark.iterdir() if p.is_dir()):
        paths.extend(sorted(day_dir.glob("*.jsonl")))
        paths.extend(sorted(day_dir.glob("*.jsonl.zst")))
        paths.extend(sorted(day_dir.glob("*.jsonl.gz")))
    for path in paths:
        day = path.stem[:10] if path.parent == dark else path.parent.name[:10]
        if len(day) != 10:
            continue
        try:
            rows = load_sidecar(path if path.suffix != ".zst" else path)
        except Exception:
            try:
                rows = load_sidecar(path)
            except Exception:
                continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            key = (day, print_key(row))
            if key in seen:
                continue
            seen.add(key)
            yield day, row


def _load_local_quotes(data_root: Path, day: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    folders = [
        Path(data_root) / "nbbo_quotes",
        Path(data_root) / "dark_quote_cache" / day,
        Path(data_root) / "dark_quote_cache",
    ]
    for folder in folders:
        if not folder.exists():
            continue
        files = []
        if folder.is_file():
            files = [folder]
        else:
            files = list(folder.glob(f"*{day}*")) + list(folder.glob(f"{day}/*"))
            if folder.name == day:
                files.extend(folder.glob("*.jsonl"))
        for path in files:
            if not path.is_file():
                continue
            try:
                rows = load_sidecar(path) if path.suffix in {".jsonl", ".zst", ".gz"} or ".jsonl" in path.name else []
            except Exception:
                rows = []
            if path.suffix == ".json" and not rows:
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    rows = payload if isinstance(payload, list) else payload.get("quotes") or []
                except Exception:
                    rows = []
            for q in rows:
                if not isinstance(q, dict):
                    continue
                symbol = str(q.get("symbol") or q.get("S") or q.get("ticker") or "").upper()
                if not symbol:
                    continue
                item = {
                    "t": q.get("t") or q.get("quote_ts") or q.get("ns"),
                    "bp": q.get("bp", q.get("bid")),
                    "ap": q.get("ap", q.get("ask")),
                    "bs": q.get("bs", q.get("bid_size")),
                    "as": q.get("as", q.get("ask_size")),
                }
                out.setdefault(symbol, []).append(item)
    return out


def _cache_path(data_root: Path, day: str, symbol: str) -> Path:
    return Path(data_root) / "dark_quote_cache" / day / f"{symbol}.jsonl"


def _read_cache(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _write_cache(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


class RateLimit:
    def __init__(self, per_min: int = FREE_TIER_PER_MIN):
        self.min_interval = 60.0 / max(1, int(per_min))
        self.last = 0.0
        self.calls = 0

    def wait(self) -> None:
        now = time.monotonic()
        gap = self.last + self.min_interval - now
        if gap > 0:
            time.sleep(gap)
        self.last = time.monotonic()
        self.calls += 1


def _attach_local_quote(row: dict, quotes_by_symbol: dict[str, list[dict]]) -> dict:
    if row.get("quote_ts") is not None and (row.get("bid") is not None or row.get("q")):
        return row
    symbol = str(row.get("ticker") or row.get("symbol") or "").upper()
    ns = row.get("ns")
    quotes = quotes_by_symbol.get(symbol) or []
    if ns is None or not quotes:
        return row
    picked = latest_prior_quote(QuoteIndex(quotes), int(ns))
    if not picked:
        return row
    row["bid"] = picked.get("bp", picked.get("bid"))
    row["ask"] = picked.get("ap", picked.get("ask"))
    row["quote_ts"] = picked.get("t") or picked.get("quote_ts")
    row["q"] = [row["bid"], row["ask"]]
    return row


def _label_payload(row: dict, got: dict) -> dict:
    label = canonical_label(got.get("label") or got.get("front"))
    front = {"BULL": "BUY", "BEAR": "SELL", "MID": "MID"}.get(label, "?")
    return {
        "key": print_key(row),
        "ticker": row.get("ticker") or row.get("symbol"),
        "ns": row.get("ns"),
        "price": row.get("price"),
        "size": row.get("size"),
        "trade_id": row.get("trade_id") or "",
        "money": row.get("money"),
        "front": front,
        "label": label,
        "source": "quote_6040" if label != "?" else "",
        "confidence": got.get("confidence") or "",
        "session": got.get("session") or row.get("session"),
        "reason": got.get("reason") or "",
        "reason_zh": got.get("reason_zh") or "",
        "quote_age_ms": got.get("quote_age_ms"),
        "weight": PRODUCTION_WEIGHT,
    }


def _before_rows(day_rows: list[dict], dpim_folder: Path, day: str) -> list[dict]:
    labels = label_index(dpim_folder, day) if dpim_folder else {}
    out = []
    for raw in day_rows:
        row = dict(raw)
        stamp_session(row)
        try:
            attach_dpim(row)
        except Exception:
            row["dpim"] = {"front": "?"}
        lab = lookup_label(row, labels)
        if lab and canonical_label(lab.get("front") or lab.get("label")) != "?":
            row["dpim"] = dict(row.get("dpim") or {})
            row["dpim"]["front"] = lab.get("front") or lab.get("label")
        out.append(row)
    return out


def relabel_day(day: str, rows: list[dict], *, data_root: Path, labels: Path, dpim_folder: Path,
                allow_network: bool, dry_run: bool, limiter: RateLimit, now_ns: int | None = None) -> dict:
    prints = []
    for row in rows:
        money = float(row.get("money") or 0) or float(row.get("price") or 0) * float(row.get("size") or 0)
        if money < 1_000_000:
            continue
        item = dict(row)
        item["money"] = money
        stamp_session(item)
        prints.append(item)
    before = resolution_summary(_before_rows(prints, dpim_folder, day))
    quotes_by_symbol = _load_local_quotes(data_root, day)
    for symbol in list(quotes_by_symbol):
        cached = _read_cache(_cache_path(data_root, day, symbol))
        if cached:
            quotes_by_symbol[symbol] = list(quotes_by_symbol[symbol]) + cached

    need_fetch: dict[str, list[dict]] = {}
    prepared = []
    existing = label_index(labels, day)
    for row in prints:
        current = dict(row)
        try:
            attach_dpim(current)
        except Exception:
            current["dpim"] = {"front": "?"}
        lab = lookup_label(current, label_index(dpim_folder, day))
        if lab and canonical_label(lab.get("front")) != "?":
            current.setdefault("dpim", {})["front"] = lab.get("front")
        _attach_local_quote(current, quotes_by_symbol)
        apply_method1_if_unknown(current)
        if canonical_label((current.get("dpim") or {}).get("front")) == "?" and allow_network:
            if sip_history_ready(current.get("ns"), now_ns=now_ns) and ad.has_keys():
                need_fetch.setdefault(str(current.get("ticker") or "").upper(), []).append(current)
        prepared.append(current)

    fetched = 0
    if allow_network and need_fetch and ad.has_keys():
        for symbol, group in need_fetch.items():
            nss = [int(r["ns"]) for r in group if r.get("ns") is not None]
            if not nss:
                continue
            cache_file = _cache_path(data_root, day, symbol)
            cached = _read_cache(cache_file)
            quotes = list(cached)
            start = min(nss) - int(QUOTE_FETCH_LOOKBACK_S * 1_000_000_000)
            end = max(nss)
            limiter.wait()
            try:
                with dark_budget_kind():
                    acquire_dark_budget()
                    fresh = fetch_quotes_window(symbol, start, end)
            except Exception:
                fresh = []
            if fresh:
                quotes.extend(fresh)
                if not dry_run:
                    _write_cache(cache_file, quotes)
                fetched += 1
            quotes_by_symbol[symbol] = quotes
            index = QuoteIndex(quotes)
            for row in group:
                picked = latest_prior_quote(index, int(row["ns"]))
                if picked:
                    row["bid"] = picked.get("bp", picked.get("bid"))
                    row["ask"] = picked.get("ap", picked.get("ask"))
                    row["quote_ts"] = picked.get("t")
                    row["q"] = [row["bid"], row["ask"]]
                apply_method1_if_unknown(row)

    after_rows = []
    to_write = []
    for row in prepared:
        apply_method1_if_unknown(row)
        after_rows.append(row)
        dpim = row.get("dpim") or {}
        prev = lookup_label(row, existing)
        if prev and canonical_label(prev.get("label") or prev.get("front")) != "?":
            continue
        if canonical_label(dpim.get("front")) == "?" and str(dpim.get("source") or "") != "quote_6040":
            got = classify_row_quote_6040(row)
            to_write.append(_label_payload(row, got))
            continue
        if str(dpim.get("source") or "") == "quote_6040":
            to_write.append(_label_payload(row, {
                "label": dpim.get("label") or canonical_label(dpim.get("front")),
                "front": dpim.get("front"),
                "confidence": dpim.get("confidence"),
                "session": dpim.get("session"),
                "reason": dpim.get("reason"),
                "reason_zh": dpim.get("reason_zh"),
                "quote_age_ms": dpim.get("quote_age_ms"),
            }))
    written = 0
    if not dry_run and to_write:
        written = merge_labels(labels, day, to_write)
    after = resolution_summary(after_rows)
    return {
        "day": day,
        "before": before,
        "after": after,
        "written": written,
        "fetched_symbols": fetched,
        "dry_run": dry_run,
        "remaining_unknown_reasons": after.get("unknown_reasons") or {},
    }


def after_close_ok(now: datetime | None = None) -> bool:
    now = now or datetime.now(NY)
    if now.tzinfo is None:
        now = now.replace(tzinfo=NY)
    else:
        now = now.astimezone(NY)
    return (now.hour, now.minute) >= (16, 20)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Re-label historical ? dark prints with Method 1")
    p.add_argument("--data-root", default="data/live_window")
    p.add_argument("--labels", default="", help="default: <data-root>/dark_quote_labels")
    p.add_argument("--dpim-labels", default="", help="default: <data-root>/dpim_labels")
    p.add_argument("--day", default="")
    p.add_argument("--from", dest="date_from", default="")
    p.add_argument("--to", dest="date_to", default="")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--after-close", action="store_true", help="allow SIP quote fetch after 16:20 ET")
    p.add_argument("--offline", action="store_true", help="never call Alpaca")
    p.add_argument("--force", action="store_true", help="allow fetch before 16:20 on a historical day")
    args = p.parse_args(argv)

    data_root = _data_root(args.data_root)
    labels = Path(args.labels) if args.labels else data_root / "dark_quote_labels"
    dpim_folder = Path(args.dpim_labels) if args.dpim_labels else data_root / "dpim_labels"
    by_day: dict[str, list[dict]] = {}
    for day, row in _iter_dark_rows(data_root):
        if args.day and day != args.day[:10]:
            continue
        if args.date_from and day < args.date_from[:10]:
            continue
        if args.date_to and day > args.date_to[:10]:
            continue
        by_day.setdefault(day, []).append(row)

    today = datetime.now(NY).date().isoformat()
    historical = bool(by_day) and all(day < today for day in by_day)
    allow_network = (not args.offline) and args.after_close and (after_close_ok() or historical or args.force)
    if args.after_close and not allow_network and not args.offline:
        print("未到美东 16:20，盘中不向 Alpaca 补报价。可用 --offline 或 --dry-run。")
        allow_network = False

    limiter = RateLimit()
    reports = []
    for day in sorted(by_day):
        reports.append(relabel_day(
            day, by_day[day], data_root=data_root, labels=labels, dpim_folder=dpim_folder,
            allow_network=allow_network, dry_run=args.dry_run, limiter=limiter,
        ))
        rec = reports[-1]
        b, a = rec["before"], rec["after"]
        print(
            f"{day} 笔数分辨率 {b['count_resolution']:.1%} → {a['count_resolution']:.1%}  "
            f"金额 {b['amount_resolution']:.1%} → {a['amount_resolution']:.1%}  "
            f"仍? {a['labels'].get('?', 0)}  原因 {a.get('unknown_reasons')}"
        )
    print(json.dumps({
        "days": reports,
        "network": allow_network,
        "dry_run": args.dry_run,
        "labels": str(labels),
        "weight": PRODUCTION_WEIGHT,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
