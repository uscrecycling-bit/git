"""Versioned OCIM-01 private archive tables. Never overwrites the 19-col CSV."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

SCHEMA_VERSION = "sqrc-ocim-01-archive-v1"
TABLES = (
    "option_ocim_trades",
    "option_ocim_quotes",
    "option_ocim_quotes_raw",
    "option_ocim_match",
    "option_ocim_combos",
    "option_ocim_quality",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def _atomic_write(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_jsonl_gz(path: Path, rows: list[dict]) -> str:
    payload = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows).encode("utf-8")
    blob = gzip.compress(payload, compresslevel=6, mtime=0)
    _atomic_write(path, blob)
    return sha256_bytes(blob)


def write_json(path: Path, obj: dict) -> str:
    blob = (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write(path, blob)
    return sha256_bytes(blob)


def read_jsonl_gz(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    raw = gzip.decompress(path.read_bytes()).decode("utf-8")
    out = []
    for line in raw.splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def quality_summary(trades: list[dict], quotes: list[dict], matches: list[dict], coverage: dict | None = None) -> dict:
    n = len(trades)
    causal = sum(1 for t in trades if t.get("quote_quality") == "CAUSAL_OK")
    ages = sorted(t["quote_age_ms"] for t in trades if t.get("quote_quality") == "CAUSAL_OK" and t.get("quote_age_ms") is not None)
    def pct(p):
        if not ages:
            return None
        i = min(len(ages) - 1, max(0, int(round((p / 100) * (len(ages) - 1)))))
        return ages[i]
    depth = sum(1 for t in trades if t.get("bid_size") is not None and t.get("ask_size") is not None)
    multi = [t for t in trades if (t.get("condition_flags") or {}).get("multi_leg")]
    small = [t for t in multi if t.get("below_display_threshold")]
    missing_reasons: dict[str, int] = {}
    for t in trades:
        if t.get("quote_quality") != "CAUSAL_OK":
            missing_reasons[t.get("quote_quality") or "MISSING"] = missing_reasons.get(t.get("quote_quality") or "MISSING", 0) + 1
        for flag in t.get("data_quality") or []:
            missing_reasons[flag] = missing_reasons.get(flag, 0) + 1
    return {
        "schema_version": SCHEMA_VERSION,
        "production_weight": PRODUCTION_WEIGHT,
        "trade_count": n,
        "quote_event_count": len(quotes),
        "match_count": len(matches),
        "underlyings": sorted({t.get("underlying") for t in trades if t.get("underlying")}),
        "contracts": len({t.get("symbol") for t in trades if t.get("symbol")}),
        "causal_quote_rate": None if n == 0 else round(causal / n, 4),
        "quote_age_ms_p50": pct(50),
        "quote_age_ms_p90": pct(90),
        "depth_complete_rate": None if n == 0 else round(depth / n, 4),
        "timestamp_precision": "nanosecond",
        "multileg_count": len(multi),
        "multileg_small_leg_count": len(small),
        "missing_reasons": missing_reasons,
        "coverage": coverage or {},
        "accuracy": "N/A",
        "notes": "Coverage is not accuracy. Native complex id and Level2/COB are unavailable from Alpaca.",
    }


def write_archive(
    folder: str | Path,
    day: str,
    *,
    trades: list[dict],
    quotes: list[dict],
    matches: list[dict],
    combos: list[dict],
    coverage: dict | None = None,
) -> dict:
    """Write compressed daily tables + manifest. Idempotent when checksums match."""
    root = Path(folder)
    day = str(day)[:10]
    quality = quality_summary(trades, quotes, matches, coverage)
    planned = {
        "option_ocim_trades": (root / "option_ocim_trades" / f"{day}.jsonl.gz", trades),
        "option_ocim_quotes": (root / "option_ocim_quotes" / f"{day}.jsonl.gz", quotes),
        "option_ocim_match": (root / "option_ocim_match" / f"{day}.jsonl.gz", matches),
        "option_ocim_combos": (root / "option_ocim_combos" / f"{day}.jsonl.gz", combos),
    }
    manifest_path = root / "option_ocim_quality" / f"{day}.manifest.json"
    files = {}
    for name, (path, rows) in planned.items():
        files[name] = {"path": str(path.relative_to(root)), "rows": len(rows)}
    quality_path = root / "option_ocim_quality" / f"{day}.json"
    if manifest_path.is_file() and quality_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            same = old.get("schema_version") == SCHEMA_VERSION and old.get("day") == day
            if same:
                for name, (path, _rows) in planned.items():
                    if not path.is_file() or sha256_file(path) != (old.get("files") or {}).get(name, {}).get("sha256"):
                        same = False
                        break
                if same and sha256_file(quality_path) == (old.get("files") or {}).get("option_ocim_quality", {}).get("sha256"):
                    return {"idempotent": True, "manifest": old, "day": day}
        except Exception:
            pass

    checksums = {}
    for name, (path, rows) in planned.items():
        checksums[name] = write_jsonl_gz(path, rows)
        files[name]["sha256"] = checksums[name]
    q_sum = write_json(quality_path, quality | {"day": day})
    files["option_ocim_quality"] = {"path": str(quality_path.relative_to(root)), "sha256": q_sum, "rows": 1}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "day": day,
        "production_weight": PRODUCTION_WEIGHT,
        "files": files,
        "csv_compat": {"option_trades": "19-col unchanged", "option_tickets": "unchanged"},
    }
    write_json(manifest_path, manifest)
    return {"idempotent": False, "manifest": manifest, "day": day}


def append_quote_shard(folder: str | Path, day: str, rows: list[dict]) -> dict:
    """Append an immutable, content-addressed raw quote shard and a versioned manifest."""
    root = Path(folder) / "option_ocim_quotes_raw" / str(day)[:10]
    root.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n" for row in rows).encode("utf-8")
    blob = gzip.compress(payload, compresslevel=6, mtime=0)
    digest = sha256_bytes(blob)
    shard = root / f"{digest}.jsonl.gz"
    if shard.exists():
        if sha256_file(shard) != digest:
            raise RuntimeError("existing quote shard checksum mismatch")
    else:
        _atomic_write(shard, blob)
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != "sqrc-option-raw-quotes-v1" or manifest.get("day") != str(day)[:10]:
            raise RuntimeError("raw quote manifest schema/day conflict")
    else:
        manifest = {"schema_version": "sqrc-option-raw-quotes-v1", "day": str(day)[:10], "shards": []}
    item = {"path": shard.name, "sha256": digest, "rows": len(rows)}
    if item not in manifest["shards"]:
        manifest["shards"].append(item)
        manifest["shards"].sort(key=lambda part: part["sha256"])
    _atomic_write(manifest_path, (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return {"quote_shard": item, "quote_shard_count": len(manifest["shards"]), "manifest": str(manifest_path.relative_to(Path(folder)))}


def matches_from_trades(trades: list[dict], quote_events: list[dict] | None = None) -> list[dict]:
    """Causally link trades to pre-trade quotes; post-trade quotes are diagnostic only."""
    from bisect import bisect_left, bisect_right
    by_symbol: dict[str, list[dict]] = {}
    for event in quote_events or []:
        if event.get("symbol"):
            by_symbol.setdefault(str(event["symbol"]), []).append(event)
    times_by_symbol = {}
    for symbol, events in by_symbol.items():
        events.sort(key=lambda e: (e.get("event_ts_ns", e.get("quote_ts", 0)) or 0,
                                   e.get("receive_ts_ns", e.get("received_at", 0)) or 0))
        times_by_symbol[symbol] = [int(e.get("event_ts_ns", e.get("quote_ts", 0)) or 0) for e in events]
    out = []
    for trade in trades:
        symbol, trade_ns, trade_recv = str(trade.get("symbol") or ""), trade.get("execution_ts"), trade.get("received_at")
        events, times = by_symbol.get(symbol, []), times_by_symbol.get(symbol, [])
        prior, preceding, post = [], [], []
        if trade_ns is not None and events:
            end = bisect_right(times, int(trade_ns))
            start = bisect_left(times, int(trade_ns) - 2_000_000_000, 0, end)
            for event in reversed(events[start:end]):
                recv = event.get("receive_ts_ns", event.get("received_at"))
                if trade_recv is None or recv is None or int(recv) > int(trade_recv):
                    continue
                preceding.append(event)
                bid, ask = event.get("bid_price", event.get("bid")), event.get("ask_price", event.get("ask"))
                try:
                    valid = bid is not None and ask is not None and float(bid) > 0 and float(ask) > float(bid)
                except (TypeError, ValueError):
                    valid = False
                if valid:
                    prior.append(event)
                    if len(prior) == 1 and len(preceding) >= 3:
                        break
            post_i = bisect_right(times, int(trade_ns))
            if post_i < len(events) and times[post_i] - int(trade_ns) <= 2_000_000_000:
                post = [events[post_i]]
        chosen = prior[0] if prior else None
        bid = ask = midpoint = spread = position = age = None
        if chosen:
            bid, ask = chosen.get("bid_price", chosen.get("bid")), chosen.get("ask_price", chosen.get("ask"))
            spread, midpoint = float(ask) - float(bid), (float(ask) + float(bid)) / 2
            age = int(trade_ns) - int(chosen.get("event_ts_ns", chosen.get("quote_ts")))
            if spread > 0 and trade.get("price") is not None:
                position = (float(trade["price"]) - float(bid)) / spread
        out.append({
            "schema_version": SCHEMA_VERSION, "event_key": trade.get("event_key"), "symbol": symbol,
            "execution_ts": trade_ns, "trade_received_at": trade_recv,
            "prev_valid_quote_id": chosen.get("event_id") if chosen else None,
            "preceding_quote_ids": [q.get("event_id") for q in reversed(preceding[:3]) if q.get("event_id")],
            "first_post_quote_id": post[0].get("event_id") if post else None,
            "quote_ts": chosen.get("event_ts_ns", chosen.get("quote_ts")) if chosen else trade.get("quote_ts"),
            "quote_received_at": chosen.get("receive_ts_ns", chosen.get("received_at")) if chosen else trade.get("quote_received_at"),
            "quote_age_ns": age,
            "receive_lag_ns": None if chosen is None or chosen.get("receive_ts_ns") is None else int(chosen["receive_ts_ns"]) - int(chosen.get("event_ts_ns", chosen.get("quote_ts"))),
            "spread": spread, "midpoint": midpoint, "relative_fill_position": position,
            "match_method": "causal_event_time_and_receive_time" if chosen else "unmatched",
            "missing_reason": None if chosen else ("NO_PRETRADE_QUOTE_IN_WINDOW" if preceding else "NO_PRETRADE_QUOTE_CAPTURED"),
            "quote_quality": "CAUSAL_OK" if chosen else trade.get("quote_quality"),
            "post_trade_diagnostic_only": bool(post), "legacy_key": None,
        })
    return out


def quote_window(events: list[dict], trade: dict, window_ns: int = 2_000_000_000) -> list[dict]:
    """Keep quote events in [-2s, +2s] around the trade for review. Post-trade stays diagnostic."""
    ts = trade.get("execution_ts")
    symbol = trade.get("symbol")
    if ts is None:
        return []
    out = []
    for ev in events:
        if ev.get("symbol") != symbol or ev.get("quote_ts") is None:
            continue
        if abs(int(ev["quote_ts"]) - int(ts)) <= int(window_ns) or abs(int(ev.get("received_at") or ev["quote_ts"]) - int(ts)) <= int(window_ns):
            row = dict(ev)
            row["window"] = "pre" if int(ev["quote_ts"]) <= int(ts) else "post_diagnostic"
            out.append(row)
    return out
