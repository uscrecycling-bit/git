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


_QUOTE_RANK = {"CAUSAL_OK": 5, "LOCKED": 3, "CROSSED": 3, "STALE": 2, "FUTURE": 1, "MISSING": 0}


def _trade_merge_key(row: dict) -> str:
    if row.get("event_key"):
        return str(row["event_key"])
    return "|".join(str(row.get(k) or "") for k in ("symbol", "execution_ts", "price", "size", "trade_id", "occurrence_index"))


def _quote_merge_key(row: dict) -> tuple:
    return (row.get("symbol"), row.get("quote_ts"), row.get("bid"), row.get("ask"), row.get("received_at"), row.get("window"))


def _match_merge_key(row: dict) -> str:
    return str(row.get("event_key") or "")


def _combo_merge_key(row: dict) -> tuple:
    return (row.get("underlying"), row.get("ms"))


def _prefer_trade(old: dict, new: dict) -> dict:
    old_rank = _QUOTE_RANK.get(old.get("quote_quality") or "MISSING", 0)
    new_rank = _QUOTE_RANK.get(new.get("quote_quality") or "MISSING", 0)
    if new_rank > old_rank:
        return new
    if old_rank > new_rank:
        return old
    if old.get("record_status") == "final" and new.get("record_status") != "final":
        return old
    return new


def _prefer_match(old: dict, new: dict) -> dict:
    old_rank = _QUOTE_RANK.get(old.get("quote_quality") or "MISSING", 0)
    new_rank = _QUOTE_RANK.get(new.get("quote_quality") or "MISSING", 0)
    return new if new_rank > old_rank else old


def _prefer_combo(old: dict, new: dict) -> dict:
    old_keys = list(old.get("leg_event_keys") or [])
    new_keys = list(new.get("leg_event_keys") or [])
    keys = list(dict.fromkeys([*old_keys, *new_keys]))
    if keys == old_keys:
        return old
    out = dict(old)
    out.update(new)
    out["leg_event_keys"] = keys
    out["leg_count"] = len(keys)
    out["complete"] = len(keys) >= 2
    return out


def merge_rows(old: list[dict], new: list[dict], key_fn, prefer) -> list[dict]:
    """Keep prior same-day rows; append unseen keys; upgrade a key only when the new row is better."""
    out: list[dict] = []
    index: dict = {}
    for row in old:
        key = key_fn(row)
        index[key] = len(out)
        out.append(row)
    for row in new:
        key = key_fn(row)
        if key in index:
            out[index[key]] = prefer(out[index[key]], row)
        else:
            index[key] = len(out)
            out.append(row)
    return out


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
    """Write compressed daily tables + manifest. Same-day re-runs merge; identical payloads stay idempotent."""
    root = Path(folder)
    day = str(day)[:10]
    trades_path = root / "option_ocim_trades" / f"{day}.jsonl.gz"
    quotes_path = root / "option_ocim_quotes" / f"{day}.jsonl.gz"
    match_path = root / "option_ocim_match" / f"{day}.jsonl.gz"
    combos_path = root / "option_ocim_combos" / f"{day}.jsonl.gz"
    if trades_path.is_file() or quotes_path.is_file() or match_path.is_file() or combos_path.is_file():
        trades = merge_rows(read_jsonl_gz(trades_path), trades, _trade_merge_key, _prefer_trade)
        quotes = merge_rows(read_jsonl_gz(quotes_path), quotes, _quote_merge_key, lambda old, new: new)
        matches = merge_rows(read_jsonl_gz(match_path), matches, _match_merge_key, _prefer_match)
        combos = merge_rows(read_jsonl_gz(combos_path), combos, _combo_merge_key, _prefer_combo)
    quality = quality_summary(trades, quotes, matches, coverage)
    planned = {
        "option_ocim_trades": (trades_path, trades),
        "option_ocim_quotes": (quotes_path, quotes),
        "option_ocim_match": (match_path, matches),
        "option_ocim_combos": (combos_path, combos),
    }
    manifest_path = root / "option_ocim_quality" / f"{day}.manifest.json"
    files = {}
    for name, (path, rows) in planned.items():
        files[name] = {"path": str(path.relative_to(root)), "rows": len(rows)}
    quality_path = root / "option_ocim_quality" / f"{day}.json"
    quality_obj = quality | {"day": day}
    if manifest_path.is_file() and quality_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            same = old.get("schema_version") == SCHEMA_VERSION and old.get("day") == day
            if same:
                for name, (path, rows) in planned.items():
                    if not path.is_file() or read_jsonl_gz(path) != rows:
                        same = False
                        break
                if same and json.loads(quality_path.read_text(encoding="utf-8")) == quality_obj:
                    return {"idempotent": True, "manifest": old, "day": day}
        except Exception:
            pass

    checksums = {}
    for name, (path, rows) in planned.items():
        checksums[name] = write_jsonl_gz(path, rows)
        files[name]["sha256"] = checksums[name]
    q_sum = write_json(quality_path, quality_obj)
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


def matches_from_trades(trades: list[dict]) -> list[dict]:
    out = []
    for t in trades:
        out.append({
            "schema_version": SCHEMA_VERSION,
            "event_key": t.get("event_key"),
            "symbol": t.get("symbol"),
            "execution_ts": t.get("execution_ts"),
            "quote_ts": t.get("quote_ts"),
            "quote_quality": t.get("quote_quality"),
            "legacy_key": None,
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
