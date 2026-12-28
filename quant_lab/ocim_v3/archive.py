"""Versioned OCIM-01 private archive tables. Never overwrites the 19-col CSV."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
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
JSONL_TABLES = (
    "option_ocim_trades",
    "option_ocim_quotes",
    "option_ocim_match",
    "option_ocim_combos",
)
# Target well below GitHub's 100 MB blob limit. Every written shard is measured
# after gzip; a guessed line count is never treated as a size guarantee.
DEFAULT_MAX_SHARD_BYTES = 45 * 1024 * 1024
HARD_MAX_SHARD_BYTES = 50 * 1024 * 1024  # files must stay strictly below 50 MB
_PART_NAME = re.compile(r"^(?P<day>\d{4}-\d{2}-\d{2})\.part(?P<n>\d+)\.jsonl\.gz$")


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


def _row_line(row: dict) -> bytes:
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def _gzip_lines(lines: list[bytes]) -> bytes:
    return gzip.compress(b"".join(lines), compresslevel=6, mtime=0)


def normalize_max_shard_bytes(max_shard_bytes: int | None = None) -> int:
    cap = DEFAULT_MAX_SHARD_BYTES if max_shard_bytes is None else int(max_shard_bytes)
    if cap <= 0:
        raise ValueError("max_shard_bytes must be positive")
    # Keep a 1-byte margin so a shard is never written at exactly 50 MB.
    return min(cap, HARD_MAX_SHARD_BYTES - 1)


def write_jsonl_gz(path: Path, rows: list[dict]) -> str:
    blob = _gzip_lines([_row_line(row) for row in rows])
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


def list_day_archive_paths(directory: str | Path, day: str) -> list[Path]:
    """Return `<day>.jsonl.gz` then `<day>.partNNN.jsonl.gz` in numeric order."""
    directory = Path(directory)
    day = str(day)[:10]
    if not directory.is_dir():
        return []
    single = directory / f"{day}.jsonl.gz"
    parts: list[tuple[int, Path]] = []
    for path in directory.iterdir():
        match = _PART_NAME.match(path.name)
        if match and match.group("day") == day and path.is_file():
            parts.append((int(match.group("n")), path))
    parts.sort(key=lambda item: item[0])
    out: list[Path] = []
    if single.is_file():
        out.append(single)
    out.extend(path for _, path in parts)
    return out


def read_day_jsonl(directory: str | Path, day: str) -> list[dict]:
    """Read a daily table from the legacy single file and/or shard files."""
    rows: list[dict] = []
    for path in list_day_archive_paths(directory, day):
        rows.extend(read_jsonl_gz(path))
    return rows


def _largest_fit_end(lines: list[bytes], start: int, max_bytes: int) -> tuple[int, bytes]:
    """Largest end index whose gzip payload is <= max_bytes, measuring real size."""
    n = len(lines)
    one = _gzip_lines(lines[start:start + 1])
    if len(one) > max_bytes:
        # A single JSONL record cannot be split; keep it rather than drop fields.
        return start + 1, one
    fit = start + 1
    blob = one
    step = 1
    while fit < n:
        trial = min(n, fit + step)
        trial_blob = _gzip_lines(lines[start:trial])
        if len(trial_blob) <= max_bytes:
            fit = trial
            blob = trial_blob
            if fit == n:
                return n, blob
            step *= 2
            continue
        lo, hi = fit, trial
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            mid_blob = _gzip_lines(lines[start:mid])
            if len(mid_blob) <= max_bytes:
                lo = mid
                blob = mid_blob
            else:
                hi = mid
        return lo, blob
    return n, blob


def shard_jsonl_blobs(rows: list[dict], max_shard_bytes: int | None = None) -> list[tuple[list[dict], bytes]]:
    """Split rows so each gzip blob is <= max_shard_bytes, except an oversized singleton."""
    cap = normalize_max_shard_bytes(max_shard_bytes)
    if not rows:
        return [([], _gzip_lines([]))]
    lines = [_row_line(row) for row in rows]
    full = _gzip_lines(lines)
    if len(full) <= cap:
        return [(rows, full)]
    out: list[tuple[list[dict], bytes]] = []
    start = 0
    n = len(rows)
    while start < n:
        end, blob = _largest_fit_end(lines, start, cap)
        if end <= start:
            raise RuntimeError("shard packer made no progress")
        if len(blob) >= HARD_MAX_SHARD_BYTES:
            raise RuntimeError(f"compressed shard is {len(blob)} bytes; hard limit is < {HARD_MAX_SHARD_BYTES}")
        out.append((rows[start:end], blob))
        start = end
    return out


def _part_path(directory: Path, day: str, index: int, width: int) -> Path:
    return directory / f"{day}.part{index:0{width}d}.jsonl.gz"


def write_day_jsonl(
    directory: str | Path,
    day: str,
    rows: list[dict],
    *,
    max_shard_bytes: int | None = None,
) -> dict:
    """Write a daily table as one file or shards; remove obsolete names afterwards."""
    directory = Path(directory)
    day = str(day)[:10]
    directory.mkdir(parents=True, exist_ok=True)
    groups = shard_jsonl_blobs(rows, max_shard_bytes)
    written: list[Path] = []
    shards_meta = []
    if len(groups) == 1:
        path = directory / f"{day}.jsonl.gz"
        _atomic_write(path, groups[0][1])
        written.append(path)
        shards_meta.append({
            "path": path.name,
            "sha256": sha256_bytes(groups[0][1]),
            "bytes": len(groups[0][1]),
            "rows": len(groups[0][0]),
        })
    else:
        width = max(3, len(str(len(groups))))
        for i, (chunk, blob) in enumerate(groups, start=1):
            path = _part_path(directory, day, i, width)
            _atomic_write(path, blob)
            written.append(path)
            shards_meta.append({
                "path": path.name,
                "sha256": sha256_bytes(blob),
                "bytes": len(blob),
                "rows": len(chunk),
            })
    keep = {path.name for path in written}
    for stale in list_day_archive_paths(directory, day):
        if stale.name not in keep:
            stale.unlink()
    concat = b"".join(path.read_bytes() for path in written)
    rel_paths = [str(path.relative_to(directory.parent)) for path in written]
    return {
        "path": rel_paths[0],
        "paths": rel_paths,
        "sha256": sha256_bytes(concat) if len(written) > 1 else shards_meta[0]["sha256"],
        "rows": len(rows),
        "bytes": sum(item["bytes"] for item in shards_meta),
        "sharded": len(written) > 1,
        "shards": shards_meta,
    }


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


def _load_merged_day(directory: Path, day: str, key_fn, prefer) -> list[dict]:
    rows: list[dict] = []
    for path in list_day_archive_paths(directory, day):
        rows = merge_rows(rows, read_jsonl_gz(path), key_fn, prefer)
    return rows


def _day_has_table(root: Path, table: str, day: str) -> bool:
    return bool(list_day_archive_paths(root / table, day))


def _assert_shard_sizes(root: Path, day: str, max_shard_bytes: int) -> None:
    cap = normalize_max_shard_bytes(max_shard_bytes)
    for table in JSONL_TABLES:
        for path in list_day_archive_paths(root / table, day):
            size = path.stat().st_size
            if size >= HARD_MAX_SHARD_BYTES:
                raise RuntimeError(f"{path} is {size} bytes; OCIM shards must stay < {HARD_MAX_SHARD_BYTES}")
            rows = read_jsonl_gz(path)
            if size > cap and len(rows) > 1:
                raise RuntimeError(f"{path} is {size} bytes; exceeds shard cap {cap}")


def write_archive(
    folder: str | Path,
    day: str,
    *,
    trades: list[dict],
    quotes: list[dict],
    matches: list[dict],
    combos: list[dict],
    coverage: dict | None = None,
    max_shard_bytes: int | None = None,
) -> dict:
    """Write compressed daily tables + manifest. Same-day re-runs merge; identical payloads stay idempotent."""
    root = Path(folder)
    day = str(day)[:10]
    cap = normalize_max_shard_bytes(max_shard_bytes)
    trades_dir = root / "option_ocim_trades"
    quotes_dir = root / "option_ocim_quotes"
    match_dir = root / "option_ocim_match"
    combos_dir = root / "option_ocim_combos"
    if any(_day_has_table(root, table, day) for table in JSONL_TABLES):
        trades = merge_rows(_load_merged_day(trades_dir, day, _trade_merge_key, _prefer_trade), trades, _trade_merge_key, _prefer_trade)
        quotes = merge_rows(_load_merged_day(quotes_dir, day, _quote_merge_key, lambda old, new: new), quotes, _quote_merge_key, lambda old, new: new)
        matches = merge_rows(_load_merged_day(match_dir, day, _match_merge_key, _prefer_match), matches, _match_merge_key, _prefer_match)
        combos = merge_rows(_load_merged_day(combos_dir, day, _combo_merge_key, _prefer_combo), combos, _combo_merge_key, _prefer_combo)
    quality = quality_summary(trades, quotes, matches, coverage)
    planned = {
        "option_ocim_trades": trades,
        "option_ocim_quotes": quotes,
        "option_ocim_match": matches,
        "option_ocim_combos": combos,
    }
    manifest_path = root / "option_ocim_quality" / f"{day}.manifest.json"
    quality_path = root / "option_ocim_quality" / f"{day}.json"
    quality_obj = quality | {"day": day}
    if manifest_path.is_file() and quality_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            same = old.get("schema_version") == SCHEMA_VERSION and old.get("day") == day
            if same:
                for name, rows in planned.items():
                    existing = list_day_archive_paths(root / name, day)
                    if not existing or read_day_jsonl(root / name, day) != rows:
                        same = False
                        break
                    if any(path.stat().st_size > cap and len(read_jsonl_gz(path)) > 1 for path in existing):
                        same = False
                        break
                    if (root / name / f"{day}.jsonl.gz").is_file() and any(
                        path.name != f"{day}.jsonl.gz" for path in existing
                    ):
                        same = False
                        break
                if same and json.loads(quality_path.read_text(encoding="utf-8")) == quality_obj:
                    _assert_shard_sizes(root, day, cap)
                    return {"idempotent": True, "manifest": old, "day": day}
        except Exception:
            pass

    files = {}
    for name, rows in planned.items():
        files[name] = write_day_jsonl(root / name, day, rows, max_shard_bytes=cap)
    q_sum = write_json(quality_path, quality_obj)
    files["option_ocim_quality"] = {"path": str(quality_path.relative_to(root)), "sha256": q_sum, "rows": 1}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "day": day,
        "production_weight": PRODUCTION_WEIGHT,
        "max_shard_bytes": cap,
        "files": files,
        "csv_compat": {"option_trades": "19-col unchanged", "option_tickets": "unchanged"},
    }
    write_json(manifest_path, manifest)
    _assert_shard_sizes(root, day, cap)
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
