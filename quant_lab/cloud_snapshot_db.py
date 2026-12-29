"""Turn cloud option-side snapshots into private sqrc-data hourly shards.

Observation only. PRODUCTION_WEIGHT stays 0.0. Raw ticks stay in the private
repo. Each snapshot writes only rows that are new or a quote/direction upgrade
since the last successful push. Existing hour files are merge-only: never
overwritten with a shorter payload, never replaced by UNKNOWN over a known
direction. Re-running the same snapshot is idempotent.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from quant_lab.live_record_io import (
    _compress_bytes,
    _decompress_bytes,
    _encode_lines,
    _record_fingerprint,
    load_day_records,
    load_path,
    record_et_hour,
)
from quant_lab.ocim_v3.archive import merge_rows, sha256_file
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT
from quant_lab.ocim_v3.recording import _keep_causal_quote

assert PRODUCTION_WEIGHT == 0.0

ET = ZoneInfo("America/New_York")
DATA_REPO = "uscrecycling-bit/sqrc-data"
OCIM_REL = Path("live_window") / "ocim01"
NBBO_REL = Path("live_window") / "nbbo"
CURSOR_REL = Path("live_window") / "cloud_snapshot_cursor"
# Stay strictly below GitHub's 100 MB blob limit.
MAX_SHARD_BYTES = 100 * 1024 * 1024
TARGET_SHARD_BYTES = 90 * 1024 * 1024
QUOTE_FIELDS = ("bid", "ask", "quote_lag_ms", "quote_source", "direction")
KNOWN_DIRECTIONS = frozenset({
    "BULL", "BEAR", "NEUT", "BUY", "SELL",
    "bull", "bear", "mid", "neut",
})
UNKNOWN_DIRECTIONS = frozenset({
    None, "", "?", "unk", "UNK", "UNKNOWN", "unknown", "不明",
})
LEAN_TO_DIRECTION = {
    "bull": "BULL",
    "bear": "BEAR",
    "mid": "NEUT",
    "neut": "NEUT",
    "BULL": "BULL",
    "BEAR": "BEAR",
    "NEUT": "NEUT",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def trade_key(row: dict) -> str:
    """Stable trade key. Prefer native trade_id; otherwise symbol+ns+price+size."""
    if not isinstance(row, dict):
        return ""
    symbol = str(row.get("symbol") or "")
    trade_id = row.get("trade_id")
    if trade_id not in (None, ""):
        return f"id|{symbol}|{trade_id}"
    ns = row.get("execution_ts", row.get("ns", row.get("trade_ns")))
    price = row.get("price")
    size = row.get("size")
    try:
        return f"{symbol}|{int(ns)}|{float(price):g}|{int(size)}"
    except (TypeError, ValueError):
        event = row.get("event_key")
        return str(event) if event not in (None, "") else _record_fingerprint(row)


def is_known_direction(value) -> bool:
    return value in KNOWN_DIRECTIONS


def is_unknown_direction(value) -> bool:
    return value in UNKNOWN_DIRECTIONS or not is_known_direction(value)


def normalize_direction(row: dict) -> str:
    for key in ("direction", "nbbo_lean", "side", "ocim_direction"):
        raw = row.get(key) if isinstance(row, dict) else None
        if raw in LEAN_TO_DIRECTION:
            return LEAN_TO_DIRECTION[raw]
        if raw in KNOWN_DIRECTIONS:
            return str(raw).upper() if str(raw).islower() or raw in {"bull", "bear"} else str(raw)
    return "UNKNOWN"


def attach_quote_fields(row: dict, meta: dict | None = None) -> dict:
    """Keep the five per-trade quote fields on every stored row."""
    out = dict(row)
    src = meta or {}
    if out.get("bid") is None and src.get("bid") is not None:
        out["bid"] = src.get("bid")
    if out.get("ask") is None and src.get("ask") is not None:
        out["ask"] = src.get("ask")
    if out.get("quote_lag_ms") is None and src.get("quote_lag_ms") is not None:
        out["quote_lag_ms"] = src.get("quote_lag_ms")
    if not out.get("quote_source") and src.get("quote_source"):
        out["quote_source"] = src.get("quote_source")
    if is_unknown_direction(out.get("direction")):
        lean = src.get("nbbo_lean") or src.get("direction") or out.get("nbbo_lean")
        mapped = LEAN_TO_DIRECTION.get(lean, None)
        if mapped:
            out["direction"] = mapped
        elif is_known_direction(out.get("side")):
            out["direction"] = normalize_direction(out)
        else:
            out["direction"] = normalize_direction({**src, **out})
    for field in QUOTE_FIELDS:
        out.setdefault(field, None if field != "direction" else "UNKNOWN")
    return out


def prefer_record(old: dict, new: dict) -> dict:
    """Union two versions of one trade. Known direction and causal quotes stay."""
    kept = _keep_causal_quote(old, dict(new))
    merged = dict(old)
    for key, value in kept.items():
        if value is None or value == "":
            continue
        if key in {"direction", "side", "nbbo_lean", "ocim_direction"}:
            continue
        if merged.get(key) in (None, "", [], {}):
            merged[key] = value
        elif key in {"quote_quality"} and merged.get("quote_quality") != "CAUSAL_OK" and value == "CAUSAL_OK":
            merged[key] = value
        elif key in {"bid", "ask", "quote_ts", "quote_lag_ms", "quote_source", "quote_age_ms"}:
            if merged.get("quote_quality") != "CAUSAL_OK" and kept.get("quote_quality") == "CAUSAL_OK":
                merged[key] = value
    old_dir = old.get("direction") if is_known_direction(old.get("direction")) else old.get("side")
    new_dir = new.get("direction") if is_known_direction(new.get("direction")) else new.get("side")
    if is_known_direction(old_dir):
        merged["direction"] = normalize_direction({"direction": old_dir})
    elif is_known_direction(new_dir):
        merged["direction"] = normalize_direction({"direction": new_dir})
        for field in ("bid", "ask", "quote_lag_ms", "quote_source"):
            if new.get(field) is not None:
                merged[field] = new.get(field)
    else:
        merged["direction"] = "UNKNOWN"
    if is_unknown_direction(merged.get("side")) and is_known_direction(old.get("side")):
        merged["side"] = old.get("side")
    elif is_unknown_direction(merged.get("side")) and is_known_direction(new.get("side")):
        merged["side"] = new.get("side")
    for field in QUOTE_FIELDS:
        if merged.get(field) in (None, "") and old.get(field) not in (None, ""):
            merged[field] = old.get(field)
        if merged.get(field) in (None, "") and new.get(field) not in (None, ""):
            merged[field] = new.get(field)
    return attach_quote_fields(merged)


def merge_trade_rows(old: list[dict], new: list[dict]) -> list[dict]:
    return merge_rows(old, new, trade_key, prefer_record)


def incremental_rows(current: list[dict], already: list[dict]) -> list[dict]:
    """Rows that are new, or that upgrade a stored unknown/missing quote."""
    index = {trade_key(row): row for row in already if trade_key(row)}
    out: list[dict] = []
    for row in current:
        key = trade_key(row)
        if not key:
            continue
        prev = index.get(key)
        if prev is None:
            out.append(row)
            continue
        merged = prefer_record(prev, row)
        if merged != prev:
            out.append(row)
    return out


def group_by_et_hour(rows: list[dict], day: str) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(record_et_hour(row, day), []).append(row)
    return grouped


def _hour_paths(folder: Path, hour: str) -> list[Path]:
    if not folder.is_dir():
        return []
    hour = str(hour).zfill(2)
    found: list[Path] = []
    for path in sorted(folder.iterdir()):
        name = path.name
        if not path.is_file():
            continue
        if name == f"{hour}.jsonl" or name.startswith(f"{hour}.jsonl.") or name.startswith(f"{hour}.part"):
            found.append(path)
    return found


def load_hour_rows(folder: Path, hour: str) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()
    for path in _hour_paths(folder, hour):
        if path.suffix == ".bad" or path.name.endswith(".tmp"):
            continue
        for rec in load_path(path):
            key = trade_key(rec) or _record_fingerprint(rec)
            if key in seen:
                continue
            seen.add(key)
            rows.append(rec)
    return rows


def _split_compressed(rows: list[dict], cap: int) -> list[tuple[list[dict], bytes, str]]:
    if not rows:
        return []
    payload = _encode_lines(rows)
    blob, codec = _compress_bytes(payload)
    if len(blob) < cap:
        return [(rows, blob, codec)]
    if len(rows) == 1:
        if len(blob) >= MAX_SHARD_BYTES:
            raise RuntimeError(f"single row shard is {len(blob)} bytes; must stay < {MAX_SHARD_BYTES}")
        return [(rows, blob, codec)]
    mid = max(1, len(rows) // 2)
    return _split_compressed(rows[:mid], cap) + _split_compressed(rows[mid:], cap)


def write_hour_shards(
    folder: Path,
    hour: str,
    rows: list[dict],
    *,
    max_shard_bytes: int = TARGET_SHARD_BYTES,
) -> list[dict]:
    """Merge-only rewrite of one ET hour. Refuses to shrink unique trade keys."""
    folder.mkdir(parents=True, exist_ok=True)
    hour = str(hour).zfill(2)
    existing = load_hour_rows(folder, hour)
    merged = merge_trade_rows(existing, rows)
    if len({trade_key(r) for r in merged if trade_key(r)}) < len({trade_key(r) for r in existing if trade_key(r)}):
        raise RuntimeError(f"refusing to shrink {folder}/{hour}")
    cap = min(int(max_shard_bytes), MAX_SHARD_BYTES - 1)
    parts = _split_compressed(merged, cap)
    written: list[dict] = []
    keep_names: set[str] = set()
    for idx, (part_rows, blob, codec) in enumerate(parts):
        if len(blob) >= MAX_SHARD_BYTES:
            raise RuntimeError(f"shard {hour} part {idx} is {len(blob)} bytes")
        stem = f"{hour}.jsonl" if idx == 0 else f"{hour}.part{idx:03d}.jsonl"
        dest = folder / f"{stem}.{codec}"
        tmp = folder / f"{stem}.{codec}.tmp"
        tmp.write_bytes(blob)
        restored = _decompress_bytes(tmp.read_bytes(), codec)
        if _sha256(restored) != _sha256(_encode_lines(part_rows)):
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"compress verify failed for {dest.name}")
        os.replace(tmp, dest)
        keep_names.add(dest.name)
        written.append({
            "path": dest.name,
            "rows": len(part_rows),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "hour": hour,
        })
    for path in list(folder.iterdir()):
        if not path.is_file():
            continue
        name = path.name
        if name in keep_names:
            continue
        if name == f"{hour}.jsonl" or name.startswith(f"{hour}.jsonl.") or name.startswith(f"{hour}.part"):
            # Drop leftover plain/old parts only after the new compressed shards verified.
            if name.endswith(".tmp"):
                path.unlink(missing_ok=True)
                continue
            path.unlink()
    stored = load_hour_rows(folder, hour)
    if len({trade_key(r) for r in stored if trade_key(r)}) < len({trade_key(r) for r in existing if trade_key(r)}):
        raise RuntimeError(f"post-write shrink detected for {folder}/{hour}")
    return written


def load_local_snapshot(workdir: Path, day: str) -> tuple[list[dict], list[dict]]:
    """Read recorder sidecars written next to sides.enc. Does not log ticks."""
    workdir = Path(workdir)
    ocim_path = workdir / "sides.ocim01.jsonl"
    meta_path = workdir / "sides.jsonl"
    trades: list[dict] = []
    if ocim_path.is_file():
        trades = load_path(ocim_path)
    meta_by_key: dict[str, dict] = {}
    if meta_path.is_file():
        for rec in load_path(meta_path):
            key = rec.get("key")
            if not key:
                try:
                    key = f"{rec.get('symbol')}|{int(rec.get('trade_ns'))}|{float(rec.get('price')):g}|{int(rec.get('size'))}"
                except (TypeError, ValueError):
                    continue
            meta_by_key[str(key)] = rec
    if not trades:
        enc = workdir / "sides.enc"
        if enc.is_file() and os.environ.get("APCA_API_SECRET_KEY"):
            from quant_lab import option_sides as sides

            state = sides.unseal(enc.read_bytes())
            trades = list(state.get("ocim01") or [])
            for key, rec in dict(state.get("meta") or {}).items():
                meta_by_key.setdefault(str(key), rec)
    attached = []
    nbbo_rows = []
    for rec in trades:
        try:
            legacy = f"{rec.get('symbol')}|{int(rec.get('execution_ts') or rec.get('ns'))}|{float(rec.get('price')):g}|{int(rec.get('size'))}"
        except (TypeError, ValueError):
            legacy = ""
        meta = meta_by_key.get(legacy) or {}
        row = attach_quote_fields(rec, meta)
        attached.append(row)
        nbbo_rows.append(_nbbo_from_trade(row, day))
    return attached, nbbo_rows


def _nbbo_from_trade(row: dict, day: str) -> dict:
    ns = row.get("execution_ts", row.get("ns"))
    return {
        "schema": "sqrc-nbbo-v1",
        "day": day,
        "symbol": row.get("symbol"),
        "ns": None if ns is None else int(ns),
        "price": row.get("price"),
        "size": row.get("size"),
        "bid": row.get("bid"),
        "ask": row.get("ask"),
        "quote_ts": row.get("quote_ts"),
        "bid_size": row.get("bid_size"),
        "ask_size": row.get("ask_size"),
        "quote_lag_ms": row.get("quote_lag_ms"),
        "quote_source": row.get("quote_source"),
        "direction": row.get("direction") or "UNKNOWN",
        "trade_id": row.get("trade_id"),
        "event_key": row.get("event_key"),
        "source": row.get("source") or "cloud_recorder",
    }


def cursor_path(root: Path, day: str) -> Path:
    return Path(root) / CURSOR_REL / f"{day}.json"


def load_cursor(root: Path, day: str) -> dict:
    path = cursor_path(root, day)
    if not path.is_file():
        return {"day": day, "keys": [], "hours": {}}
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"day": day, "keys": [], "hours": {}}
    got.setdefault("keys", [])
    got.setdefault("hours", {})
    return got


def apply_snapshot_to_tree(
    data_root: Path,
    day: str,
    trades: list[dict],
    nbbo_rows: list[dict],
    *,
    max_shard_bytes: int = TARGET_SHARD_BYTES,
) -> dict:
    """Merge incremental snapshot rows into a sqrc-data checkout. Local only."""
    data_root = Path(data_root)
    day = str(day)[:10]
    ocim_dir = data_root / OCIM_REL / day
    nbbo_dir = data_root / NBBO_REL / day
    existing_trades = load_day_records(data_root / OCIM_REL, day)
    existing_nbbo = load_day_records(data_root / NBBO_REL, day)
    new_trades = incremental_rows(trades, existing_trades)
    new_nbbo = incremental_rows(nbbo_rows, existing_nbbo)
    files: list[dict] = []
    hours_touched: set[str] = set()
    for hour, rows in group_by_et_hour(new_trades, day).items():
        files.extend(
            {**item, "kind": "ocim01", "rel": str(OCIM_REL / day / item["path"])}
            for item in write_hour_shards(ocim_dir, hour, rows, max_shard_bytes=max_shard_bytes)
        )
        hours_touched.add(hour)
    for hour, rows in group_by_et_hour(new_nbbo, day).items():
        files.extend(
            {**item, "kind": "nbbo", "rel": str(NBBO_REL / day / item["path"])}
            for item in write_hour_shards(nbbo_dir, hour, rows, max_shard_bytes=max_shard_bytes)
        )
        hours_touched.add(hour)
    stored_trades = load_day_records(data_root / OCIM_REL, day)
    stored_nbbo = load_day_records(data_root / NBBO_REL, day)
    if len({trade_key(r) for r in stored_trades}) < len({trade_key(r) for r in existing_trades}):
        raise RuntimeError("ocim01 day shrink refused")
    if len({trade_key(r) for r in stored_nbbo}) < len({trade_key(r) for r in existing_nbbo}):
        raise RuntimeError("nbbo day shrink refused")
    cursor = {
        "day": day,
        "updated_at": datetime.now(tz=ET).isoformat(),
        "trade_keys": len({trade_key(r) for r in stored_trades}),
        "nbbo_keys": len({trade_key(r) for r in stored_nbbo}),
        "new_trades": len(new_trades),
        "new_nbbo": len(new_nbbo),
        "hours": sorted(hours_touched),
        "files": files,
        "production_weight": PRODUCTION_WEIGHT,
    }
    path = cursor_path(data_root, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cursor, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    cursor["cursor_sha256"] = sha256_file(path)
    return cursor


def verify_tree(data_root: Path, manifest: dict) -> None:
    data_root = Path(data_root)
    for item in manifest.get("files") or []:
        path = data_root / item["rel"]
        if not path.is_file():
            raise RuntimeError(f"missing after write: {item['rel']}")
        if sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"hash mismatch: {item['rel']}")
        if path.stat().st_size != item["bytes"]:
            raise RuntimeError(f"size mismatch: {item['rel']}")
        if path.stat().st_size >= MAX_SHARD_BYTES:
            raise RuntimeError(f"{item['rel']} is >= 100 MB")
        rows = load_path(path)
        if len(rows) != item["rows"]:
            raise RuntimeError(f"row count mismatch: {item['rel']}")


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=check,
        capture_output=True,
        text=True,
        env=env,
    )


def clone_sqrc_data(dest: Path, token: str) -> None:
    dest = Path(dest)
    if dest.exists():
        _git(dest, "config", "user.name", "github-actions[bot]")
        _git(dest, "config", "user.email", "41898341+github-actions[bot]@users.noreply.github.com")
        return
    url = f"https://x-access-token:{token}@github.com/{DATA_REPO}.git"
    subprocess.run(
        ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(dest)],
        check=True,
        capture_output=True,
        text=True,
    )
    _git(dest, "sparse-checkout", "set", "live_window/ocim01", "live_window/nbbo", "live_window/cloud_snapshot_cursor")
    _git(dest, "config", "user.name", "github-actions[bot]")
    _git(dest, "config", "user.email", "41898341+github-actions[bot]@users.noreply.github.com")


def _ensure_git_identity(data_root: Path) -> None:
    _git(data_root, "config", "user.name", "github-actions[bot]", check=False)
    _git(data_root, "config", "user.email", "41898341+github-actions[bot]@users.noreply.github.com", check=False)


def push_snapshot(data_root: Path, day: str, manifest: dict) -> dict:
    """Commit merge-only shard updates and verify the remote hashes."""
    data_root = Path(data_root)
    _ensure_git_identity(data_root)
    _git(data_root, "add", "--sparse", "--", "live_window/ocim01", "live_window/nbbo", "live_window/cloud_snapshot_cursor")
    diff = _git(data_root, "diff", "--cached", "--quiet", check=False)
    if diff.returncode == 0:
        return {"pushed": False, "reason": "unchanged", "day": day}
    too_big = []
    names = _git(data_root, "diff", "--cached", "--name-only").stdout.splitlines()
    for name in names:
        path = data_root / name
        if path.is_file() and path.stat().st_size >= MAX_SHARD_BYTES:
            too_big.append(name)
    if too_big:
        raise RuntimeError("refuse to push files >= 100 MB")
    _git(data_root, "commit", "-qm", f"cloud snapshot {day} hourly shards")
    last_err = ""
    for _ in range(1, 7):
        pull = _git(data_root, "pull", "--rebase", check=False)
        if pull.returncode != 0:
            _git(data_root, "rebase", "--abort", check=False)
            last_err = "rebase"
            continue
        pushed = _git(data_root, "push", check=False)
        if pushed.returncode == 0:
            break
        last_err = "push"
    else:
        raise RuntimeError(f"sqrc-data {last_err} failed")
    verify_tree(data_root, manifest)
    for item in manifest.get("files") or []:
        local_hash = _git(data_root, "hash-object", item["rel"]).stdout.strip()
        head_hash = _git(data_root, "rev-parse", f"HEAD:{item['rel']}", check=False).stdout.strip()
        if not head_hash or local_hash != head_hash:
            raise RuntimeError(f"post-push hash mismatch: {item['rel']}")
        if sha256_file(data_root / item["rel"]) != item["sha256"]:
            raise RuntimeError(f"post-push sha256 mismatch: {item['rel']}")
    print(
        f"cloud snapshot db verify: day={day} files={len(manifest.get('files') or [])} "
        f"trade_keys={manifest.get('trade_keys')} cursor={manifest.get('cursor_sha256')}",
        flush=True,
    )
    return {"pushed": True, "day": day, "files": len(manifest.get("files") or [])}


def ingest_local_snapshot(
    workdir: Path,
    data_root: Path,
    day: str,
    *,
    push: bool = False,
    max_shard_bytes: int = TARGET_SHARD_BYTES,
) -> dict:
    trades, nbbo_rows = load_local_snapshot(workdir, day)
    manifest = apply_snapshot_to_tree(
        data_root, day, trades, nbbo_rows, max_shard_bytes=max_shard_bytes
    )
    verify_tree(data_root, manifest)
    result = {
        "day": day,
        "local_trades": len(trades),
        "new_trades": manifest["new_trades"],
        "new_nbbo": manifest["new_nbbo"],
        "trade_keys": manifest["trade_keys"],
        "files": len(manifest.get("files") or []),
        "pushed": False,
    }
    if push:
        pushed = push_snapshot(data_root, day, manifest)
        result["pushed"] = bool(pushed.get("pushed"))
        result["push"] = pushed.get("reason") or "ok"
    print(
        "cloud snapshot db: "
        f"day={day} local={result['local_trades']} new={result['new_trades']} "
        f"keys={result['trade_keys']} files={result['files']} pushed={result['pushed']}",
        flush=True,
    )
    return result
