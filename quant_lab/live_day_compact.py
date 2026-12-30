"""After-close compaction of finished live-window day JSONL files.

Splits a finished day's raw ``<day>.jsonl`` (and leftover hourly shards) into
New York hourly ``<day>/<HH>.jsonl.gz`` files. Verifies counts and a canonical
content hash before moving the original into ``_raw_archive``. Never deletes
history, never touches today's file, never runs during 09:20-16:20 ET on
trading days, and never reads or writes ``nbbo_quotes``.

Observation only. PRODUCTION_WEIGHT stays 0.0. Not investment advice.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable
from zoneinfo import ZoneInfo

from quant_lab.live_record_io import (
    MAX_FILE_BYTES,
    _legacy_files,
    hour_dir,
    list_day_files,
    load_path,
    now_et,
    record_et_hour,
    replace_with_retry,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

ET = ZoneInfo("America/New_York")
MANIFEST_NAME = "manifest.json"
COMPACT_STORES = ("ocim01", "dark", "nbbo")
EXCLUDED_STORES = frozenset({"nbbo_quotes"})
MARKET_OPEN = (9, 20)
MARKET_CLOSE = (16, 20)
_LOG = logging.getLogger(__name__)
_CRASH_HOOK: Callable[[str], None] | None = None

# Same NYSE full-day holidays as scripts/option_sides_guard.py (2024-2027).
NYSE_HOLIDAYS = frozenset({
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27",
    "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25",
    "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18",
    "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27",
    "2025-12-25",
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
})


class CompactError(RuntimeError):
    """Compaction failed; originals must stay in place."""


def set_crash_hook(hook: Callable[[str], None] | None) -> None:
    """Test hook. Called at named stages so a simulated kill can abort."""
    global _CRASH_HOOK
    _CRASH_HOOK = hook


def _crash(stage: str) -> None:
    if _CRASH_HOOK is not None:
        _CRASH_HOOK(stage)


def is_trading_day(day) -> bool:
    stamp = day if hasattr(day, "weekday") else datetime.fromisoformat(str(day)[:10]).date()
    return stamp.weekday() < 5 and stamp.isoformat() not in NYSE_HOLIDAYS


def in_market_hours_gate(now: datetime | None = None) -> bool:
    """True when compaction must not run: trading day and 09:20-16:20 ET inclusive."""
    stamp = now_et() if now is None else (now if now.tzinfo else now.replace(tzinfo=ET)).astimezone(ET)
    if not is_trading_day(stamp.date()):
        return False
    hm = (stamp.hour, stamp.minute)
    return MARKET_OPEN <= hm <= MARKET_CLOSE


def canonical_line(rec: dict) -> str:
    return json.dumps(rec, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def canonical_hash(records: Iterable[dict]) -> str:
    lines = sorted(canonical_line(rec) for rec in records if isinstance(rec, dict))
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def archive_dir(store: Path) -> Path:
    return Path(store) / "_raw_archive"


def archive_path(store: Path, day: str) -> Path:
    return archive_dir(store) / f"{str(day)[:10]}.jsonl"


def staging_dir(store: Path, day: str) -> Path:
    return Path(store) / f"{str(day)[:10]}.compacting"


def manifest_path(store: Path, day: str) -> Path:
    return hour_dir(store, day) / MANIFEST_NAME


def load_manifest(store: str | Path, day: str) -> dict | None:
    path = manifest_path(Path(store), day)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def compact_manifest_ready(store: str | Path, day: str) -> bool:
    """True when a verified compact manifest exists and every listed shard is present."""
    folder = Path(store)
    day = str(day)[:10]
    manifest = load_manifest(folder, day)
    if not manifest or manifest.get("status") != "verified":
        return False
    shards = manifest.get("shards") or []
    if not shards:
        return int(manifest.get("source_count") or 0) == 0
    hourly = hour_dir(folder, day)
    for item in shards:
        name = str(item.get("name") or "")
        path = hourly / name
        if not name or not path.is_file():
            return False
    return True


def _gzip_bytes(payload: bytes) -> bytes:
    return gzip.compress(payload, compresslevel=6, mtime=0)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    replace_with_retry(tmp, path)


def _read_jsonl_records(path: Path) -> list[dict]:
    rows: list[dict] = []
    opener = gzip.open if path.name.endswith(".gz") else open
    mode = "rt" if path.name.endswith(".gz") else "r"
    with opener(path, mode, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                raise CompactError(f"unreadable jsonl line in {path}: {exc}") from exc
            if not isinstance(row, dict):
                raise CompactError(f"non-object jsonl line in {path}")
            rows.append(row)
    return rows


def _strict_decompress_gz(path: Path) -> list[dict]:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            text = fh.read()
    except Exception as exc:
        raise CompactError(f"shard {path.name} did not decompress: {exc}") from exc
    rows: list[dict] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception as exc:
            raise CompactError(f"shard {path.name} has a bad json line: {exc}") from exc
        if not isinstance(row, dict):
            raise CompactError(f"shard {path.name} has a non-object line")
        rows.append(row)
    return rows


def _source_files(store: Path, day: str) -> list[Path]:
    files = list(list_day_files(store, day))
    # Compacted days hide the original via .full; still include a leftover original
    # so a resume can finish the archive move without dropping unread rows.
    for path in _legacy_files(store, day):
        if path not in files:
            files.append(path)
    return files


def _read_store_file(path: Path) -> list[dict]:
    if path.name.endswith(".jsonl"):
        return _read_jsonl_records(path)
    if path.name.endswith(".jsonl.gz"):
        return _strict_decompress_gz(path)
    loaded = load_path(path)
    if path.is_file() and path.stat().st_size > 0 and not loaded:
        raise CompactError(f"could not read existing shard {path}")
    return loaded


def collect_day_records(store: str | Path, day: str) -> list[dict]:
    """Load every currently readable record for a day. Incomplete files raise.

    When a leftover daily file and hourly shards both exist (mixed live writes
    or a crash after publish), keep every original line and add hourly rows
    whose canonical fingerprint is not already in the original.
    """
    store = Path(store)
    day = str(day)[:10]
    if compact_manifest_ready(store, day):
        rows: list[dict] = []
        hourly = hour_dir(store, day)
        manifest = load_manifest(store, day) or {}
        for item in manifest.get("shards") or []:
            rows.extend(_strict_decompress_gz(hourly / item["name"]))
        return rows

    legacy_rows: list[dict] = []
    for path in _legacy_files(store, day):
        legacy_rows.extend(_read_store_file(path))
    hourly_rows: list[dict] = []
    hourly = hour_dir(store, day)
    if hourly.is_dir():
        from quant_lab.live_record_io import _hourly_files
        for path in _hourly_files(hourly):
            hourly_rows.extend(_read_store_file(path))
    if not legacy_rows:
        return hourly_rows
    seen = {canonical_line(rec) for rec in legacy_rows}
    merged = list(legacy_rows)
    for rec in hourly_rows:
        key = canonical_line(rec)
        if key in seen:
            continue
        seen.add(key)
        merged.append(rec)
    return merged


def _encode_records(records: list[dict]) -> bytes:
    if not records:
        return b""
    lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in records]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _split_hour_chunks(records: list[dict]) -> list[list[dict]]:
    if not records:
        return []
    chunks: list[list[dict]] = []
    current: list[dict] = []
    size = 0
    for rec in records:
        line = json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
        encoded = line.encode("utf-8")
        if current and size + len(encoded) > MAX_FILE_BYTES:
            chunks.append(current)
            current = []
            size = 0
        current.append(rec)
        size += len(encoded)
    if current:
        chunks.append(current)
    return chunks


def _shard_name(hour: str, part: int) -> str:
    if part <= 0:
        return f"{hour}.jsonl.gz"
    return f"{hour}.part{part:03d}.jsonl.gz"


def _group_by_hour(records: list[dict], day: str) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for rec in records:
        grouped.setdefault(record_et_hour(rec, day), []).append(rec)
    return grouped


def _write_staging_shards(staging: Path, grouped: dict[str, list[dict]]) -> list[dict]:
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    shards: list[dict] = []
    for hour in sorted(grouped):
        chunks = _split_hour_chunks(grouped[hour])
        for part, chunk in enumerate(chunks):
            name = _shard_name(hour, part)
            payload = _encode_records(chunk)
            blob = _gzip_bytes(payload)
            if len(blob) > MAX_FILE_BYTES:
                raise CompactError(f"compressed shard {name} is still over 100 MB")
            path = staging / name
            _atomic_write_bytes(path, blob)
            restored = _strict_decompress_gz(path)
            if len(restored) != len(chunk):
                raise CompactError(f"shard {name} count mismatch after gzip")
            if canonical_hash(restored) != canonical_hash(chunk):
                raise CompactError(f"shard {name} hash mismatch after gzip")
            shards.append({
                "name": name,
                "hour": hour,
                "part": part,
                "count": len(chunk),
                "sha256_gz": _sha256_file(path),
                "sha256_canonical": canonical_hash(chunk),
                "bytes_gz": path.stat().st_size,
                "bytes_raw": len(payload),
            })
            _crash(f"wrote:{name}")
    return shards


def _verify_staging(staging: Path, source: list[dict], shards: list[dict]) -> dict:
    restored: list[dict] = []
    for item in shards:
        path = staging / item["name"]
        rows = _strict_decompress_gz(path)
        if len(rows) != int(item["count"]):
            raise CompactError(f"shard {item['name']} count drifted")
        restored.extend(rows)
    if len(restored) != len(source):
        raise CompactError(
            f"shard counts sum to {len(restored)}, original has {len(source)}"
        )
    source_hash = canonical_hash(source)
    shard_hash = canonical_hash(restored)
    if source_hash != shard_hash:
        raise CompactError("canonical content hash of shards does not match the original")
    return {
        "source_count": len(source),
        "shard_count": len(restored),
        "canonical_sha256": source_hash,
    }


def _publish_staging(store: Path, day: str, staging: Path) -> None:
    dest = hour_dir(store, day)
    dest.mkdir(parents=True, exist_ok=True)
    for path in sorted(staging.iterdir()):
        if not path.is_file() or path.name.endswith(".tmp"):
            continue
        target = dest / path.name
        if target.is_file() and _sha256_file(target) == _sha256_file(path):
            continue
        # Never shorten an existing shard: refuse if the new file has fewer rows.
        if target.is_file() and target.name.endswith(".jsonl.gz"):
            old_rows = _strict_decompress_gz(target)
            new_rows = _strict_decompress_gz(path)
            if len(new_rows) < len(old_rows):
                raise CompactError(f"refusing to shorten existing shard {target.name}")
        replace_with_retry(path, target)
    _crash("published")


def _write_manifest(store: Path, day: str, payload: dict) -> None:
    path = manifest_path(store, day)
    blob = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(path, blob)
    full = hour_dir(store, day) / ".full"
    if not full.is_file():
        _atomic_write_bytes(full, b"1\n")
    _crash("manifest")


def _move_originals(store: Path, day: str) -> list[str]:
    moved: list[str] = []
    archive = archive_dir(store)
    archive.mkdir(parents=True, exist_ok=True)
    for path in _legacy_files(store, day):
        dest = archive / path.name
        if dest.exists():
            dest = archive / f"{path.name}.{int(path.stat().st_mtime)}"
        os.replace(path, dest)
        moved.append(str(dest))
        _crash("moved")
    hourly = hour_dir(store, day)
    if hourly.is_dir():
        leftover = archive / day
        for path in list(hourly.iterdir()):
            if not path.is_file():
                continue
            name = path.name
            if name.endswith(".jsonl.gz") or name in {MANIFEST_NAME, ".full"}:
                continue
            if name.endswith(".tmp"):
                continue
            leftover.mkdir(parents=True, exist_ok=True)
            dest = leftover / name
            if dest.exists():
                dest = leftover / f"{name}.{int(path.stat().st_mtime)}"
            os.replace(path, dest)
            moved.append(str(dest))
    return moved


def _source_size(store: Path, day: str) -> int:
    total = 0
    for path in _source_files(store, day):
        try:
            total += path.stat().st_size
        except OSError:
            continue
    return total


def compact_day(
    store: str | Path,
    day: str,
    *,
    now: datetime | None = None,
    dry_run: bool = False,
) -> dict:
    """Compact one finished day. On any failure the original files stay put."""
    store = Path(store)
    day = str(day)[:10]
    stamp = now_et() if now is None else (now if now.tzinfo else now.replace(tzinfo=ET)).astimezone(ET)
    today = stamp.date().isoformat()
    result = {
        "store": str(store),
        "day": day,
        "ok": False,
        "skipped": False,
        "dry_run": dry_run,
        "reason": "",
    }
    if store.name in EXCLUDED_STORES or store.name == "nbbo_quotes":
        result.update(skipped=True, reason="excluded_nbbo_quotes", ok=True)
        return result
    if in_market_hours_gate(stamp):
        result.update(skipped=True, reason="market_hours", ok=True)
        return result
    if day >= today:
        result.update(skipped=True, reason="today_or_future", ok=True)
        return result
    if compact_manifest_ready(store, day) and not _legacy_files(store, day):
        result.update(skipped=True, reason="already_compacted", ok=True)
        return result
    if not store.is_dir():
        result.update(skipped=True, reason="missing_store", ok=True)
        return result

    source_files = _source_files(store, day)
    if not source_files and not compact_manifest_ready(store, day):
        result.update(skipped=True, reason="no_source", ok=True)
        return result

    try:
        source = collect_day_records(store, day)
        source_hash = canonical_hash(source)
        source_size = _source_size(store, day)
        grouped = _group_by_hour(source, day)
        plan = {
            "source_count": len(source),
            "source_size": source_size,
            "canonical_sha256": source_hash,
            "hours": {hour: len(rows) for hour, rows in sorted(grouped.items())},
            "source_files": [str(p) for p in source_files],
        }
        result["plan"] = plan
        if dry_run:
            result.update(ok=True, skipped=False, reason="dry_run")
            return result

        lock = store / f"{day}.compact.lock"
        if lock.is_file():
            try:
                old_pid = int(lock.read_text(encoding="ascii").strip() or "0")
            except Exception:
                old_pid = 0
            alive = False
            if old_pid > 0:
                try:
                    os.kill(old_pid, 0)
                    alive = True
                except OSError:
                    alive = False
            if alive:
                raise CompactError(f"compact lock exists for {day}")
            lock.unlink(missing_ok=True)
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode("ascii"))
            os.close(fd)
        except FileExistsError as exc:
            raise CompactError(f"compact lock exists for {day}") from exc
        try:
            staging = staging_dir(store, day)
            shards = _write_staging_shards(staging, grouped)
            verified = _verify_staging(staging, source, shards)
            _crash("verified")
            _publish_staging(store, day, staging)
            full = hour_dir(store, day) / ".full"
            if not full.is_file():
                _atomic_write_bytes(full, b"1\n")
            manifest = {
                "status": "verified",
                "day": day,
                "store": store.name,
                "codec": "gz",
                "timezone": "America/New_York",
                "source_count": verified["source_count"],
                "source_size": source_size,
                "canonical_sha256": verified["canonical_sha256"],
                "shards": shards,
                "created_at_et": stamp.isoformat(),
                "production_weight": PRODUCTION_WEIGHT,
            }
            _write_manifest(store, day, manifest)
            # Re-read published shards before moving the original.
            published = []
            hourly = hour_dir(store, day)
            for item in shards:
                published.extend(_strict_decompress_gz(hourly / item["name"]))
            if len(published) != len(source) or canonical_hash(published) != source_hash:
                raise CompactError("published shards failed the post-publish check")
            moved = _move_originals(store, day)
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            result.update(ok=True, reason="compacted", moved=moved, manifest=manifest)
            return result
        finally:
            try:
                lock.unlink()
            except OSError:
                pass
    except Exception as exc:
        _LOG.exception("compact failed for %s %s; originals left in place", store, day)
        result.update(ok=False, reason=str(exc), error=type(exc).__name__)
        return result


def discover_days(store: Path, today: str) -> list[str]:
    days: set[str] = set()
    if not store.is_dir():
        return []
    for path in store.iterdir():
        name = path.name
        if path.is_file() and len(name) >= 10 and name[4] == "-" and name[7] == "-":
            day = name[:10]
            if day < today:
                days.add(day)
        elif path.is_dir() and len(name) == 10 and name[4] == "-" and name[7] == "-":
            if name < today:
                days.add(name)
    return sorted(days)


def compact_live_window(
    root: str | Path,
    *,
    now: datetime | None = None,
    dry_run: bool = False,
    stores: Iterable[str] | None = None,
    days: Iterable[str] | None = None,
) -> dict:
    """Compact finished days under a live_window data root."""
    root = Path(root)
    stamp = now_et() if now is None else (now if now.tzinfo else now.replace(tzinfo=ET)).astimezone(ET)
    today = stamp.date().isoformat()
    report = {
        "ok": True,
        "dry_run": dry_run,
        "today": today,
        "now_et": stamp.isoformat(),
        "market_hours": in_market_hours_gate(stamp),
        "results": [],
        "production_weight": PRODUCTION_WEIGHT,
    }
    if in_market_hours_gate(stamp):
        report["ok"] = True
        report["skipped"] = "market_hours"
        return report
    wanted = tuple(stores) if stores is not None else COMPACT_STORES
    for name in wanted:
        if name in EXCLUDED_STORES or name == "nbbo_quotes":
            report["results"].append({
                "store": name, "ok": True, "skipped": True, "reason": "excluded_nbbo_quotes",
            })
            continue
        store = root / name if (root / name).is_dir() or root.name != name else root
        if root.name == name:
            store = root
        day_list = list(days) if days is not None else discover_days(store, today)
        for day in day_list:
            item = compact_day(store, day, now=stamp, dry_run=dry_run)
            report["results"].append(item)
            if not item.get("ok"):
                report["ok"] = False
    return report


def alert_failure(message: str) -> None:
    """Log a compact failure. Discord is best-effort and never prints the webhook."""
    _LOG.error("%s", message)
    url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if not url:
        return
    try:
        from quant_lab.notify import send_discord
        send_discord(message[:1800], dry_run=False)
    except Exception:
        _LOG.warning("compact alert could not be sent")
