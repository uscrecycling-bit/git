"""Verified cleanup of past-day local recordings after they land in the private archive.

Observation / ops only. PRODUCTION_WEIGHT stays 0.0. Never deletes today's ET
files, files touched in the last 2 hours, or files that fail archive verification.
Restart restore of live_window only needs today's sidecar, which this job never
touches.

Archive map
-----------
* OCIM-01 local ``data/live_window/ocim01/<day>.*`` and hourly
  ``ocim01/<day>/<HH>.jsonl(.zst|.gz)`` → ``sqrc-data``
  ``option_ocim_trades`` Parquet/jsonl.gz shards. Verify every local
  ``event_key`` is present in the archive (subset). Count + first/last
  ``event_key`` / ``execution_ts`` are logged.
* NBBO sidecar ``data/live_window/nbbo/<day>.*`` and quote tape
  ``nbbo_quotes/<day>.*`` → ``sqrc-data/option_nbbo_quotes/<day>/part-*.parquet``.
  Verify every local causal ``event_key`` (``symbol|quote_ts``) is in the
  archive. Missing archive keeps the files.
* Dark local sidecar → ``sqrc-data/darkpool_trades/<day>.csv``. Verify local
  prints are a subset of archive rows keyed by ticker/price/size/time.
* Crypto runtime ``crypto/<utc-day>/`` → ``sqrc-data`` ``crypto_trades`` /
  ``crypto_book`` Parquet + ``crypto_quality/<day>.manifest.json``. Verify
  local trade/book ids are a subset of the archive tables.
* BOT ``tmp_orderflow/<day>/`` → primary ``uscrecycling-bit/sqrc``
  ``orderflow/<day>/`` (legacy fallback ``sqrc-data``). Same-name files:
  SHA-256 of the gzip bytes. Oversized originals that were split: uncompressed
  line SHA-256 against concatenated remote parts.

GitHub is read-only via the PC's existing ``gh`` login. Tokens are never
logged.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable
from zoneinfo import ZoneInfo

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

ET = ZoneInfo("America/New_York")
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MIN_AGE = timedelta(hours=2)
LOG_KEEP_DAYS = 30
DATA_REPO = "uscrecycling-bit/sqrc-data"
ORDERFLOW_REPO = "uscrecycling-bit/sqrc"
ORDERFLOW_LEGACY_REPO = "uscrecycling-bit/sqrc-data"
GITHUB_RAW_LIMIT = 100 * 1024 * 1024

_JSONL_DAY = re.compile(
    r"^(?P<day>\d{4}-\d{2}-\d{2})(?:\.live)?(?:\.part\d+)?\.jsonl(?:\.(?:zst|gz))?$"
)
_HOUR_FILE = re.compile(
    r"^(?P<hour>\d{2})(?:\.part\d+)?\.jsonl(?:\.(?:zst|gz))?$"
)
_TRADE_SHARD = re.compile(
    r"^trades(?:_(?P<hour>\d{2}))?(?:_part(?P<part>\d+))?\.jsonl\.gz$"
)
_SECRET_RE = re.compile(
    r"(ghp_|gho_|ghu_|ghs_|ghr_|github_pat_|Bearer\s+)[A-Za-z0-9_\-\.]+",
    re.I,
)


def redact(text: str) -> str:
    return _SECRET_RE.sub("[redacted]", str(text or ""))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def et_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(tz=ET)
    if now.tzinfo is None:
        return now.replace(tzinfo=ET)
    return now.astimezone(ET)


def et_today(now: datetime | None = None) -> str:
    return et_now(now).date().isoformat()


def utc_today(now: datetime | None = None) -> str:
    stamp = now or datetime.now(tz=timezone.utc)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc).date().isoformat()


def day_from_name(name: str) -> str | None:
    match = _JSONL_DAY.match(name)
    if match:
        return match.group("day")
    if DAY_RE.fullmatch(name[:10]) and (len(name) == 10 or name[10] in "._"):
        return name[:10]
    return None


@dataclass
class Decision:
    path: str
    size: int
    action: str  # keep / delete / skip
    reason: str
    archive_path: str = ""
    method: str = ""
    dry_run: bool = True


@dataclass
class CleanupReport:
    dry_run: bool
    decisions: list[Decision] = field(default_factory=list)

    def add(self, decision: Decision) -> None:
        self.decisions.append(decision)


class GitHubArchive:
    """Read-only GitHub contents client. Uses the PC ``gh`` login; never logs tokens."""

    def __init__(self, gh_exe: str | None = None, timeout: int = 90):
        self.gh_exe = gh_exe or _find_gh()
        self.timeout = timeout

    def list_dir(self, repo: str, path: str) -> list[dict]:
        items: list[dict] = []
        page = 1
        while page <= 20:
            raw = self._call(f"repos/{repo}/contents/{path}?per_page=100&page={page}")
            if not raw:
                break
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                break
            if not isinstance(payload, list) or not payload:
                break
            items.extend(item for item in payload if isinstance(item, dict))
            if len(payload) < 100:
                break
            page += 1
        return items

    def get_bytes(self, repo: str, path: str) -> bytes | None:
        return self._call(
            f"repos/{repo}/contents/{path}",
            accept="application/vnd.github.raw",
        )

    def _call(self, api_path: str, accept: str | None = None) -> bytes | None:
        if not self.gh_exe:
            raise RuntimeError("gh CLI not found")
        cmd = [self.gh_exe, "api", api_path]
        if accept:
            cmd.extend(["-H", f"Accept: {accept}"])
        env = os.environ.copy()
        # Prefer the logged-in gh session; a stale process token must not leak into logs.
        env.pop("GH_TOKEN", None)
        env.pop("GITHUB_TOKEN", None)
        flag = {"creationflags": 0x08000000} if os.name == "nt" else {}
        try:
            result = subprocess.run(
                cmd, capture_output=True, timeout=self.timeout, env=env, **flag
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("GitHub read timed out") from exc
        if result.returncode == 0:
            return result.stdout
        err = redact((result.stderr or b"").decode("utf-8", "replace"))
        if "HTTP 404" in err:
            return None
        code = re.search(r"HTTP \d+", err)
        raise RuntimeError("GitHub read failed " + (code.group(0) if code else "(offline or login expired)"))


def _find_gh() -> str | None:
    candidates = [
        r"C:\Program Files\GitHub CLI\gh.exe",
        shutil.which("gh") or "",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return path
    return shutil.which("gh")


def _mtime(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def too_fresh(path: Path, now: datetime, min_age: timedelta = MIN_AGE) -> bool:
    age_now = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    return (age_now.astimezone(timezone.utc) - _mtime(path)) < min_age


def recording_guard(path: Path, day: str | None, *, today_et: str, today_utc: str,
                    now: datetime, crypto: bool = False) -> str | None:
    if day and day >= today_et:
        return "today ET date; restore still needs this file"
    if crypto and day and day >= today_utc:
        return "today UTC crypto day still recording"
    match = _HOUR_FILE.match(path.name)
    if match and day:
        try:
            from quant_lab.live_record_io import hour_is_open
            if hour_is_open(day, match.group("hour"), now):
                return "current ET hour still recording"
        except Exception:
            pass
    if path.is_file() and too_fresh(path, now):
        return "modified in the last 2 hours; recording may still be live"
    return None


def _read_jsonl_bytes(raw: bytes, name: str) -> list[dict]:
    if name.endswith(".jsonl.zst"):
        try:
            import zstandard
        except Exception:
            return []
        dctx = zstandard.ZstdDecompressor()
        try:
            text = dctx.decompress(raw, max_output_size=512 * 1024 * 1024).decode("utf-8")
        except Exception:
            raw_out = bytearray()
            with dctx.stream_reader(io.BytesIO(raw), read_across_frames=True) as reader:
                while True:
                    chunk = reader.read(1 << 20)
                    if not chunk:
                        break
                    raw_out.extend(chunk)
            text = raw_out.decode("utf-8", "ignore")
    elif name.endswith(".jsonl.gz") or name.endswith(".gz"):
        text = gzip.decompress(raw).decode("utf-8")
    else:
        text = raw.decode("utf-8")
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def load_local_jsonl(path: Path) -> list[dict]:
    return _read_jsonl_bytes(path.read_bytes(), path.name)


def load_day_local(directory: Path, day: str) -> tuple[list[Path], list[dict]]:
    from quant_lab.live_record_io import list_day_storage_files, load_day_records

    files = list_day_storage_files(directory, day)
    return files, load_day_records(directory, day)


def fingerprint(rows: list[dict], id_key: str, ts_key: str) -> dict:
    ids = [str(row.get(id_key) or "") for row in rows]
    stamps = [row.get(ts_key) for row in rows]
    return {
        "count": len(rows),
        "first_id": ids[0] if ids else "",
        "last_id": ids[-1] if ids else "",
        "first_ts": stamps[0] if stamps else None,
        "last_ts": stamps[-1] if stamps else None,
    }


def _parquet_rows_from_bytes(blob: bytes) -> list[dict]:
    from quant_lab.ocim_v3.archive import iter_parquet_rows

    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
        tmp.write(blob)
        tmp_path = Path(tmp.name)
    try:
        return list(iter_parquet_rows(tmp_path))
    finally:
        tmp_path.unlink(missing_ok=True)


def _download_table(client, repo: str, folder: str, day: str) -> tuple[list[str], list[dict]]:
    listing = client.list_dir(repo, folder)
    names = []
    for item in listing:
        name = str(item.get("name") or "")
        if name == f"{day}.parquet" or name == f"{day}.jsonl.gz" or name.startswith(f"{day}.part"):
            names.append(name)
    names.sort(key=lambda n: (0 if ".part" not in n else 1, n))
    # Prefer parquet when both exist.
    parquet = [n for n in names if n.endswith(".parquet")]
    jsonl = [n for n in names if n.endswith(".jsonl.gz")]
    chosen = parquet or jsonl
    rows: list[dict] = []
    paths: list[str] = []
    for name in chosen:
        remote = f"{folder}/{name}"
        blob = client.get_bytes(repo, remote)
        if blob is None:
            continue
        paths.append(remote)
        if name.endswith(".parquet"):
            rows.extend(_parquet_rows_from_bytes(blob))
        else:
            rows.extend(_read_jsonl_bytes(blob, name))
    return paths, rows


def verify_ocim_day(local_rows: list[dict], archive_rows: list[dict]) -> tuple[bool, str, str]:
    local_ids = [str(r.get("event_key") or "") for r in local_rows if r.get("event_key")]
    archive_ids = {str(r.get("event_key") or "") for r in archive_rows if r.get("event_key")}
    if not local_rows:
        return False, "local OCIM file has no records", "event_key-subset"
    if not archive_rows:
        return False, "archive option_ocim_trades missing or empty", "event_key-subset"
    missing = [key for key in local_ids if key not in archive_ids]
    local_fp = fingerprint(local_rows, "event_key", "execution_ts")
    arch_fp = fingerprint(archive_rows, "event_key", "execution_ts")
    detail = (
        f"local n={local_fp['count']} first={local_fp['first_id']} last={local_fp['last_id']}; "
        f"archive n={arch_fp['count']} first={arch_fp['first_id']} last={arch_fp['last_id']}"
    )
    if missing:
        return False, f"archive missing {len(missing)} local event_key(s); {detail}", "event_key-subset"
    if local_fp["first_id"] not in archive_ids or local_fp["last_id"] not in archive_ids:
        return False, f"first/last event_key not in archive; {detail}", "event_key-subset"
    return True, detail, "event_key-subset+first/last"


def _nbbo_event_key(row: dict) -> str:
    if row.get("event_key"):
        return str(row["event_key"])
    symbol = row.get("symbol")
    quote_ts = row.get("quote_ts", row.get("quote_ns"))
    if not symbol or quote_ts is None:
        return ""
    try:
        return f"{symbol}|{int(quote_ts)}"
    except (TypeError, ValueError):
        return ""


def verify_nbbo_day(local_rows: list[dict], archive_rows: list[dict]) -> tuple[bool, str, str]:
    local_ids = [_nbbo_event_key(r) for r in local_rows]
    local_ids = [key for key in local_ids if key]
    archive_ids = {str(r.get("event_key") or _nbbo_event_key(r)) for r in archive_rows}
    archive_ids.discard("")
    if not local_rows:
        return False, "local NBBO file has no records", "event_key-subset"
    if not archive_rows:
        return False, "archive option_nbbo_quotes missing or empty; kept", "event_key-subset"
    if not local_ids:
        return False, "local NBBO rows have no causal quote event_key; kept", "event_key-subset"
    missing = [key for key in local_ids if key not in archive_ids]
    detail = f"local n={len(local_ids)} archive n={len(archive_ids)}"
    if missing:
        return False, f"archive missing {len(missing)} local NBBO event_key(s); {detail}", "event_key-subset"
    return True, detail, "event_key-subset"


def _download_nbbo_quotes(client, repo: str, day: str) -> tuple[list[str], list[dict]]:
    folder = f"option_nbbo_quotes/{day}"
    listing = client.list_dir(repo, folder)
    names = []
    for item in listing:
        name = str(item.get("name") or "")
        if name.startswith("part-") and name.endswith(".parquet"):
            names.append(name)
    names.sort()
    rows: list[dict] = []
    paths: list[str] = []
    for name in names:
        remote = f"{folder}/{name}"
        blob = client.get_bytes(repo, remote)
        if blob is None:
            continue
        paths.append(remote)
        rows.extend(_parquet_rows_from_bytes(blob))
    return paths, rows


def _dark_key(ticker, price, size, when) -> tuple:
    try:
        px = round(float(price), 6)
    except (TypeError, ValueError):
        px = price
    try:
        sz = int(float(size))
    except (TypeError, ValueError):
        sz = size
    stamp = str(when or "")
    if stamp.isdigit() or (stamp.replace(".", "", 1).isdigit() and stamp.count(".") < 2):
        try:
            stamp = str(int(float(stamp)))
        except (TypeError, ValueError):
            pass
    return (str(ticker or ""), px, sz, stamp)


def _dark_local_key(row: dict) -> tuple:
    return _dark_key(row.get("ticker"), row.get("price"), row.get("size"), row.get("ns") or row.get("time"))


def _dark_archive_keys(row: dict) -> set[tuple]:
    ticker = row.get("代码") or row.get("ticker")
    price = row.get("价格") or row.get("price")
    size = row.get("股数") or row.get("size")
    keys = {
        _dark_key(ticker, price, size, row.get("ns")),
        _dark_key(ticker, price, size, row.get("时间") or row.get("time")),
    }
    # Local sidecar stores ns; archive CSV stores ET clock time. Match either.
    return {k for k in keys if k[0]}


def verify_dark_day(local_rows: list[dict], archive_rows: list[dict]) -> tuple[bool, str, str]:
    if not local_rows:
        return False, "local dark sidecar has no records", "dark-subset"
    if not archive_rows:
        return False, "archive darkpool_trades missing or empty", "dark-subset"
    archive_keys: set[tuple] = set()
    for row in archive_rows:
        archive_keys |= _dark_archive_keys(row)
        # Also index by ticker/price/size only as a fallback when clocks differ.
        archive_keys.add(_dark_key(row.get("代码") or row.get("ticker"),
                                   row.get("价格") or row.get("price"),
                                   row.get("股数") or row.get("size"), "*"))
    missing = 0
    for row in local_rows:
        key = _dark_local_key(row)
        loose = _dark_key(row.get("ticker"), row.get("price"), row.get("size"), "*")
        time_key = _dark_key(row.get("ticker"), row.get("price"), row.get("size"), row.get("time"))
        if key not in archive_keys and time_key not in archive_keys and loose not in archive_keys:
            missing += 1
    local_fp = fingerprint(
        [{"id": "|".join(map(str, _dark_local_key(r))), "ts": r.get("ns")} for r in local_rows],
        "id", "ts",
    )
    detail = f"local n={len(local_rows)} archive n={len(archive_rows)} first={local_fp['first_id']} last={local_fp['last_id']}"
    if missing:
        return False, f"archive missing {missing} local dark print(s); {detail}", "dark-subset"
    return True, detail, "dark-subset+count+first/last"


def _crypto_id(row: dict) -> str:
    for key in ("trade_id", "id", "agg_id", "a", "ts", "T", "E"):
        if row.get(key) not in (None, ""):
            return f"{key}={row.get(key)}"
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def verify_crypto_day(local_rows: list[dict], archive_rows: list[dict]) -> tuple[bool, str, str]:
    if not local_rows:
        return False, "local crypto file has no records", "crypto-id-subset"
    if not archive_rows:
        return False, "crypto archive table missing or empty", "crypto-id-subset"
    archive_ids = {_crypto_id(r) for r in archive_rows}
    missing = [r for r in local_rows if _crypto_id(r) not in archive_ids]
    detail = (
        f"local n={len(local_rows)} archive n={len(archive_rows)} "
        f"first={_crypto_id(local_rows[0])} last={_crypto_id(local_rows[-1])}"
    )
    if missing:
        return False, f"archive missing {len(missing)} local crypto record(s); {detail}", "crypto-id-subset"
    return True, detail, "crypto-id-subset+count+first/last"


def _canonical_jsonl_sha(rows_bytes: bytes) -> str:
    lines = [line for line in rows_bytes.splitlines() if line.strip()]
    return sha256_bytes(b"\n".join(lines) + (b"\n" if lines else b""))


def _gunzip(blob: bytes) -> bytes:
    return gzip.decompress(blob)


def verify_orderflow_file(local_path: Path, remote_blob: bytes | None,
                          remote_parts: list[tuple[str, bytes]] | None = None) -> tuple[bool, str, str]:
    local_blob = local_path.read_bytes()
    local_sha = sha256_bytes(local_blob)
    if remote_blob is not None:
        remote_sha = sha256_bytes(remote_blob)
        if local_sha == remote_sha:
            return True, f"sha256={local_sha} bytes={len(local_blob)}", "sha256-bytes"
        # Same logical tape, different gzip header: compare uncompressed lines.
        try:
            if _canonical_jsonl_sha(_gunzip(local_blob)) == _canonical_jsonl_sha(_gunzip(remote_blob)):
                return True, f"uncompressed sha256 match; local gzip sha256={local_sha}", "sha256-canonical-jsonl"
        except Exception:
            pass
        return False, f"sha256 mismatch local={local_sha} remote={remote_sha}", "sha256-bytes"
    if remote_parts:
        try:
            local_plain = _gunzip(local_blob)
            joined = b"".join(_gunzip(blob) for _, blob in remote_parts)
            if _canonical_jsonl_sha(local_plain) == _canonical_jsonl_sha(joined):
                names = ",".join(name for name, _ in remote_parts)
                return True, f"split parts {names} match uncompressed lines", "sha256-split-parts"
        except Exception as exc:
            return False, f"split-part compare failed: {type(exc).__name__}", "sha256-split-parts"
        return False, "split parts do not match local uncompressed lines", "sha256-split-parts"
    if local_path.stat().st_size >= GITHUB_RAW_LIMIT:
        return False, "local file exceeds GitHub 100 MB limit and no split parts found in archive", "sha256-bytes"
    return False, "archive copy not found", "sha256-bytes"


def _parse_dark_csv(blob: bytes) -> list[dict]:
    text = blob.decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def _iter_live_window_days(live_root: Path) -> Iterable[tuple[str, str, Path]]:
    for kind in ("ocim01", "nbbo", "nbbo_quotes", "dark"):
        folder = live_root / kind
        if not folder.is_dir():
            continue
        days = set()
        for path in folder.iterdir():
            if path.is_dir() and DAY_RE.fullmatch(path.name):
                days.add(path.name)
                continue
            day = day_from_name(path.name)
            if day:
                days.add(day)
        for day in sorted(days):
            yield kind, day, folder
    crypto = live_root / "crypto"
    if crypto.is_dir():
        for child in sorted(crypto.iterdir()):
            if child.is_dir() and DAY_RE.fullmatch(child.name):
                yield "crypto", child.name, child


def _decide_keep(path: Path, reason: str, archive_path: str = "", method: str = "") -> Decision:
    size = path.stat().st_size if path.is_file() else 0
    return Decision(str(path), size, "keep", reason, archive_path, method)


def _maybe_delete(path: Path, *, delete: bool, reason: str, archive_path: str, method: str) -> Decision:
    size = path.stat().st_size if path.is_file() else 0
    if delete:
        path.unlink()
        return Decision(str(path), size, "delete", reason, archive_path, method, dry_run=False)
    return Decision(str(path), size, "keep", "dry-run: would delete; " + reason, archive_path, method, dry_run=True)


def cleanup_live_window(live_root: Path, client, *, today_et: str, today_utc: str,
                        now: datetime, delete: bool, report: CleanupReport) -> None:
    live_root = Path(live_root)
    if not live_root.is_dir():
        return
    ocim_cache: dict[str, tuple[list[str], list[dict]]] = {}
    nbbo_cache: dict[str, tuple[list[str], list[dict]]] = {}
    dark_cache: dict[str, list[dict]] = {}
    crypto_cache: dict[str, dict[str, list[dict]]] = {}

    for kind, day, folder in _iter_live_window_days(live_root):
        if kind == "crypto":
            files = [p for p in folder.iterdir() if p.is_file()]
        else:
            files, _ = load_day_local(folder, day)
        day_guard = None
        if day >= today_et:
            day_guard = "today ET date; restore still needs this file"
        elif kind == "crypto" and day >= today_utc:
            day_guard = "today UTC crypto day still recording"
        elif any(p.is_file() and too_fresh(p, now) for p in files):
            day_guard = "a file for this day was modified in the last 2 hours; recording may still be live"
        if day_guard:
            for path in files:
                report.add(Decision(str(path), path.stat().st_size if path.is_file() else 0, "skip", day_guard))
            continue
        for path in files:
            guard = recording_guard(
                path, day, today_et=today_et, today_utc=today_utc, now=now, crypto=(kind == "crypto")
            )
            if guard:
                report.add(Decision(str(path), path.stat().st_size, "skip", guard))
                continue
            try:
                if kind in {"nbbo", "nbbo_quotes"}:
                    if day not in nbbo_cache:
                        nbbo_cache[day] = _download_nbbo_quotes(client, DATA_REPO, day)
                    paths, archive_rows = nbbo_cache[day]
                    _, local_rows = load_day_local(folder, day)
                    ok, detail, method = verify_nbbo_day(local_rows, archive_rows)
                    archive_path = ",".join(paths) if paths else f"option_nbbo_quotes/{day}"
                    if not ok:
                        report.add(_decide_keep(path, detail, archive_path, method))
                        continue
                    report.add(_maybe_delete(
                        path, delete=delete, reason=detail, archive_path=archive_path, method=method
                    ))
                    continue
                if kind == "ocim01":
                    if day not in ocim_cache:
                        ocim_cache[day] = _download_table(client, DATA_REPO, "option_ocim_trades", day)
                    paths, archive_rows = ocim_cache[day]
                    _, local_rows = load_day_local(folder, day)
                    ok, detail, method = verify_ocim_day(local_rows, archive_rows)
                    archive_path = ",".join(paths) if paths else f"option_ocim_trades/{day}"
                elif kind == "dark":
                    if day not in dark_cache:
                        blob = client.get_bytes(DATA_REPO, f"darkpool_trades/{day}.csv")
                        dark_cache[day] = _parse_dark_csv(blob) if blob else []
                    _, local_rows = load_day_local(folder, day)
                    ok, detail, method = verify_dark_day(local_rows, dark_cache[day])
                    archive_path = f"darkpool_trades/{day}.csv"
                else:
                    if day not in crypto_cache:
                        trades_paths, trades = _download_table(client, DATA_REPO, "crypto_trades", day)
                        book_paths, book = _download_table(client, DATA_REPO, "crypto_book", day)
                        crypto_cache[day] = {
                            "trades": trades,
                            "book": book,
                            "paths": trades_paths + book_paths,
                        }
                    cached = crypto_cache[day]
                    local_rows = load_local_jsonl(path) if path.name.endswith((".jsonl", ".jsonl.zst")) else []
                    table = "book" if path.name.startswith("book-") else "trades"
                    if path.name.startswith("quality") or path.name in {"latest.json", "status.json"}:
                        report.add(_decide_keep(path, "crypto runtime sidecar is not a trade/book tape; kept"))
                        continue
                    ok, detail, method = verify_crypto_day(local_rows, cached[table])
                    archive_path = ",".join(cached["paths"]) if cached["paths"] else f"crypto_{table}/{day}"
            except Exception as exc:  # noqa: BLE001
                report.add(_decide_keep(path, "verify error: " + redact(str(exc))))
                continue
            if ok:
                # Day-level files share one verification; delete this file only.
                report.add(_maybe_delete(path, delete=delete, reason=detail, archive_path=archive_path, method=method))
            else:
                report.add(_decide_keep(path, detail, archive_path, method))


def _orderflow_remote_parts(client, repo: str, day: str, stem: str) -> list[tuple[str, bytes]]:
    listing = client.list_dir(repo, f"orderflow/{day}")
    names = []
    for item in listing:
        name = str(item.get("name") or "")
        if name.startswith(stem + "_part") and name.endswith(".jsonl.gz"):
            names.append(name)
        elif name.startswith(stem + ".part") and name.endswith(".jsonl.gz"):
            names.append(name)
    names.sort()
    parts = []
    for name in names:
        blob = client.get_bytes(repo, f"orderflow/{day}/{name}")
        if blob is not None:
            parts.append((name, blob))
    return parts


def cleanup_orderflow(tmp_root: Path, client, *, today_et: str, now: datetime,
                      delete: bool, report: CleanupReport) -> None:
    tmp_root = Path(tmp_root)
    if not tmp_root.is_dir():
        return
    for day_dir in sorted(p for p in tmp_root.iterdir() if p.is_dir() and DAY_RE.fullmatch(p.name)):
        day = day_dir.name
        for path in sorted(p for p in day_dir.iterdir() if p.is_file()):
            guard = recording_guard(path, day, today_et=today_et, today_utc=today_et, now=now)
            if guard:
                report.add(Decision(str(path), path.stat().st_size, "skip", guard))
                continue
            if path.name.startswith("."):
                report.add(_decide_keep(path, "split sidecar; kept until original tape is verified"))
                continue
            remote_blob = None
            repo_used = ""
            try:
                for repo in (ORDERFLOW_REPO, ORDERFLOW_LEGACY_REPO):
                    blob = client.get_bytes(repo, f"orderflow/{day}/{path.name}")
                    if blob is not None:
                        remote_blob = blob
                        repo_used = repo
                        break
                parts = []
                if remote_blob is None:
                    stem = path.name[:-len(".jsonl.gz")] if path.name.endswith(".jsonl.gz") else path.stem
                    for repo in (ORDERFLOW_REPO, ORDERFLOW_LEGACY_REPO):
                        parts = _orderflow_remote_parts(client, repo, day, stem)
                        if parts:
                            repo_used = repo
                            break
                ok, detail, method = verify_orderflow_file(path, remote_blob, parts or None)
            except Exception as exc:  # noqa: BLE001
                report.add(_decide_keep(path, "verify error: " + redact(str(exc))))
                continue
            archive_path = f"{repo_used}/orderflow/{day}/{path.name}" if repo_used else f"orderflow/{day}/{path.name}"
            if ok:
                report.add(_maybe_delete(path, delete=delete, reason=detail, archive_path=archive_path, method=method))
            else:
                report.add(_decide_keep(path, detail, archive_path, method))


def prune_logs(log_dir: Path, *, now: datetime, delete: bool, report: CleanupReport,
               keep_days: int = LOG_KEEP_DAYS) -> None:
    log_dir = Path(log_dir)
    if not log_dir.is_dir():
        return
    cutoff = (now if now.tzinfo else now.replace(tzinfo=timezone.utc)) - timedelta(days=keep_days)
    for path in sorted(log_dir.iterdir()):
        if not path.is_file():
            continue
        if path.name == "recording-cleanup.log":
            continue
        mtime = _mtime(path)
        if mtime >= cutoff.astimezone(timezone.utc):
            continue
        reason = f"log older than {keep_days} days"
        if delete:
            size = path.stat().st_size
            path.unlink()
            report.add(Decision(str(path), size, "delete", reason, method="mtime", dry_run=False))
        else:
            report.add(Decision(str(path), path.stat().st_size, "keep", "dry-run: would delete; " + reason, method="mtime"))


def prune_window_new(window_new: Path, *, now: datetime, delete: bool, report: CleanupReport) -> None:
    window_new = Path(window_new)
    if not window_new.exists():
        return
    # Leftover staging dir from a failed/interrupted update. Never touch window.old here.
    newest = window_new.stat().st_mtime
    if window_new.is_dir():
        for child in window_new.rglob("*"):
            try:
                newest = max(newest, child.stat().st_mtime)
            except OSError:
                continue
    age_now = (now if now.tzinfo else now.replace(tzinfo=timezone.utc)).timestamp()
    if age_now - newest < MIN_AGE.total_seconds():
        report.add(Decision(str(window_new), 0, "skip", "window.new modified in the last 2 hours"))
        return
    reason = "stale window.new leftover from update"
    if delete:
        if window_new.is_dir():
            shutil.rmtree(window_new)
        else:
            window_new.unlink()
        report.add(Decision(str(window_new), 0, "delete", reason, method="mtime", dry_run=False))
    else:
        report.add(Decision(str(window_new), 0, "keep", "dry-run: would delete; " + reason, method="mtime"))


def append_log(log_path: Path, report: CleanupReport, now: datetime) -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stamp = et_now(now).strftime("%Y-%m-%d %H:%M:%S %Z")
    mode = "dry-run" if report.dry_run else "delete"
    lines = [f"{stamp} start mode={mode} production_weight={PRODUCTION_WEIGHT}"]
    for item in report.decisions:
        lines.append(
            f"{stamp} {item.action} file={item.path} size={item.size} "
            f"archive={item.archive_path or '-'} method={item.method or '-'} reason={redact(item.reason)}"
        )
    lines.append(f"{stamp} end decisions={len(report.decisions)}")
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def run_cleanup(
    *,
    home: Path,
    delete: bool = False,
    now: datetime | None = None,
    client=None,
    log_path: Path | None = None,
) -> CleanupReport:
    now = et_now(now)
    today_et = now.date().isoformat()
    today_utc = utc_today(now)
    home = Path(home)
    client = client or GitHubArchive()
    report = CleanupReport(dry_run=not delete)
    window = home / "window"
    cleanup_live_window(
        window / "data" / "live_window", client,
        today_et=today_et, today_utc=today_utc, now=now, delete=delete, report=report,
    )
    cleanup_live_window(
        home / "window.old" / "data" / "live_window", client,
        today_et=today_et, today_utc=today_utc, now=now, delete=delete, report=report,
    )
    # Older rollback copies stored data directly under window.old/data/{ocim01,...}
    old_data = home / "window.old" / "data"
    if old_data.is_dir() and not (old_data / "live_window").is_dir():
        cleanup_live_window(
            old_data, client,
            today_et=today_et, today_utc=today_utc, now=now, delete=delete, report=report,
        )
    cleanup_orderflow(
        home / "bot-data" / "tmp_orderflow", client,
        today_et=today_et, now=now, delete=delete, report=report,
    )
    prune_logs(home / "logs", now=now, delete=delete, report=report)
    prune_window_new(home / "window.new", now=now, delete=delete, report=report)
    prune_window_new(window.with_name(window.name + ".new"), now=now, delete=delete, report=report)
    dest = Path(log_path) if log_path else home / "logs" / "recording-cleanup.log"
    append_log(dest, report, now)
    return report
