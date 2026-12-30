"""SQRC看盘升级试跑检查：导入、五个页面、/api/stream_health、已保存大单。

给 windows/window-update.ps1 调用。不连 OPRA，不改方向、门槛或权重。
PRODUCTION_WEIGHT 保持 0.0。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
PAGE_PATHS = ("/", "/data", "/api/crypto", "/api/history/days", "/api/watchlist")
TAB_MARKERS = ("排行", "暗池", "AI")
HOME_MARKERS = (("期权", "大单"),)
IMPORTS = (
    "quant_lab.live_tape",
    "quant_lab.stream_health",
    "quant_lab.opra_live_stream",
    "quant_lab.live_nbbo",
)
SKIP_DIR_NAMES = {"nbbo_quotes"}
SKIP_SUFFIXES = (".sqlite", ".tmp", ".index.sqlite")
SMALL_FILE_BYTES = 2_000_000
ET = ZoneInfo("America/New_York")
# Live option session: disconnected or silent feeds. After hours these are ignored.
QUOTE_AGE_LIMIT_MS = 15_000
TRADE_AGE_LIMIT_MS = 20_000
MARKET_BAD_S = 10.0
REQUEST_FAIL_S = 30.0
FATAL_S = 15.0
PAGE_CHECK_S = 30.0
PAGE_AGE_LIMIT_S = 10.0


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch(port: int, path: str, timeout: float = 5.0):
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}{path}",
        headers={"Host": f"127.0.0.1:{int(port)}"},
    )
    with _opener().open(req, timeout=timeout) as resp:
        return resp.status, resp.read(), resp.headers.get("Content-Type") or ""


def check_imports() -> tuple[bool, str]:
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    try:
        import live_window  # noqa: F401
        for name in IMPORTS:
            __import__(name)
        from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT
        if PRODUCTION_WEIGHT != 0.0:
            return False, "production_weight changed"
    except Exception as exc:  # noqa: BLE001
        return False, f"import failed: {exc}"
    return True, "imports ok"


def saved_large_present(data_root: Path | None) -> bool:
    if data_root is None:
        return False
    root = Path(data_root)
    live = root / "data" / "live_window" if (root / "data" / "live_window").is_dir() else root / "live_window"
    if not live.is_dir() and (root / "ocim01").is_dir():
        live = root
    ocim = live / "ocim01"
    dark = live / "dark"
    for folder in (ocim, dark):
        if not folder.is_dir():
            continue
        for path in folder.rglob("*"):
            if path.is_file() and path.stat().st_size > 2 and path.suffix in {".jsonl", ".zst", ".gz"}:
                return True
            if path.is_file() and path.name.endswith(".jsonl.zst") and path.stat().st_size > 2:
                return True
    return False


def smoke(port: int, data_root: str | Path | None = None) -> tuple[bool, str]:
    ok, reason = check_imports()
    if not ok:
        return False, reason
    try:
        status, body, _ = fetch(port, "/api/stream_health")
    except Exception as exc:  # noqa: BLE001
        return False, f"stream_health unreachable: {exc}"
    if status != 200:
        return False, f"stream_health status {status}"
    try:
        health = json.loads(body.decode("utf-8"))
    except Exception:
        return False, "stream_health not json"
    if not isinstance(health, dict) or health.get("ok") is not True:
        return False, "stream_health not ok"
    if health.get("fatal"):
        return False, f"stream_health fatal: {health.get('fatal_reason') or 'fatal'}"
    if health.get("opra_ws"):
        return False, "trial opened OPRA websocket"
    if health.get("production_weight") not in (0, 0.0, None):
        return False, "production_weight changed"

    html = b""
    for path in PAGE_PATHS:
        try:
            status, body, _ = fetch(port, path)
        except Exception as exc:  # noqa: BLE001
            return False, f"{path} unreachable: {exc}"
        if status != 200:
            return False, f"{path} status {status}"
        if path == "/":
            html = body
        if path == "/data":
            try:
                payload = json.loads(body.decode("utf-8"))
            except Exception:
                return False, "/data not json"
            if not isinstance(payload, dict) or not isinstance(payload.get("options"), list):
                return False, "/data missing options list"
            if saved_large_present(Path(data_root) if data_root else None):
                options = payload.get("options") or []
                dark = payload.get("dark") or []
                if not options and not dark:
                    return False, "saved large orders did not render"
    text = html.decode("utf-8", "replace")
    if "SQRC看盘" not in text and "实时大单" not in text and "Options" not in text:
        return False, "home page missing window markup"
    missing = [mark for mark in TAB_MARKERS if mark not in text]
    if missing:
        return False, "home page missing tabs: " + ",".join(missing)
    if not any(mark in text for mark in HOME_MARKERS[0]):
        return False, "home page missing order tab"
    if "加密" not in text and "Crypto" not in text and "更多" not in text:
        return False, "home page missing crypto tab"
    return True, "smoke ok"


def _skip_name(path: Path) -> bool:
    name = path.name
    if name in SKIP_DIR_NAMES:
        return True
    lower = name.lower()
    return lower.endswith(SKIP_SUFFIXES) or lower.endswith(".sqlite")


def _latest_day(folder: Path) -> str | None:
    days = []
    if not folder.is_dir():
        return None
    for path in folder.iterdir():
        key = path.name[:10]
        if len(key) == 10 and key[4] == "-" and key[7] == "-":
            days.append(key)
    return max(days) if days else None


def _copy_file(src: Path, dst: Path, log) -> None:
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    except OSError as exc:
        log(f"skip locked {src}: {exc}")


def copy_trial_data(src: Path, dst: Path, log=None) -> list[str]:
    """Copy only the latest ocim01/dark day and small files. Never copies nbbo_quotes."""
    notes: list[str] = []

    def note(msg: str) -> None:
        notes.append(msg)
        if log:
            log(msg)

    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True, exist_ok=True)
    live_src = src / "live_window"
    if not live_src.is_dir():
        note("no live_window data to copy")
        return notes
    live_dst = dst / "live_window"
    live_dst.mkdir(parents=True, exist_ok=True)

    for kind in ("ocim01", "dark"):
        folder = live_src / kind
        day = _latest_day(folder)
        if not day:
            continue
        for path in folder.iterdir():
            if not path.name.startswith(day) or _skip_name(path):
                continue
            target = live_dst / kind / path.name
            if path.is_dir():
                for child in path.rglob("*"):
                    if child.is_dir() or _skip_name(child):
                        continue
                    _copy_file(child, target / child.relative_to(path), note)
            elif path.is_file():
                _copy_file(path, target, note)

    for path in live_src.rglob("*"):
        if not path.is_file() or _skip_name(path):
            continue
        rel = path.relative_to(live_src)
        if rel.parts and rel.parts[0] in {"ocim01", "dark", "nbbo_quotes"}:
            continue
        if any(part in SKIP_DIR_NAMES for part in rel.parts):
            continue
        try:
            size = path.stat().st_size
        except OSError as exc:
            note(f"skip locked {path}: {exc}")
            continue
        if size > SMALL_FILE_BYTES:
            continue
        _copy_file(path, live_dst / rel, note)
    return notes


def _real_option_record(path: Path) -> bool:
    if not path.is_file():
        return False
    name = path.name.lower()
    if name.endswith(".sqlite") or name.endswith(".tmp"):
        return False
    try:
        return path.stat().st_size > 2
    except OSError:
        return False


def saved_option_records_present(data_root: Path | None, day: str | None = None) -> bool:
    """True when the given option day, or the latest real record day, has saved prints."""
    if data_root is None:
        return False
    root = Path(data_root)
    live = root / "data" / "live_window" if (root / "data" / "live_window").is_dir() else root / "live_window"
    if not live.is_dir() and (root / "ocim01").is_dir():
        live = root
    ocim = live / "ocim01"
    if not ocim.is_dir():
        return False
    want = str(day or "")[:10]
    if not want:
        days = []
        for path in ocim.iterdir():
            key = path.name[:10]
            if len(key) == 10 and key[4] == "-" and key[7] == "-" and _real_option_record(path):
                days.append(key)
        want = max(days) if days else ""
    if not want:
        return False
    for path in ocim.iterdir():
        if path.name.startswith(want) and _real_option_record(path):
            return True
        if path.is_dir() and path.name.startswith(want):
            for child in path.rglob("*"):
                if _real_option_record(child):
                    return True
    return False


def _option_count(payload: dict) -> int:
    options = payload.get("options")
    if isinstance(options, list):
        return len(options)
    try:
        return int(options)
    except (TypeError, ValueError):
        return 0


def page_check(
    port: int,
    seconds: float = PAGE_CHECK_S,
    data_root: str | Path | None = None,
    interval: float = 1.0,
) -> tuple[bool, str]:
    """After the new version is on 8765, require a live page within `seconds`.

    /data `now` must advance between two reads. When the day has saved option
    records, the options count must be > 0. If /api/stream_health includes
    page_age_s it must be < 10, and page_error must be empty when present.
    """
    deadline = time.time() + max(0.0, float(seconds))
    root = Path(data_root) if data_root else None
    first_now = None
    last_reason = "page check timeout"
    while time.time() < deadline:
        try:
            dstatus, dbody, _ = fetch(port, "/data", timeout=5.0)
            hstatus, hbody, _ = fetch(port, "/api/stream_health", timeout=5.0)
            if dstatus != 200 or hstatus != 200:
                raise RuntimeError(f"status {dstatus}/{hstatus}")
            data = json.loads(dbody.decode("utf-8"))
            health = json.loads(hbody.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last_reason = f"page unreachable: {exc}"
            time.sleep(max(0.2, float(interval)))
            continue
        if not isinstance(data, dict) or not isinstance(health, dict):
            last_reason = "page payload not object"
            time.sleep(max(0.2, float(interval)))
            continue
        now = data.get("now")
        if not now:
            last_reason = "data.now missing"
            time.sleep(max(0.2, float(interval)))
            continue
        day = str(data.get("option_day") or data.get("day") or "")[:10]
        need_options = saved_option_records_present(root, day or None)
        if need_options and _option_count(data) <= 0:
            last_reason = "options empty while day has records"
            time.sleep(max(0.2, float(interval)))
            continue
        if "page_age_s" in health:
            age = health.get("page_age_s")
            try:
                stale = age is None or float(age) >= PAGE_AGE_LIMIT_S
            except (TypeError, ValueError):
                stale = True
            if stale:
                last_reason = f"page_age_s {age}"
                time.sleep(max(0.2, float(interval)))
                continue
        if "page_error" in health and str(health.get("page_error") or "").strip():
            last_reason = f"page_error {health.get('page_error')}"
            time.sleep(max(0.2, float(interval)))
            continue
        if first_now is None:
            first_now = now
            time.sleep(max(0.2, float(interval)))
            continue
        if now != first_now:
            return True, "page ok"
        last_reason = "data.now did not advance"
        time.sleep(max(0.2, float(interval)))
    return False, last_reason


def _live_record_root(data_root: Path) -> Path:
    root = Path(data_root)
    if (root / "live_window").is_dir():
        return root / "live_window"
    if (root / "data" / "live_window").is_dir():
        return root / "data" / "live_window"
    return root / "live_window"


def _line_count(path: Path) -> int:
    try:
        with path.open("rb") as fh:
            return sum(1 for line in fh if line.strip())
    except OSError:
        return 0


def merge_keep_data(live_data: Path, kept_data: Path) -> list[str]:
    """Keep the longer option and dark-pool records. Never copy a shorter file backward."""
    notes: list[str] = []
    live = _live_record_root(Path(live_data))
    kept = _live_record_root(Path(kept_data))
    for kind in ("ocim01", "dark"):
        src_dir = kept / kind
        dst_dir = live / kind
        if not src_dir.is_dir():
            continue
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in src_dir.rglob("*"):
            if not src.is_file() or _skip_name(src):
                continue
            if src.suffix.lower() not in {".jsonl", ".zst", ".gz"} and not src.name.endswith(".jsonl.zst"):
                continue
            dst = dst_dir / src.relative_to(src_dir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(src, dst)
                notes.append(f"restored {dst}")
                continue
            if src.suffix.lower() == ".jsonl" and dst.suffix.lower() == ".jsonl":
                if _line_count(dst) >= _line_count(src) and dst.stat().st_size >= src.stat().st_size:
                    continue
                seen = set()
                merged: list[str] = []
                for path in (dst, src):
                    try:
                        lines = path.read_text(encoding="utf-8").splitlines()
                    except OSError:
                        lines = []
                    for line in lines:
                        if not line.strip() or line in seen:
                            continue
                        seen.add(line)
                        merged.append(line)
                if len(merged) < _line_count(dst):
                    notes.append(f"kept longer {dst}")
                    continue
                dst.write_text("\n".join(merged) + ("\n" if merged else ""), encoding="utf-8")
                notes.append(f"merged {dst}")
            elif src.stat().st_size > dst.stat().st_size:
                shutil.copy2(src, dst)
                notes.append(f"kept longer copy {dst}")
    return notes


def should_skip_rolled_back(sha: str, rolled_sha: str, force: bool) -> bool:
    sha = (sha or "").strip().lower()
    rolled = (rolled_sha or "").strip().lower()
    if force or not sha or not rolled:
        return False
    return sha == rolled or sha.startswith(rolled) or rolled.startswith(sha)


def _market_feed_bad(health: dict) -> str:
    if not health.get("option_live"):
        return ""
    streams = health.get("streams") if isinstance(health.get("streams"), dict) else {}
    checks = (
        ("opra_trades", TRADE_AGE_LIMIT_MS),
        ("opra_quotes", QUOTE_AGE_LIMIT_MS),
    )
    for name, limit in checks:
        row = streams.get(name) if isinstance(streams.get(name), dict) else {}
        if row.get("connected") is False:
            return f"{name} disconnected"
        age = row.get("age_ms")
        try:
            if age is not None and float(age) > limit:
                return f"{name} age_ms {age}"
        except (TypeError, ValueError):
            continue
    return ""


def watch(
    port: int,
    seconds: float,
    stale_s: float = 10.0,
    interval: float = 1.0,
    fail_s: float = REQUEST_FAIL_S,
    fatal_s: float = FATAL_S,
) -> tuple[bool, str]:
    """Watch the live window. A single slow request does not fail; 30s of failures does.

    Snapshot time must advance. now_ts is ignored because it is rewritten on every request.
    During the option session, disconnected or stale OPRA trades/quotes also fail.
    After hours, missing prints alone do not fail.
    A single fatal sample does not fail; fatal must stay set for fatal_s seconds.
    """
    deadline = time.time() + max(0.0, float(seconds))
    last_snap = None
    last_change = time.time()
    fail_since = None
    market_since = None
    fatal_since = None
    saw_snapshot = False
    while time.time() < deadline:
        try:
            status, body, _ = fetch(port, "/api/stream_health", timeout=5.0)
            dstatus, dbody, _ = fetch(port, "/data", timeout=5.0)
            if status != 200 or dstatus != 200:
                raise RuntimeError(f"status {status}/{dstatus}")
            health = json.loads(body.decode("utf-8"))
            data = json.loads(dbody.decode("utf-8"))
            fail_since = None
        except Exception as exc:  # noqa: BLE001
            now = time.time()
            if fail_since is None:
                fail_since = now
            elif now - fail_since >= float(fail_s):
                return False, f"stream_health stopped for >{fail_s:.0f}s: {exc}"
            time.sleep(max(0.2, float(interval)))
            continue
        if not isinstance(health, dict) or not isinstance(data, dict):
            return False, "health or data not object"
        saw_snapshot = True
        if health.get("fatal") or health.get("ok") is False:
            now = time.time()
            if fatal_since is None:
                fatal_since = now
            elif now - fatal_since >= float(fatal_s):
                return False, f"fatal: {health.get('fatal_reason') or health.get('error') or 'health fatal'}"
            time.sleep(max(0.2, float(interval)))
            continue
        fatal_since = None
        snap = health.get("snapshot_ts") or data.get("now")
        saw_snapshot = True
        now = time.time()
        if snap != last_snap:
            last_snap = snap
            last_change = now
        elif now - last_change > float(stale_s):
            return False, f"snapshot stale >{stale_s:.0f}s"
        bad = _market_feed_bad(health)
        if bad:
            if market_since is None:
                market_since = now
            elif now - market_since > MARKET_BAD_S:
                return False, bad
        else:
            market_since = None
        time.sleep(max(0.2, float(interval)))
    if not saw_snapshot:
        return False, "snapshot never updated"
    return True, "watch ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("imports")
    p_smoke = sub.add_parser("smoke")
    p_smoke.add_argument("--port", type=int, required=True)
    p_smoke.add_argument("--data-root", default="")
    p_page = sub.add_parser("page-check")
    p_page.add_argument("--port", type=int, default=8765)
    p_page.add_argument("--seconds", type=float, default=PAGE_CHECK_S)
    p_page.add_argument("--data-root", default="")
    p_watch = sub.add_parser("watch")
    p_watch.add_argument("--port", type=int, default=8765)
    p_watch.add_argument("--seconds", type=float, required=True)
    p_watch.add_argument("--stale", type=float, default=10.0)
    p_watch.add_argument("--fail-seconds", type=float, default=REQUEST_FAIL_S)
    p_watch.add_argument("--fatal-seconds", type=float, default=FATAL_S)
    p_keep = sub.add_parser("merge-keep-data")
    p_keep.add_argument("--live", required=True)
    p_keep.add_argument("--kept", required=True)
    p_copy = sub.add_parser("copy-trial-data")
    p_copy.add_argument("--src", required=True)
    p_copy.add_argument("--dst", required=True)
    p_skip = sub.add_parser("skip-rolled-back")
    p_skip.add_argument("--sha", required=True)
    p_skip.add_argument("--rolled", default="")
    p_skip.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.cmd == "imports":
        ok, reason = check_imports()
    elif args.cmd == "smoke":
        ok, reason = smoke(args.port, args.data_root or None)
    elif args.cmd == "page-check":
        ok, reason = page_check(args.port, seconds=args.seconds, data_root=args.data_root or None)
    elif args.cmd == "merge-keep-data":
        notes = merge_keep_data(Path(args.live), Path(args.kept))
        print("\n".join(notes) if notes else "keep ok", flush=True)
        return 0
    elif args.cmd == "copy-trial-data":
        notes = copy_trial_data(Path(args.src), Path(args.dst))
        print("\n".join(notes) if notes else "copy ok", flush=True)
        return 0
    elif args.cmd == "skip-rolled-back":
        skip = should_skip_rolled_back(args.sha, args.rolled, args.force)
        print("skip" if skip else "install", flush=True)
        return 0 if not skip else 3
    else:
        ok, reason = watch(
            args.port, args.seconds, stale_s=args.stale, fail_s=args.fail_seconds, fatal_s=args.fatal_seconds
        )
    print(reason, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
