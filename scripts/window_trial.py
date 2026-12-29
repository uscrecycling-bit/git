"""SQRC看盘升级试跑检查：导入、五个页面、/api/stream_health、已保存大单。

给 windows/window-update.ps1 调用。不连 OPRA，不改方向、门槛或权重。
PRODUCTION_WEIGHT 保持 0.0。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE_PATHS = ("/", "/data", "/api/crypto", "/api/history/days", "/api/watchlist")
TAB_MARKERS = ("期权", "排行", "暗池", "AI")
IMPORTS = (
    "quant_lab.live_tape",
    "quant_lab.stream_health",
    "quant_lab.opra_live_stream",
    "quant_lab.live_nbbo",
)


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
    if "加密" not in text and "Crypto" not in text:
        return False, "home page missing crypto tab"
    return True, "smoke ok"


def watch(port: int, seconds: float, stale_s: float = 10.0, interval: float = 1.0) -> tuple[bool, str]:
    deadline = time.time() + max(0.0, float(seconds))
    last_now = None
    last_change = time.time()
    while time.time() < deadline:
        try:
            status, body, _ = fetch(port, "/api/stream_health", timeout=3.0)
        except Exception as exc:  # noqa: BLE001
            return False, f"stream_health stopped: {exc}"
        if status != 200:
            return False, f"stream_health status {status}"
        try:
            health = json.loads(body.decode("utf-8"))
        except Exception:
            return False, "stream_health not json"
        if not isinstance(health, dict):
            return False, "stream_health not object"
        if health.get("fatal") or health.get("ok") is False:
            return False, f"fatal: {health.get('fatal_reason') or health.get('error') or 'health fatal'}"
        now = health.get("now_ts")
        if now != last_now:
            last_now = now
            last_change = time.time()
        elif time.time() - last_change > float(stale_s):
            return False, f"stream_health stale >{stale_s:.0f}s"
        time.sleep(max(0.2, float(interval)))
    if last_now is None:
        return False, "stream_health never updated"
    return True, "watch ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_imp = sub.add_parser("imports")
    p_smoke = sub.add_parser("smoke")
    p_smoke.add_argument("--port", type=int, required=True)
    p_smoke.add_argument("--data-root", default="")
    p_watch = sub.add_parser("watch")
    p_watch.add_argument("--port", type=int, default=8765)
    p_watch.add_argument("--seconds", type=float, required=True)
    p_watch.add_argument("--stale", type=float, default=10.0)
    args = ap.parse_args()
    if args.cmd == "imports":
        ok, reason = check_imports()
    elif args.cmd == "smoke":
        ok, reason = smoke(args.port, args.data_root or None)
    else:
        ok, reason = watch(args.port, args.seconds, stale_s=args.stale)
    print(reason, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
