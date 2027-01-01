"""UI process: page and APIs on port 8765.

Reads the compute snapshot only. Does not open Alpaca, does not keep the
day's raw ticks, and does not classify direction.
Observation only. PRODUCTION_WEIGHT stays 0.0.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.kanpan_runtime import snapshot_path, write_heartbeat
from quant_lab.kanpan_store import connect, page_dark, page_options
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0


class SnapshotSource:
    """Minimal source for the existing HTTP server."""

    def __init__(self, root: Path | None, day: str):
        self.root = root
        self.day = day
        self.opt_day = day
        self.bad_orders = {}
        self._snap = {"now": "", "options": [], "dark": [], "option_count": 0, "dark_count": 0}
        self._raw = b""
        self._mtime = 0.0

    def refresh(self) -> None:
        path = snapshot_path(self.root)
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return
        if mtime == self._mtime and self._raw:
            return
        try:
            raw = path.read_bytes()
            doc = json.loads(raw.decode("utf-8"))
        except Exception:
            return
        if isinstance(doc, dict):
            self._snap = doc
            self._raw = raw
            self._mtime = mtime

    def state(self) -> dict:
        self.refresh()
        return dict(self._snap)

    def active(self) -> bool:
        return True

    def stream_health(self, crypto=None) -> dict:
        self.refresh()
        snap = self._snap
        age = None
        try:
            age = max(0.0, time.time() - snapshot_path(self.root).stat().st_mtime)
        except OSError:
            age = None
        return {
            "ok": True,
            "page_age_s": 0.0 if age is None else round(age, 1),
            "page_error": "",
            "bad_orders": 0,
            "option_live": True,
            "opt_day": self.day,
            "option_day": self.day,
            "option_rows": int(snap.get("option_count") or 0),
            "option_count": int(snap.get("option_count") or 0),
            "option_index_ok": True,
            "production_weight": PRODUCTION_WEIGHT,
            "rate_limited": False,
            "streams": {"opra_trades": {"age_ms": 0, "last_error": ""}},
            "alpaca_tier": {"free_tier": True},
        }

    def window(self, kind: str, limit: int = 300, symbol: str = "") -> list[dict]:
        conn = connect(self.day, self.root)
        try:
            if kind == "dark":
                return page_dark(conn, limit=limit, symbol=symbol)
            return page_options(conn, limit=limit, symbol=symbol)
        finally:
            conn.close()


def run_ui(day: str, port: int = 8765, root: str = "", stop_file: str = "") -> None:
    data = Path(root) if root else None
    if data is not None:
        os.environ["SQRC_KANPAN_DATA"] = str(data)
    import live_window as lw

    source = SnapshotSource(data, day)
    source.refresh()
    # Serve the compute snapshot directly so /data does not rebuild from Tape.
    original = lw.live_state_bytes

    def snapshot_bytes(_source):
        source.refresh()
        if source._raw:
            # The Windows update check treats a missing /data version as "window not running".
            try:
                doc = json.loads(source._raw.decode("utf-8"))
            except Exception:
                return source._raw
            if isinstance(doc, dict) and not doc.get("version"):
                doc["version"] = lw.page_version()
                return json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()
            return source._raw
        return original(_source)

    lw.live_state_bytes = snapshot_bytes
    lw.kick_market_refresh = lambda: None
    server = lw.server(source, int(port))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    stop = Path(stop_file) if stop_file else None
    try:
        while True:
            if stop is not None and stop.exists():
                break
            if lw._HALT.is_set():
                break
            source.refresh()
            write_heartbeat(
                "ui",
                {"day": day, "port": server.server_port, "option_count": source._snap.get("option_count")},
                data,
            )
            time.sleep(0.5)
    finally:
        try:
            server.shutdown()
            server.server_close()
        except Exception:
            pass
        lw.stop_data_publisher()


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--day", required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--root", default="")
    parser.add_argument("--stop-file", default="")
    args = parser.parse_args(argv)
    run_ui(args.day, args.port, args.root, args.stop_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
