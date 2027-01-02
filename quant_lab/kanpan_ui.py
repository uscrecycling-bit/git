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

from quant_lab.kanpan_runtime import (
    data_root,
    health_dir,
    heartbeat_age_s,
    read_heartbeat,
    request_stop,
    snapshot_path,
    write_heartbeat,
)
from quant_lab.kanpan_store import connect, page_dark, page_options
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

_dnet_lock = threading.Lock()
_dnet_cache: dict[str, dict] = {}
_dnet_file_reads = 0
DARK_NET_MIN = 1_000_000.0


def reset_dark_daily_net_cache() -> None:
    global _dnet_file_reads
    with _dnet_lock:
        _dnet_cache.clear()
        _dnet_file_reads = 0


def _et_today() -> str:
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York")).date().isoformat()


def _last_weekdays(n: int, end: str | None = None) -> list[str]:
    from datetime import date, timedelta
    day = date.fromisoformat(end or _et_today())
    out: list[str] = []
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day.isoformat())
        day -= timedelta(days=1)
    out.reverse()
    return out


def _watchlist() -> list[str]:
    import live_window as lw
    return list(lw.current_watchlist())


def _empty_symbol_net(symbol: str) -> dict:
    return {"symbol": symbol, "buy": 0.0, "sell": 0.0, "mid": 0.0, "unk": 0.0,
            "net": 0.0, "n": 0, "unk_share": 0.0, "total": 0.0}


def _finish_symbol_net(item: dict) -> dict:
    total = float(item["buy"] + item["sell"] + item["mid"] + item["unk"])
    item["total"] = round(total, 2)
    item["net"] = round(float(item["buy"] - item["sell"]), 2)
    item["unk_share"] = round(item["unk"] / total, 4) if total else 0.0
    for key in ("buy", "sell", "mid", "unk"):
        item[key] = round(float(item[key]), 2)
    return item


def _add_front(item: dict, front: str, money: float) -> None:
    item["n"] += 1
    if front == "BUY":
        item["buy"] += money
    elif front == "SELL":
        item["sell"] += money
    elif front == "MID":
        item["mid"] += money
    else:
        item["unk"] += money


def _nets_from_dpim(day: str, watch: set[str]) -> dict[str, dict] | None:
    from quant_lab import dpim_store
    folder = Path(os.environ.get("SQRC_DPIM_STORE", "data/live_window/dpim_store"))
    if not dpim_store.db_path(folder, day).is_file():
        return None
    global _dnet_file_reads
    _dnet_file_reads += 1
    by = {sym: _empty_symbol_net(sym) for sym in watch}
    for row in dpim_store.aggregates(folder, day):
        sym = str(row.get("symbol") or "").upper()
        if sym not in by:
            continue
        item = by[sym]
        item["buy"] += float(row.get("BUY") or 0)
        item["sell"] += float(row.get("SELL") or 0)
        item["mid"] += float(row.get("MID") or 0)
        item["unk"] += float(row.get("?") or 0)
        item["n"] += int(row.get("n") or 0)
    return {sym: _finish_symbol_net(item) for sym, item in by.items()}


def _front_of_saved_print(row: dict, labels: dict) -> str:
    front = ((row.get("dpim") or {}).get("front") if isinstance(row.get("dpim"), dict) else None) or row.get("front")
    if front in ("BUY", "SELL", "MID", "?"):
        return front
    if labels:
        from quant_lab.dpim_labels import fallback_key, print_key
        hit = labels.get(print_key(row)) or labels.get(fallback_key(row))
        lab = (hit or {}).get("front")
        if lab in ("BUY", "SELL", "MID", "?"):
            return lab
    side = str(((row.get("dark") or {}) if isinstance(row.get("dark"), dict) else {}).get("dir") or row.get("dir") or "")
    if side == "buy":
        return "BUY"
    if side == "sell":
        return "SELL"
    return "?"


def _dark_sidecar_dir(source) -> Path:
    tape = getattr(source, "tape", None)
    if tape is not None and getattr(tape, "dark_dir", None):
        return Path(tape.dark_dir)
    return data_root(getattr(source, "root", None)) / "dark"


def _nets_from_dark_files(source, day: str, watch: set[str]) -> dict[str, dict] | None:
    from quant_lab.live_record_io import load_sidecar
    path = _dark_sidecar_dir(source) / f"{day}.jsonl"
    folder = path.parent
    has = path.is_file() or (folder / day).is_dir() or path.with_suffix(".jsonl.zst").is_file()
    if not has:
        return None
    global _dnet_file_reads
    _dnet_file_reads += 1
    try:
        rows = load_sidecar(path)
    except Exception:
        return None
    labels = {}
    try:
        from quant_lab.dpim_labels import label_index
        labels = label_index(Path(os.environ.get("SQRC_DPIM_LABELS", "data/live_window/dpim_labels")), day)
    except Exception:
        labels = {}
    by = {sym: _empty_symbol_net(sym) for sym in watch}
    for row in rows:
        money = float(row.get("money") or row.get("notional") or 0)
        if money < DARK_NET_MIN:
            continue
        sym = str(row.get("ticker") or row.get("symbol") or "").upper()
        if sym not in by:
            continue
        _add_front(by[sym], _front_of_saved_print(row, labels), money)
    return {sym: _finish_symbol_net(item) for sym, item in by.items()}


def _nets_from_compute_snapshot(source, day: str, watch: set[str]) -> dict[str, dict] | None:
    """Today only: reuse the compute snapshot already held by the UI. Never asks the collector."""
    src_day = str(getattr(source, "day", "") or "")[:10]
    if src_day and src_day != day:
        return None
    rows = []
    try:
        if hasattr(source, "state"):
            rows = list((source.state() or {}).get("dark") or [])
        elif hasattr(source, "dark"):
            rows = list(source.dark.all())
    except Exception:
        return None
    if not rows:
        return None
    by = {sym: _empty_symbol_net(sym) for sym in watch}
    used = False
    for row in rows:
        money = float(row.get("money") or 0)
        if money < DARK_NET_MIN:
            continue
        sym = str(row.get("ticker") or "").upper()
        if sym not in by:
            continue
        used = True
        _add_front(by[sym], _front_of_saved_print(row, {}), money)
    if not used:
        return None
    return {sym: _finish_symbol_net(item) for sym, item in by.items()}


def _day_nets(source, day: str, watch: list[str]) -> dict:
    allow = set(watch)
    got = _nets_from_dpim(day, allow)
    source_name = "dpim"
    if got is None:
        got = _nets_from_dark_files(source, day, allow)
        source_name = "dark"
    if got is None:
        got = _nets_from_compute_snapshot(source, day, allow)
        source_name = "snapshot"
    missing = got is None
    if got is None:
        got = {sym: _empty_symbol_net(sym) for sym in watch}
    symbols = [got[sym] for sym in watch if sym in got]
    unk = sum(x["unk"] for x in symbols)
    total = sum(x["total"] for x in symbols)
    return {
        "day": day,
        "missing": missing,
        "source": None if missing else source_name,
        "symbols": symbols,
        "unk_share": round(unk / total, 4) if total else 0.0,
        "net": round(sum(x["net"] for x in symbols), 2),
    }


def dark_daily_net_payload(source, days: int = 5) -> dict:
    """Last N weekdays of dark-pool BUY−SELL for the UI process.

    Reads saved dpim/dark files, or today's compute snapshot. Finished days stay
    cached. Does not open the collector, rebuild history, or take the live tape lock.
    """
    try:
        n = int(days)
    except (TypeError, ValueError):
        n = 5
    n = max(1, min(10, n))
    watch = _watchlist()
    today = _et_today()
    out = []
    for day in _last_weekdays(n, today):
        finished = day < today
        cache_key = day + "|" + ",".join(watch)
        if finished:
            with _dnet_lock:
                hit = _dnet_cache.get(cache_key)
            if hit is not None:
                out.append(dict(hit))
                continue
        row = _day_nets(source, day, watch)
        if finished:
            with _dnet_lock:
                _dnet_cache[cache_key] = dict(row)
        out.append(row)
    return {"days": n, "watchlist": watch, "today": today, "rows": out, "weight": 0.0,
            "note": "净额 = 买 − 卖；只算单笔 ≥100 万；中间价与 ? 不进净额。"}


def _row_by_id(rows: list[dict], number: int) -> dict | None:
    try:
        want = int(number)
    except (TypeError, ValueError):
        return None
    for item in rows:
        try:
            if int(item.get("id")) == want:
                return item
        except (TypeError, ValueError):
            continue
    return None


class _Book:
    def __init__(self):
        self.rows = []
        self.changed = 0

    def all(self):
        return list(self.rows)


def _connect_existing(day: str, root):
    import sqlite3
    from quant_lab.kanpan_store import store_path

    path = store_path(day, root)
    conn = sqlite3.connect(str(path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


class SnapshotSource:
    """Minimal source for the existing HTTP server."""

    def __init__(self, root: Path | None, day: str):
        self.root = root
        self.day = day
        self.opt_day = day
        self.split_snapshot = True
        self.bad_orders = {}
        self._snap = {"now": "", "options": [], "dark": [], "option_count": 0, "dark_count": 0}
        self._raw = b""
        self._mtime = 0.0
        self._ddl_ready = False
        self.orders = []
        self.options = _Book()
        self.dark = _Book()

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
            self.orders = list(doc.get("options") or [])
            self.options.rows = self.orders
            self.options.changed += 1
            self.dark.rows = list(doc.get("dark") or [])
            self.dark.changed += 1

    def state(self) -> dict:
        self.refresh()
        snap = dict(self._snap)
        snap.setdefault("day", self.day)
        snap.setdefault("option_day", self.day)
        snap.setdefault("now", "")
        snap.setdefault("live", True)
        snap.setdefault("top", [])
        snap.setdefault("index", 0)
        snap.setdefault("options", [])
        snap.setdefault("dark", [])
        snap.setdefault("option_total", [])
        snap.setdefault("dark_total", [])
        snap.setdefault("errors", [])
        snap.setdefault("lag", None)
        snap.setdefault("option_live", True)
        try:
            from quant_lab.kanpan_compute import _session_closed
            from datetime import datetime
            from zoneinfo import ZoneInfo
            calendar = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
            if _session_closed(str(snap.get("day") or self.day)[:10]) or _session_closed(calendar):
                snap["live"] = False
                snap["option_live"] = False
        except Exception:
            pass
        snap.setdefault("option_sync", "split")
        snap.setdefault("dark_sync", "split")
        snap.setdefault("option_ready", True)
        snap.setdefault("dark_ready", True)
        snap.setdefault("gex_walls", {})
        snap.setdefault("stale", False)
        snap.setdefault("option_fallback_day", "")
        snap.setdefault("dark_fallback_day", "")
        snap.setdefault("option_count", len(snap.get("options") or []))
        snap.setdefault("dark_count", len(snap.get("dark") or []))
        snap.setdefault("option_rows", snap.get("option_count") or 0)
        snap.setdefault("option_index_ok", True)
        if not isinstance(snap.get("feed_status"), str):
            snap["feed_status"] = ""
        snap.setdefault("dark_unusual_min", 10_000_000)
        return snap

    def active(self) -> bool:
        return True

    def stream_health(self, crypto=None) -> dict:
        self.refresh()
        snap = self._snap
        collector = read_heartbeat("collector", self.root) or {}
        compute = read_heartbeat("compute", self.root) or {}
        ui = read_heartbeat("ui", self.root) or {}
        ages = {role: heartbeat_age_s(role, self.root) for role in ("collector", "compute", "ui")}
        stale = [role for role, age in ages.items() if age is None or age > 8]
        errors = []
        for role, doc in (("collector", collector), ("compute", compute), ("ui", ui)):
            if doc.get("error"):
                errors.append(f"{role}: {doc.get('error')}")
        if snap.get("errors"):
            errors.extend(str(item) for item in snap.get("errors") or [])
        crash = health_dir(self.root) / "collector-error.log"
        if "collector" in stale and crash.is_file():
            try:
                reason = crash.read_text(encoding="utf-8").strip().splitlines()[-1]
            except Exception:
                reason = "collector crashed"
            if reason:
                errors.append(f"collector: {reason[:180]}")
        rate_limited = bool(collector.get("rate_limited") or compute.get("rate_limited"))
        budget = os.environ.get("SQRC_RATE_BUDGET_PATH", "").strip()
        if budget:
            try:
                doc = json.loads(Path(budget).read_text(encoding="utf-8"))
                rate_limited = rate_limited or bool(doc.get("limited") or doc.get("rate_limited"))
            except Exception:
                pass
        option_age = collector.get("option_age_ms")
        dark_age = collector.get("dark_age_ms")
        try:
            from quant_lab.kanpan_compute import _session_closed
            session_live = not _session_closed(str(self.day or "")[:10])
        except Exception:
            session_live = "collector" not in stale
        for role, doc in (("collector", collector), ("compute", compute), ("ui", ui)):
            rss = doc.get("rss_mb")
            cap = doc.get("memory_cap_mb")
            # A missing or zero reading is unknown. It is not treated as healthy or as a breach.
            if isinstance(rss, (int, float)) and rss > 0 and isinstance(cap, (int, float)) and rss > cap:
                errors.append(f"{role}: rss {rss} MB over {cap} MB")
        ok = not stale and not errors
        return {
            "ok": ok,
            "page_age_s": None if ages["ui"] is None else round(ages["ui"], 1),
            "page_error": "; ".join(errors),
            "bad_orders": 0,
            "option_live": bool(session_live and "collector" not in stale),
            "opt_day": self.day,
            "option_day": self.day,
            "option_rows": int(snap.get("option_count") or 0),
            "option_count": int(snap.get("option_count") or 0),
            "option_index_ok": bool(snap.get("option_index_ok", True)),
            "production_weight": PRODUCTION_WEIGHT,
            "rate_limited": rate_limited,
            "heartbeats": {"collector": collector, "compute": compute, "ui": ui},
            "heartbeat_age_s": ages,
            "stale_roles": stale,
            "streams": {
                "opra_trades": {"age_ms": option_age, "last_error": collector.get("option_error") or ""},
                "dark": {"age_ms": dark_age, "last_error": collector.get("dark_error") or ""},
            },
            "alpaca_tier": {"free_tier": True},
            "store": compute.get("store") or snap.get("store") or "sqlite",
        }

    def window(self, kind: str, limit: int = 300, symbol: str = "") -> list[dict]:
        try:
            conn = connect(self.day, self.root) if not self._ddl_ready else _connect_existing(self.day, self.root)
            self._ddl_ready = True
        except Exception:
            return list(self._snap.get("dark" if kind == "dark" else "options") or [])
        try:
            if kind == "dark":
                return page_dark(conn, limit=limit, symbol=symbol)
            return page_options(conn, limit=limit, symbol=symbol)
        except Exception:
            return list(self._snap.get("dark" if kind == "dark" else "options") or [])
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def card(self, number: int) -> dict:
        self.refresh()
        rows = list(self._snap.get("options") or [])
        row = _row_by_id(rows, number)
        if not row:
            return {"error": "这张单已经更新，请再点一次。"}
        return {
            "id": row.get("id") or number,
            "ticker": row.get("ticker") or row.get("underlying"),
            "symbol": row.get("symbol"),
            "name": row.get("name") or row.get("structure") or "",
            "multi": bool(row.get("multi")),
            "side": row.get("side") or "unk",
            "direction": row.get("direction") or "?",
            "price": row.get("price"),
            "size": row.get("size"),
            "money": row.get("premium") or row.get("money"),
            "legs": row.get("legs") or [{"symbol": row.get("symbol"), "price": row.get("price"), "size": row.get("size")}],
            "flow": row.get("flow") or {"badge": row.get("direction") or "?"},
        }

    def dark_ticket(self, number: int) -> str:
        self.refresh()
        rows = list(self._snap.get("dark") or [])
        row = _row_by_id(rows, number)
        if not row:
            return "这一笔已经更新，请再点一次。"
        badge = (row.get("dark") or {}).get("badge") or row.get("direction") or "?"
        money = float(row.get("money") or 0)
        return (
            f"{row.get('ticker') or row.get('symbol')} 场外大单 ${money / 1e6:,.2f}M\n"
            f"{row.get('size')} 股 @{row.get('price')}\n"
            f"方向 {badge}"
        )


def run_ui(day: str, port: int = 8765, root: str = "", stop_file: str = "") -> None:
    data = Path(root) if root else None
    if data is not None:
        os.environ["SQRC_KANPAN_DATA"] = str(data)
    import live_window as lw

    source = SnapshotSource(data, day)
    source.refresh()
    # History JSON is built in a child process so the page thread is not held by that work.
    os.environ["SQRC_HISTORY_FILL_PROCESS"] = "1"

    def _prewarm_history():
        try:
            import live_window as lw
            days = [item for item in lw.list_history_days(source) if item and item != day]
            source.refresh()
            fallback = lw._display_history_day(source)
            if fallback:
                lw.kick_history_fill(source, fallback)
            for item in days[:3]:
                if item != fallback:
                    lw.kick_history_fill(source, item)
        except Exception:
            pass

    threading.Thread(target=_prewarm_history, name="kanpan-history-prewarm", daemon=True).start()
    # /data goes through the same payload builder as the monolith, so the page
    # keys stay the same. The snapshot is the source; Tape is not rebuilt here.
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
                request_stop(data)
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
    parser.add_argument("--kanpan-role", default="ui")
    parser.add_argument("--kanpan-app", default="")
    args = parser.parse_args(argv)
    from quant_lab.kanpan_runtime import watch_parent
    watch_parent()
    run_ui(args.day, args.port, args.root, args.stop_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
