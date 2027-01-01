"""Persistent background worker subprocess for /api/state flow assembly and JSON serialization.

Moves `flow_view`, `tide_bundle`, `top_flows`, `dark_flow`, and multi-MB `json.dumps`
off the main `live_window.py` process GIL so live OPRA ingestion and `/api/stream_health`
never stall behind UI snapshot rebuilds.

Incremental delta protocol (stdin/stdout, 4-byte big-endian length + 1-byte kind):
  In:  R = msgpack request containing only newly changed/added slim options + order_ids + metadata
  Out: O = ready
       S = serialized UTF-8 JSON bytes ready for atomic `/data` & `/api/state` publication
       E = error class name

Security & lifecycle:
- Strips all `APCA_*` keys from subprocess environment; never reads secrets or touches network.
- Exits immediately when parent closes stdin (`os._exit(0)`), leaving no orphan process.
- Uses `CREATE_NO_WINDOW` on Windows.
- Disabled cleanly via `LIVE_WINDOW_SNAPSHOT_PROC=0` (falls back to in-process builder).
- Observation only; PRODUCTION_WEIGHT = 0.0.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import threading
import time

from quant_lab.dpim_resolve import attach_dpim as dpim_attach
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

HEAD = struct.Struct(">IB")
START_TIMEOUT_S = 30.0
BUILD_TIMEOUT_S = 8.0  # 超过就当卡死：关掉重开，这一次由主进程自己算
RETRY_AFTER_S = 30.0  # 连续失败后先歇一会儿，免得反复开进程


def snapshot_proc_enabled() -> bool:
    raw = os.environ.get("LIVE_WINDOW_SNAPSHOT_PROC", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _write_msg(stream, kind: bytes, body: bytes = b"") -> None:
    stream.write(HEAD.pack(len(body), kind[0]) + body)
    stream.flush()


def _exact(stream, n: int) -> bytes:
    out = b""
    while len(out) < n:
        part = stream.read(n - len(out))
        if not part:
            raise EOFError
        out += part
    return out


def _read_msg(stream) -> tuple[bytes, bytes]:
    size, kind = HEAD.unpack(_exact(stream, HEAD.size))
    return bytes([kind]), _exact(stream, size) if size else b""


class SnapshotWorkerClient:
    """Thread-safe parent client for the persistent snapshot serializer subprocess."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self.synced_source_id: int | None = None
        self.synced_revs: dict[int, int] = {}
        self.synced_dark_key: tuple | None = None
        self._failures = 0
        self._retry_at = 0.0

    @staticmethod
    def _read_with_timeout(proc, timeout: float) -> tuple[bytes, bytes]:
        """管道读取没有超时；到点就结束子进程，读取随之返回 EOFError。"""
        timer = threading.Timer(timeout, proc.kill)
        timer.daemon = True
        timer.start()
        try:
            return _read_msg(proc.stdout)
        finally:
            timer.cancel()

    def _start_unlocked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if time.monotonic() < self._retry_at:
            raise RuntimeError("snapshot_worker_cooling_down")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
        for name in list(env):
            if name.startswith("APCA_"):
                env.pop(name)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            [sys.executable, "-m", "quant_lab.snapshot_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            cwd=root,
            creationflags=flags,
        )
        try:
            kind, body = self._read_with_timeout(proc, START_TIMEOUT_S)
        except Exception:
            proc.kill()
            proc.wait(timeout=5.0)
            self._note_failure()
            raise
        if kind != b"O":
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass
            raise RuntimeError(f"snapshot_worker_start_failed:{body.decode('utf-8', 'replace')[:60]}")
        self._proc = proc
        self.synced_source_id = None
        self.synced_revs.clear()
        self.synced_dark_key = None

    def _note_failure(self) -> None:
        self._failures += 1
        if self._failures >= 2:
            self._retry_at = time.monotonic() + RETRY_AFTER_S

    def build_bytes(self, req: dict) -> bytes:
        import msgpack

        packed = msgpack.packb(req, use_bin_type=True)
        with self._lock:
            self._start_unlocked()
            assert self._proc is not None
            proc = self._proc
            timer = threading.Timer(BUILD_TIMEOUT_S, proc.kill)  # 写和读都可能卡住
            timer.daemon = True
            timer.start()
            try:
                _write_msg(proc.stdin, b"R", packed)
                kind, body = _read_msg(proc.stdout)
            except Exception:
                self._close_unlocked()
                self._note_failure()
                raise
            finally:
                timer.cancel()
            if kind == b"S":
                self._failures = 0
                return body
            raise RuntimeError(f"snapshot_worker_error:{body.decode('utf-8', 'replace')[:80]}")

    def _close_unlocked(self) -> None:
        proc = self._proc
        self._proc = None
        self.synced_source_id = None
        self.synced_revs.clear()
        self.synced_dark_key = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()


def _worker_main() -> int:
    import msgpack
    from quant_lab import live_flow_view as fv
    from quant_lab.live_monitor import (
        crypto_large_order_threshold,
        dark_pool_unusual_threshold,
        option_large_order_threshold,
        option_unusual_threshold,
    )

    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    _write_msg(stdout, b"O")

    options_by_id: dict[int, dict] = {}
    options_json_by_id: dict[int, str] = {}
    cached_dark_rows: list[dict] = []
    cached_dark_total: list[dict] = []
    cached_dark_summary: list[dict] = []
    cached_dark_history: list = []
    cached_flow_key: tuple | None = None
    cached_flow_val: dict | None = None
    cached_opt_total_key: tuple | None = None
    cached_opt_total_val: list[dict] = []
    cached_static_meta: dict = {}
    cached_dark_flow_key: tuple | None = None
    cached_dark_flow_val: dict | None = None
    cached_dark_views_key: tuple | None = None
    cached_dark_views: tuple[list[dict], list[dict]] = ([], [])

    from collections import defaultdict
    from quant_lab.live_tape import top_contracts

    def _compute_option_total(rows: list[dict]) -> list[dict]:
        out: dict[str, dict] = {}
        by_tk: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            tk = r.get("ticker") or ""
            b = out.setdefault(tk, {"ticker": tk, "n": 0, "money": 0.0, "bull": 0.0, "bear": 0.0, "pin": 0.0, "unk": 0.0, "mid": 0.0, "combo": 0.0, "ultra": 0})
            b["n"] += 1
            b["money"] += float(r.get("money") or 0.0)
            side = r.get("side")
            if side in ("bull", "bear", "pin", "mid", "unk", "combo"):
                b[side] += float(r.get("money") or 0.0)
            else:
                b["unk"] += float(r.get("money") or 0.0)
            b["ultra"] += int(r.get("ultra") or 0)
            by_tk[tk].append(r)
        for b in out.values():
            b["top_contracts"] = top_contracts(by_tk[b["ticker"]])
        return sorted(out.values(), key=lambda b: -b["money"])

    _SENTINEL = "__KP7_OPTIONS_JSON_PLACEHOLDER__"
    _SENTINEL_JSON = json.dumps(_SENTINEL)

    while True:
        try:
            kind, body = _read_msg(stdin)
        except EOFError:
            os._exit(0)
        except Exception:  # noqa: BLE001
            os._exit(0)
        if kind != b"R":
            continue
        try:
            req = msgpack.unpackb(body, raw=False, strict_map_key=False)
            if req.get("reset"):
                options_by_id.clear()
                options_json_by_id.clear()
                cached_flow_key = None
                cached_flow_val = None
                cached_opt_total_key = None
                cached_opt_total_val = []
                cached_static_meta = {}
                cached_dark_flow_key = None
                cached_dark_flow_val = None
                cached_dark_views_key = None

            if req.get("static_meta") is not None:
                cached_static_meta = dict(req["static_meta"])

            delta_opts = req.get("delta_options") or []
            for r in delta_opts:
                oid = r.get("id")
                if oid is None:
                    continue
                unusual = float(r.get("money") or 0) >= option_unusual_threshold(str(r.get("ticker") or ""))
                try:
                    flow = fv.flow_view(r)
                except Exception:  # noqa: BLE001 - 坏一张只影响一张
                    flow = {}
                full_row = r | {"flow": flow, "unusual": unusual}
                options_by_id[oid] = full_row
                options_json_by_id[oid] = json.dumps(full_row, ensure_ascii=False, separators=(",", ":"))

            order_ids = req.get("order_ids") or []
            if len(options_by_id) > len(order_ids) + 512:
                live_set = set(order_ids)
                for stale in [k for k in options_by_id if k not in live_set]:
                    options_by_id.pop(stale, None)
                    options_json_by_id.pop(stale, None)

            watchlist = list(req.get("watchlist") or [])
            allow = {str(s).upper() for s in watchlist}

            filtered_options: list[dict] = []
            filtered_option_jsons: list[str] = []
            for oid in order_ids:
                row = options_by_id.get(oid)
                if row is not None and str(row.get("ticker") or "").upper() in allow:
                    filtered_options.append(row)
                    filtered_option_jsons.append(options_json_by_id[oid])

            dark_changed = bool(req.get("dark_changed"))
            if dark_changed:
                cached_dark_rows = list(req.get("dark") or [])
                cached_dark_total = list(req.get("dark_total") or [])
                cached_dark_summary = list(req.get("dark_summary") or [])
                cached_dark_history = list(req.get("dark_history") or [])
                cached_dark_views_key = None
                cached_dark_flow_key = None

            wl_key = tuple(watchlist)
            dark_sig = (req.get("dark_sig"), wl_key)
            from pathlib import Path
            from quant_lab.dpim_labels import label_mtime, resolve_label_day
            meta = req.get("meta") or {}
            label_folder = Path(os.environ.get("SQRC_DPIM_LABELS", "data/live_window/dpim_labels"))
            label_day = resolve_label_day(req.get("day") or meta.get("day") or req.get("option_day"), cached_dark_rows)
            views_sig = (dark_sig, label_day, label_mtime(label_folder, label_day))
            if cached_dark_views_key == views_sig:
                dark_out, dark_total_out = cached_dark_views
            else:
                dark_out = []
                for r in cached_dark_rows:
                    if str(r.get("ticker") or "").upper() not in allow:
                        continue
                    from quant_lab.dpim_resolve import shadow_enabled
                    shadow = shadow_enabled()
                    if not fv.dark_big_enough(r):
                        continue
                    view = fv.dark_view(r)
                    side = {"buy": "bull", "sell": "bear"}.get(view.get("dir"), "unk")
                    packed = r | {"dark": view, "side": side}
                    packed["sequence_complete"] = packed.get("prev") is not None and packed.get("prev_ns") is not None
                    dpim_attach(packed)
                    if (packed.get("dpim") or {}).get("excluded"):
                        packed.setdefault("dpim", {})["front"] = "?"
                        packed["dpim"]["reason"] = packed["dpim"].get("reason") or "cancel_correct"
                    dark_out.append(packed)
                try:
                    from quant_lab.dpim_labels import label_index, overlay_after_close
                    labels = label_index(label_folder, label_day) if label_day else {}
                    for packed in dark_out:
                        overlay_after_close(packed, labels)
                except Exception:  # noqa: BLE001
                    pass
                dt_filtered = [b for b in cached_dark_total if str((b or {}).get("ticker") or "").upper() in allow]
                full_summary = [r for r in cached_dark_summary if str((r or {}).get("ticker") or "").upper() in allow]
                dark_total_out = fv.dark_display_totals(full_summary, dt_filtered)
                cached_dark_views = (dark_out, dark_total_out)
                cached_dark_views_key = views_sig

            opt_tot_sig = (req.get("options_sig"), wl_key)
            if cached_opt_total_key == opt_tot_sig:
                opt_total = cached_opt_total_val
            else:
                opt_total = _compute_option_total(filtered_options)
                cached_opt_total_key = opt_tot_sig
                cached_opt_total_val = opt_total

            day = req.get("option_day")
            flow_sig = (req.get("options_sig"), wl_key, req.get("dark_sig"), day)
            if cached_flow_key == flow_sig and cached_flow_val is not None:
                flow_out = dict(cached_flow_val)
                flow_out["history"] = cached_static_meta.get("flow_history") or []
                flow_out["oi_change"] = cached_static_meta.get("oi_change") or {"prior_day": None, "today": None, "rows": []}
            else:
                flow_orders = []
                for r in filtered_options:
                    tk = str(r.get("ticker") or "").upper()
                    money = float(r.get("money") or 0)
                    if "/" in tk:
                        if money < crypto_large_order_threshold(tk):
                            continue
                    elif money < option_large_order_threshold(tk):
                        continue
                    flow_orders.append(r)
                tops = fv.top_flows(flow_orders)
                flow_out = {
                    "tide": fv.tide_bundle(flow_orders),
                    "history": cached_static_meta.get("flow_history") or [],
                    "top_inflow": tops["inflow"],
                    "top_outflow": tops["outflow"],
                    "dark_top": fv.dark_top(dark_total_out),
                    "day": day,
                    "oi_change": cached_static_meta.get("oi_change") or {"prior_day": None, "today": None, "rows": []},
                }
                cached_flow_key = flow_sig
                cached_flow_val = flow_out

            if cached_dark_flow_key == dark_sig and cached_dark_flow_val is not None:
                dark_flow_out = dict(cached_dark_flow_val)
                dark_flow_out["history"] = cached_dark_history
            else:
                dark_rows_wl = [r for r in cached_dark_rows if str(r.get("ticker") or "").upper() in allow]
                dark_flow_out = {
                    "tide": fv.dark_tide_bundle(dark_rows_wl),
                    "history": cached_dark_history,
                    "totals": fv.dark_daily_totals(dark_rows_wl),
                }
                cached_dark_flow_key = dark_sig
                cached_dark_flow_val = dark_flow_out

            payload = dict(cached_static_meta.get("base_meta") or {})
            payload.update(req.get("meta") or {})
            payload.update({
                "options": _SENTINEL,
                "dark": dark_out,
                "option_total": opt_total,
                "dark_total": dark_total_out,
                "dark_unusual_min": dark_pool_unusual_threshold(),
                "dpim_shadow": __import__("quant_lab.dpim_resolve", fromlist=["shadow_enabled"]).shadow_enabled(),
                "watchlist": watchlist,
                "flow": flow_out,
                "dark_flow": dark_flow_out,
            })
            wrapper_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            options_array_json = "[" + ",".join(filtered_option_jsons) + "]"
            encoded = wrapper_json.replace(_SENTINEL_JSON, options_array_json, 1).encode("utf-8")
            _write_msg(stdout, b"S", encoded)
        except Exception as exc:  # noqa: BLE001
            try:
                _write_msg(stdout, b"E", type(exc).__name__.encode("utf-8"))
            except OSError:
                os._exit(0)


if __name__ == "__main__":
    sys.exit(_worker_main())
