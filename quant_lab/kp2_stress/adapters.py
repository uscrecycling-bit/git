"""Cross-platform pluggable target adapters for KP2 stress benchmarks (current_main, kp1, calibration_clean).

Review-hardened guarantees (Issue #408 + PR #410 review):
1. `--target kp1` launches the REAL `--kp1-cmd` subprocess in ALL tests including T5 & T6
   using PR #411's exact CLI (`--root <dir> --feed stdin --ready-file <path>`) and stdin JSONL
   schema (`{"kind": "quote"|"trade", ...}`). NEVER substitutes `CalibrationCleanAdapter`.
2. Write latency on ALL adapters is measured from send time until that exact JSON line is
   readable in `<root>/ocim01/<day>/*.jsonl` via `FileVisibilityWatcher`, with bounded drain
   timeouts before reconciliation.
3. T5 genuinely kills a separate UI reader subprocess and compares recording speed before vs
   after UI kill (while `current_main`'s coupled process dies with the UI).
4. T6 confirms real lines are readable on disk BEFORE hard-killing the recorder, injects a
   strictly NO-NEWLINE truncated JSON tail, restarts the real recorder, measures recovery
   latency until `--ready-file` appears, and verifies zero flushed-row or Phase-2 loss.
5. Full Windows compatibility: `kill_process_hard()` uses `signal.SIGKILL` on POSIX and
   `proc.kill()` (`TerminateProcess`) on Windows; zero hard POSIX-only imports.
"""
from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import types
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from quant_lab.kp2_stress.synthetic import SyntheticQuote, SyntheticTrade, SyntheticStreamGenerator, current_et_session_anchor
from quant_lab.kp2_stress.verifier import (
    FileVisibilityWatcher,
    list_hourly_ocim01_files,
    read_process_rss_bytes,
    verify_zero_loss,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT

assert PRODUCTION_WEIGHT == 0.0

NY = ZoneInfo("America/New_York")


def kill_process_hard(proc: subprocess.Popen) -> None:
    """Cross-platform immediate process termination (SIGKILL on POSIX, TerminateProcess on Windows)."""
    if proc.poll() is not None:
        return
    if hasattr(signal, "SIGKILL"):
        try:
            os.kill(proc.pid, signal.SIGKILL)
            return
        except ProcessLookupError:
            return
    try:
        proc.kill()
    except OSError:
        pass


def _ensure_stdlib_event_key_shim() -> None:
    """Allow `quant_lab.ocim_v3.recording.make_event_key` to run when pandas is absent."""
    if "quant_lab.option_sides" in sys.modules:
        return
    if importlib.util.find_spec("pandas") is not None:
        return
    shim = types.ModuleType("quant_lab.option_sides")

    def event_key(
        symbol: str,
        ns: int,
        price: float,
        size: float,
        *,
        exchange: str | None = None,
        source: str | None = None,
        sequence: str | int | None = None,
        occurrence: int = 0,
        trade_id: str | None = None,
    ) -> str:
        if trade_id not in (None, ""):
            return f"id|{source or ''}|{symbol}|{trade_id}"
        return (
            f"{symbol}|{int(ns)}|{float(price):g}|{int(size)}|"
            f"{exchange or ''}|{source or ''}|{'' if sequence is None else sequence}|{int(occurrence)}"
        )

    shim.event_key = event_key  # type: ignore[attr-defined]
    sys.modules["quant_lab.option_sides"] = shim


def _infer_side(right: str, price: float, bid: float | None, ask: float | None) -> str:
    if bid is None or ask is None or bid <= 0 or ask <= 0 or ask < bid:
        return "?"
    r = right.upper()
    if price >= ask:
        return "BULL" if r == "C" else "BEAR"
    if price <= bid:
        return "BEAR" if r == "C" else "BULL"
    return "?"


def _hour_str(exec_ns: int) -> str:
    dt = datetime.fromtimestamp(int(exec_ns) // 1_000_000_000, tz=timezone.utc).astimezone(NY)
    return f"{dt.hour:02d}"


def _isolate_truncated_tails(ocim01_dir: Path, day: str) -> int:
    """Isolate any trailing incomplete (no-newline or invalid JSON) tail to `.jsonl.bad`."""
    day_dir = ocim01_dir / str(day)[:10]
    if not day_dir.is_dir():
        return 0
    isolated = 0
    for p in sorted(day_dir.glob("*.jsonl")):
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        if not raw.endswith(b"\n"):
            last_nl = raw.rfind(b"\n")
            good = raw[: last_nl + 1] if last_nl >= 0 else b""
            bad = raw[last_nl + 1 :] if last_nl >= 0 else raw
            bad_path = p.with_name(p.name + ".bad")
            with bad_path.open("ab") as bfh:
                bfh.write(bad + b"\n")
            tmp = p.with_name(p.name + ".rec.tmp")
            tmp.write_bytes(good)
            os.replace(tmp, p)
            isolated += 1
    return isolated


class BaseRecorderAdapter:
    """Common interface for KP2 benchmark targets."""

    name: str = "base"
    coupled_ui_and_recorder: bool = False
    calibration_only: bool = False

    def __init__(self, root_dir: Path, day: str) -> None:
        self.root_dir = Path(root_dir)
        self.ocim01_dir = self.root_dir / "ocim01"
        self.ocim01_dir.mkdir(parents=True, exist_ok=True)
        self.day = str(day)[:10]
        self._send_ts_ns: dict[str, int] = {}
        self._watcher = FileVisibilityWatcher(self.ocim01_dir, self.day)

    def ingest_quote(self, q: SyntheticQuote) -> None:
        raise NotImplementedError

    def ingest_trade(self, t: SyntheticTrade) -> None:
        raise NotImplementedError

    def flush(self) -> None:
        raise NotImplementedError

    def drain_and_latencies(
        self,
        expected_keys: Iterable[str],
        *,
        timeout_s: float = 15.0,
    ) -> tuple[list[float], bool]:
        """Flush, wait (with timeout) until all `expected_keys` are readable on disk, and return latencies (ms)."""
        self.flush()
        ok, _missing = self._watcher.wait_until_readable(expected_keys, timeout_s=timeout_s)
        vis = self._watcher.visible_ts_map()
        lats: list[float] = []
        for k in expected_keys:
            s_ns = self._send_ts_ns.get(k)
            v_ns = vis.get(k)
            if s_ns is not None and v_ns is not None:
                lats.append(max(0.0, (v_ns - s_ns) / 1_000_000.0))
        return lats, (not ok)

    def ui_overhead_tick(self) -> float:
        return 0.0

    def memory_bytes(self) -> int:
        return read_process_rss_bytes()

    def close(self) -> None:
        self.flush()
        self._watcher.stop()


class _TapeDirStub:
    def __init__(self, ocim01_dir: Path, day: str) -> None:
        self.ocim01_dir = str(ocim01_dir)
        self.opt_day = str(day)[:10]


class CurrentMainAdapter(BaseRecorderAdapter):
    """Benchmark adapter for current `main` live window recording stack (`1c6b145a`)."""

    name = "current_main"
    coupled_ui_and_recorder = True
    calibration_only = False

    def __init__(
        self,
        root_dir: Path,
        day: str,
        *,
        persist_interval_s: float = 2.0,
        max_pending_before_flush: int = 0,
    ) -> None:
        super().__init__(root_dir, day)
        _ensure_stdlib_event_key_shim()
        from quant_lab import live_nbbo as nbbo
        from quant_lab.live_record_io import append_day_records
        from quant_lab.ocim_v3.disk_book import DiskOcimBook
        from quant_lab.ocim_v3.recording import build_record

        self._append_day_records = append_day_records
        self._build_record = build_record
        self.qbook = nbbo.CausalQuoteBook()
        self.book = DiskOcimBook(_TapeDirStub(self.ocim01_dir, self.day))
        self.persist_interval_s = float(persist_interval_s)
        self.max_pending_before_flush = int(max_pending_before_flush)
        self._last_flush = time.perf_counter()
        self._pending_count = 0

    def ingest_quote(self, q: SyntheticQuote) -> None:
        self.qbook.ingest(q.symbol, q.as_nbbo_dict(), recorded_ns=q.received_at)

    def ingest_trade(self, t: SyntheticTrade) -> None:
        self._send_ts_ns[t.event_key] = time.perf_counter_ns()
        q = self.qbook.lookup(t.symbol, t.execution_ts)
        bid = ask = q_ns = None
        if q is not None:
            bid, ask, q_ns = q[0], q[1], q[2]
        live = bool(bid is not None and ask is not None and q_ns is not None and int(q_ns) <= int(t.execution_ts))
        rec = self._build_record(
            source="kp2_synth",
            symbol=t.symbol,
            price=t.price,
            size=t.size,
            execution_ts=t.execution_ts,
            received_at=t.received_at,
            condition=t.condition,
            exchange=t.exchange,
            trade_id=t.trade_id,
            bid=bid,
            ask=ask,
            quote_ts=q_ns,
            trade_received_at=t.received_at,
            underlying=t.underlying,
        )
        rec["event_key"] = t.event_key
        rec["quote_source"] = "ws" if live else "none"
        right = "C" if "C" in t.symbol[len(t.underlying):] else "P"
        rec["side"] = _infer_side(right, t.price, bid, ask) if live else "?"
        self.book.upsert(rec)
        self._pending_count += 1

        now = time.perf_counter()
        should_flush = (now - self._last_flush) >= self.persist_interval_s
        if self.max_pending_before_flush > 0 and self._pending_count >= self.max_pending_before_flush:
            should_flush = True
        if should_flush:
            self.flush()

    def flush(self) -> None:
        rows = self.book.take_pending()
        if not rows:
            self._pending_count = 0
            self._last_flush = time.perf_counter()
            return
        self._append_day_records(self.ocim01_dir, self.day, rows)
        self.book.index_pending(rows)
        self._watcher.poll_once()
        self._pending_count = 0
        self._last_flush = time.perf_counter()

    def ui_overhead_tick(self) -> float:
        t0 = time.perf_counter()
        large = self.book.large_records()
        _ = sum(float(r.get("premium") or 0.0) for r in large)
        return (time.perf_counter() - t0) * 1000.0


class CalibrationCleanAdapter(BaseRecorderAdapter):
    """Test-only O(1) bounded-memory append-only fixture for calibrating KP2 pass/fail logic.

    Explicitly NOT Grok's KP1 implementation (`calibration_only = True`).
    """

    name = "calibration_clean"
    coupled_ui_and_recorder = False
    calibration_only = True

    def __init__(
        self,
        root_dir: Path,
        day: str,
        *,
        max_quote_symbols: int = 1000,
        flush_batch_size: int = 32,
        flush_interval_s: float = 0.004,
        fsync_every_batches: int = 0,
    ) -> None:
        super().__init__(root_dir, day)
        self.max_quote_symbols = int(max_quote_symbols)
        self.flush_batch_size = max(1, int(flush_batch_size))
        self.flush_interval_s = float(flush_interval_s)
        self.fsync_every_batches = int(fsync_every_batches)
        self._quotes: OrderedDict[str, tuple[float, float, int, int]] = OrderedDict()
        self._buf_by_hour: dict[str, list[str]] = {}
        self._pending_count = 0
        self._handles: dict[str, Any] = {}
        self._last_flush = time.perf_counter()
        self._batch_num = 0
        (self.ocim01_dir / self.day).mkdir(parents=True, exist_ok=True)
        _isolate_truncated_tails(self.ocim01_dir, self.day)

    def ingest_quote(self, q: SyntheticQuote) -> None:
        self._quotes[q.symbol] = (q.bid, q.ask, q.quote_ts, q.received_at)
        self._quotes.move_to_end(q.symbol)
        if len(self._quotes) > self.max_quote_symbols:
            self._quotes.popitem(last=False)

    def ingest_trade(self, t: SyntheticTrade) -> None:
        self._send_ts_ns[t.event_key] = time.perf_counter_ns()
        q = self._quotes.get(t.symbol)
        bid = ask = q_ns = q_rx = None
        if q is not None and q[2] <= t.execution_ts:
            bid, ask, q_ns, q_rx = q
        right = "C" if "C" in t.symbol[len(t.underlying):] else "P"
        side = _infer_side(right, t.price, bid, ask)
        row = {
            "event_key": t.event_key,
            "trade_id": t.trade_id,
            "symbol": t.symbol,
            "underlying": t.underlying,
            "execution_ts": t.execution_ts,
            "received_at": t.received_at,
            "price": t.price,
            "size": t.size,
            "premium": t.premium,
            "condition": t.condition,
            "exchange": t.exchange,
            "bid": bid,
            "ask": ask,
            "quote_ts": q_ns,
            "quote_received_at": q_rx,
            "quote_source": "opra_ws" if bid is not None else "none",
            "side": side,
        }
        hr = _hour_str(t.execution_ts)
        self._buf_by_hour.setdefault(hr, []).append(json.dumps(row, separators=(",", ":")) + "\n")
        self._pending_count += 1
        if self._pending_count >= self.flush_batch_size or (time.perf_counter() - self._last_flush) >= self.flush_interval_s:
            self.flush()

    def flush(self) -> None:
        if self._pending_count == 0:
            self._last_flush = time.perf_counter()
            return
        self._batch_num += 1
        do_fsync = self.fsync_every_batches > 0 and (self._batch_num % self.fsync_every_batches == 0)
        for hr, lines in self._buf_by_hour.items():
            if not lines:
                continue
            fh = self._handles.get(hr)
            if fh is None:
                p = self.ocim01_dir / self.day / f"{hr}.jsonl"
                p.parent.mkdir(parents=True, exist_ok=True)
                fh = p.open("a", encoding="utf-8", buffering=65536)
                self._handles[hr] = fh
            fh.write("".join(lines))
            fh.flush()
            if do_fsync:
                os.fsync(fh.fileno())
            lines.clear()
        self._watcher.poll_once()
        self._pending_count = 0
        self._last_flush = time.perf_counter()

    def close(self) -> None:
        self.flush()
        for fh in self._handles.values():
            try:
                fh.flush()
                os.fsync(fh.fileno())
                fh.close()
            except OSError:
                pass
        self._handles.clear()
        self._watcher.stop()


def _wait_for_ready_file(proc: subprocess.Popen, ready_file: Path, timeout_s: float) -> float:
    t0 = time.perf_counter()
    deadline = t0 + float(timeout_s)
    while not ready_file.is_file():
        if proc.poll() is not None:
            stderr = ""
            if proc.stderr is not None:
                try:
                    stderr = proc.stderr.read()
                except Exception:
                    pass
            raise RuntimeError(f"Recorder process exited prematurely (rc={proc.returncode}): {stderr[:400]}")
        if time.perf_counter() >= deadline:
            kill_process_hard(proc)
            raise TimeoutError(f"Recorder did not write ready-file {ready_file} within {timeout_s}s")
        time.sleep(0.01)
    return round(time.perf_counter() - t0, 4)


class KP1SubprocessAdapter(BaseRecorderAdapter):
    """Black-box subprocess adapter matching PR #411 `scripts/kp1_recorder.py` CLI & NDJSON contract.

    Starts: `<cmd> --root <root_dir> --feed stdin --ready-file <ready_file>`
    Measures real write latency from stdin send until the JSON line is readable in
    `<root_dir>/ocim01/<day>/*.jsonl` via `FileVisibilityWatcher`.
    """

    name = "kp1"
    coupled_ui_and_recorder = False
    calibration_only = False

    def __init__(
        self,
        root_dir: Path,
        day: str,
        *,
        cmd: list[str],
        startup_timeout_s: float = 30.0,
        stdin_flush_every: int = 16,
    ) -> None:
        super().__init__(root_dir, day)
        if not cmd:
            raise ValueError("KP1SubprocessAdapter requires a non-empty --kp1-cmd")
        self.cmd = list(cmd)
        self.ready_file = self.root_dir / "_kp2_ready.json"
        self.stdin_flush_every = max(1, int(stdin_flush_every))
        self._since_stdin_flush = 0
        self._proc = subprocess.Popen(
            self.cmd + ["--root", str(self.root_dir), "--feed", "stdin", "--ready-file", str(self.ready_file)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=65536,
        )
        self.startup_s = _wait_for_ready_file(self._proc, self.ready_file, startup_timeout_s)
        self._watcher.start()

    def ingest_quote(self, q: SyntheticQuote) -> None:
        stdin = self._proc.stdin
        if stdin is None:
            return
        try:
            stdin.write(json.dumps(q.as_kp1_event(), separators=(",", ":")) + "\n")
        except (BrokenPipeError, OSError):
            pass

    def ingest_trade(self, t: SyntheticTrade) -> None:
        stdin = self._proc.stdin
        if stdin is None:
            return
        self._send_ts_ns[t.event_key] = time.perf_counter_ns()
        try:
            stdin.write(json.dumps(t.as_kp1_event(), separators=(",", ":")) + "\n")
            self._since_stdin_flush += 1
            if self._since_stdin_flush >= self.stdin_flush_every:
                stdin.flush()
                self._since_stdin_flush = 0
        except (BrokenPipeError, OSError):
            pass

    def flush(self) -> None:
        if self._proc.stdin is not None and not self._proc.stdin.closed and self._proc.poll() is None:
            try:
                self._proc.stdin.write("FLUSH\n")
                self._proc.stdin.flush()
                self._since_stdin_flush = 0
            except BrokenPipeError:
                pass

    def drain_and_latencies(
        self,
        expected_keys: Iterable[str],
        *,
        timeout_s: float = 15.0,
    ) -> tuple[list[float], bool]:
        self.flush()
        ok, _missing = self._watcher.wait_until_readable(expected_keys, timeout_s=timeout_s)
        vis = self._watcher.visible_ts_map()
        lats: list[float] = []
        for k in expected_keys:
            s_ns = self._send_ts_ns.get(k)
            v_ns = vis.get(k)
            if s_ns is not None and v_ns is not None:
                lats.append(max(0.0, (v_ns - s_ns) / 1_000_000.0))
        return lats, (not ok)

    def memory_bytes(self) -> int:
        return read_process_rss_bytes(self._proc.pid)

    def close(self) -> None:
        try:
            self.flush()
        except Exception:
            pass
        if self._proc.stdin is not None and not self._proc.stdin.closed:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
        try:
            self._proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            kill_process_hard(self._proc)
            self._proc.wait(timeout=5.0)
        self._watcher.stop()


# ---- Stdin wrapper for `current_main` & `calibration_clean` matching PR #411 CLI ----

_BUILTIN_STDIN_RUNNER = r'''
import argparse, json, os, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True)
ap.add_argument("--repo-root", required=True)
ap.add_argument("--day", required=True)
ap.add_argument("--root", required=True)
ap.add_argument("--feed", default="stdin")
ap.add_argument("--ready-file", default="")
args = ap.parse_args()

sys.path.insert(0, args.repo_root)
from quant_lab.kp2_stress.adapters import CalibrationCleanAdapter, CurrentMainAdapter
from quant_lab.kp2_stress.synthetic import SyntheticQuote, SyntheticTrade

if args.mode == "current_main":
    ad = CurrentMainAdapter(Path(args.root), args.day, persist_interval_s=2.0)
else:
    ad = CalibrationCleanAdapter(Path(args.root), args.day, flush_batch_size=8, flush_interval_s=0.002)

if args.ready_file:
    rf = Path(args.ready_file)
    rf.parent.mkdir(parents=True, exist_ok=True)
    tmp = rf.with_name(rf.name + ".tmp")
    tmp.write_text(json.dumps({"ready": True, "pid": os.getpid()}), encoding="utf-8")
    os.replace(tmp, rf)

seq = 0
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "FLUSH":
        ad.flush()
        continue
    try:
        ev = json.loads(line)
    except Exception:
        continue
    if not isinstance(ev, dict):
        continue
    kind = str(ev.get("kind") or "").lower()
    if kind == "quote":
        ad.ingest_quote(SyntheticQuote(
            symbol=str(ev["symbol"]),
            underlying=str(ev.get("underlying") or ""),
            bid=float(ev["bid"]),
            ask=float(ev["ask"]),
            bid_size=int(ev.get("bid_size") or 50),
            ask_size=int(ev.get("ask_size") or 50),
            quote_ts=int(ev["quote_ts"]),
            received_at=int(ev.get("received_at") or ev["quote_ts"]),
        ))
    else:
        sym = str(ev["symbol"])
        tid = str(ev.get("trade_id") or f"s{seq}")
        src = str(ev.get("source") or "kp2_synth")
        px = float(ev["price"])
        sz = int(ev["size"])
        ad.ingest_trade(SyntheticTrade(
            seq=seq,
            event_key=f"id|{src}|{sym}|{tid}",
            trade_id=tid,
            symbol=sym,
            underlying=str(ev.get("underlying") or sym[:4]),
            price=px,
            size=sz,
            premium=round(px * sz * 100.0, 2),
            execution_ts=int(ev["execution_ts"]),
            received_at=int(ev.get("received_at") or ev["execution_ts"]),
            condition=str(ev.get("condition") or "I"),
            exchange=str(ev.get("exchange") or "C"),
            multi=bool(ev.get("multi")),
            is_large=bool(px * sz * 100.0 >= 250_000.0),
            expect_missing_quote=False,
        ))
        seq += 1
ad.close()
'''

_UI_READER_SCRIPT = r'''
import json, os, sys, time
from pathlib import Path

ocim01_dir = Path(sys.argv[1])
day = sys.argv[2]
ready_file = Path(sys.argv[3])
ready_file.write_text(str(os.getpid()), encoding="utf-8")
offsets = {}
while True:
    day_dir = ocim01_dir / day
    if day_dir.is_dir():
        for p in sorted(day_dir.glob("*.jsonl")):
            try:
                sz = p.stat().st_size
                off = offsets.get(p, 0)
                if sz > off:
                    with p.open("rb") as fh:
                        fh.seek(off)
                        chunk = fh.read(sz - off)
                    offsets[p] = off + len(chunk)
                    for ln in chunk.splitlines():
                        if ln.strip():
                            try:
                                json.loads(ln)
                            except Exception:
                                pass
            except OSError:
                pass
    time.sleep(0.02)
'''


def _resolve_subprocess_cmd(
    target_mode: str,
    repo_root: Path,
    day: str,
    kp1_cmd: list[str] | None,
) -> list[str]:
    t = target_mode.strip().lower()
    if t == "kp1":
        if not kp1_cmd:
            raise ValueError("--kp1-cmd is required when target_mode == 'kp1'")
        return list(kp1_cmd)
    if t in {"current_main", "calibration_clean"}:
        return [
            sys.executable, "-c", _BUILTIN_STDIN_RUNNER,
            "--mode", t,
            "--repo-root", str(repo_root),
            "--day", day,
        ]
    raise ValueError(f"Unsupported target_mode: {target_mode!r}")


def run_ui_kill_subprocess_experiment(
    target_mode: str,
    repo_root: Path,
    *,
    kp1_cmd: list[str] | None = None,
    trades_count: int = 800,
    day: str | None = None,
    min_speed_ratio: float = 0.70,
    drain_timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Real subprocess test for Criterion 5 (关掉画面: truly kills UI, compares before/after speed, 0 loss).

    - When `target_mode == "kp1"`, launches the ACTUAL `--kp1-cmd` subprocess!
    - Measures Phase A (`rps_before_ui_kill`) with live UI reader subprocess running, kills UI
      subprocess (`kill_process_hard`), confirms UI exited, then measures Phase B (`rps_after_ui_kill`)
      and compares `speed_ratio = rps_after_ui_kill / rps_before_ui_kill`.
    - For `current_main`, UI & recorder share one process, so killing UI kills recording -> FAIL.
    """
    eff_day, eff_ns = current_et_session_anchor()
    if day:
        eff_day = str(day)[:10]
    half = max(500, int(trades_count) // 2)
    warmup_n = 30
    cmd = _resolve_subprocess_cmd(target_mode, repo_root, eff_day, kp1_cmd)

    with tempfile.TemporaryDirectory(prefix="kp2_t5_ui_kill_") as td:
        base = Path(td)
        root_dir = base / "live_window"
        ocim01_dir = root_dir / "ocim01"
        ocim01_dir.mkdir(parents=True)
        rec_ready = base / "rec.ready"
        ui_ready = base / "ui.ready"

        rec_proc = subprocess.Popen(
            cmd + ["--root", str(root_dir), "--feed", "stdin", "--ready-file", str(rec_ready)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=65536,
        )
        _wait_for_ready_file(rec_proc, rec_ready, timeout_s=30.0)
        watcher = FileVisibilityWatcher(ocim01_dir, eff_day, poll_interval_s=0.0005)
        watcher.start()

        ui_proc: subprocess.Popen | None = None
        if target_mode != "current_main":
            ui_proc = subprocess.Popen(
                [sys.executable, "-c", _UI_READER_SCRIPT, str(ocim01_dir), eff_day, str(ui_ready)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            _wait_for_ready_file(ui_proc, ui_ready, timeout_s=10.0)

        gen = SyntheticStreamGenerator(day=eff_day, base_ns=eff_ns, stream_prefix="t5")
        warmup_keys: list[str] = []
        phase_a_keys: list[str] = []
        phase_b_keys: list[str] = []
        no_q_keys: list[str] = []

        def _build_chunk(n: int) -> tuple[list[str], list[str]]:
            lines: list[str] = []
            keys: list[str] = []
            for _ in range(n):
                qs, tr = gen.next_pair()
                for q in qs:
                    lines.append(json.dumps(q.as_kp1_event(), separators=(",", ":")) + "\n")
                lines.append(json.dumps(tr.as_kp1_event(), separators=(",", ":")) + "\n")
                keys.append(tr.event_key)
                if tr.expect_missing_quote:
                    no_q_keys.append(tr.event_key)
            return lines, keys

        # Pre-serialize warmup, Phase A, and Phase B symmetrically so timing measures recorder I/O
        warm_lines, warmup_keys = _build_chunk(warmup_n)
        phase_a_lines, phase_a_keys = _build_chunk(half)
        phase_b_lines, phase_b_planned_keys = _build_chunk(half)

        assert rec_proc.stdin is not None
        # Warmup before timing so file creation & watcher discovery don't skew Phase A vs Phase B
        for ln in warm_lines:
            rec_proc.stdin.write(ln)
        rec_proc.stdin.write("FLUSH\n")
        rec_proc.stdin.flush()
        watcher.wait_until_readable(warmup_keys, timeout_s=drain_timeout_s)

        # Phase A: stream with UI running
        t_a0 = time.perf_counter()
        for ln in phase_a_lines:
            rec_proc.stdin.write(ln)
        rec_proc.stdin.write("FLUSH\n")
        rec_proc.stdin.flush()
        a_ok, _ = watcher.wait_until_readable(phase_a_keys, timeout_s=drain_timeout_s)
        t_a_s = max(time.perf_counter() - t_a0, 1e-6)
        rps_before = round(half / t_a_s, 1)

        # Kill UI now!
        ui_killed_confirmed = False
        if target_mode == "current_main":
            # In current main, UI & recorder are the SAME process
            kill_process_hard(rec_proc)
            rec_proc.wait(timeout=5.0)
            ui_killed_confirmed = True
            recorder_survived_ui_kill = False
            rps_after = 0.0
            b_ok = False
        else:
            assert ui_proc is not None
            kill_process_hard(ui_proc)
            ui_proc.wait(timeout=5.0)
            ui_killed_confirmed = (ui_proc.poll() is not None)

            # Phase B: stream with UI DEAD (identical tight write loop as Phase A — no per-row poll())
            t_b0 = time.perf_counter()
            b_write_ok = True
            try:
                for ln in phase_b_lines:
                    rec_proc.stdin.write(ln)
                rec_proc.stdin.write("FLUSH\n")
                rec_proc.stdin.flush()
                phase_b_keys = list(phase_b_planned_keys)
            except (BrokenPipeError, OSError):
                b_write_ok = False
            if b_write_ok:
                b_ok, _ = watcher.wait_until_readable(phase_b_keys, timeout_s=drain_timeout_s)
            else:
                b_ok = False
            t_b_s = max(time.perf_counter() - t_b0, 1e-6)
            rps_after = round(len(phase_b_keys) / t_b_s, 1) if len(phase_b_keys) == half and b_ok else 0.0
            try:
                rec_proc.stdin.close()
            except OSError:
                pass
            try:
                rc = rec_proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                kill_process_hard(rec_proc)
                rc = rec_proc.wait(timeout=5.0)
            recorder_survived_ui_kill = (rc == 0)

        watcher.stop()
        all_sent = warmup_keys + phase_a_keys + phase_b_keys
        total_target = warmup_n + half * 2
        ver = verify_zero_loss(
            ocim01_dir,
            eff_day,
            all_sent,
            expected_no_quote_keys=no_q_keys,
            allow_truncated_tail=(target_mode == "current_main"),
        )
        speed_ratio = round(rps_after / max(rps_before, 1e-6), 3) if rps_before > 0 else 0.0
        speed_ok = speed_ratio >= min_speed_ratio
        passed = bool(
            ui_killed_confirmed
            and recorder_survived_ui_kill
            and a_ok
            and b_ok
            and speed_ok
            and len(all_sent) == total_target
            and ver["zero_loss_ok"]
        )
        return {
            "target": target_mode,
            "coupled_process": target_mode == "current_main",
            "ui_killed_confirmed": ui_killed_confirmed,
            "recorder_survived_ui_kill": recorder_survived_ui_kill,
            "target_trades": total_target,
            "phase_a_trades": len(phase_a_keys),
            "phase_b_trades": len(phase_b_keys),
            "rps_before_ui_kill": rps_before,
            "rps_after_ui_kill": rps_after,
            "speed_ratio": speed_ratio,
            "min_speed_ratio": min_speed_ratio,
            "file_unique_count": ver["file_unique_count"],
            "duplicate_lines": ver["duplicate_lines"],
            "missing_vs_target": total_target - ver["file_unique_count"],
            "missing_vs_sent": ver["missing_count"],
            "passed": passed,
        }


def run_recorder_sigkill_experiment(
    target_mode: str,
    repo_root: Path,
    *,
    kp1_cmd: list[str] | None = None,
    phase1_trades: int = 500,
    phase2_trades: int = 300,
    min_disk_rows_before_kill: int = 50,
    disk_wait_timeout_s: float = 6.0,
    recovery_limit_s: float = 60.0,
    drain_timeout_s: float = 15.0,
    day: str | None = None,
) -> dict[str, Any]:
    """Real subprocess test for Criterion 6 (强行关掉录制器).

    Review-hardened steps:
    1. Launch ACTUAL recorder subprocess (`--kp1-cmd` when `target_mode == "kp1"`).
    2. Stream Phase 1 quotes+trades and poll disk until `>= min_disk_rows_before_kill` valid lines
       are CONFIRMED readable in `<root>/ocim01/<day>/*.jsonl` (timeout -> FAIL!).
    3. Record exact `confirmed_disk_keys` already on disk, send an extra in-flight chunk, and
       hard-kill (`kill_process_hard`, cross-platform SIGKILL / TerminateProcess).
    4. Re-read disk immediately after kill: verify 0 of `confirmed_disk_keys` vanished.
    5. Inject a strictly NO-NEWLINE truncated JSON tail (`b'{"event_key":"partial_crash_tail","price":5.0'`)
       at the end of the latest hourly `.jsonl` file!
    6. Restart the ACTUAL recorder subprocess pointing at the same `--root` with `--ready-file <r2>`,
       measure `restart_recovery_s` until `<r2>` appears (`<= 60s`), replay 10 confirmed keys + send
       Phase 2 trades+quotes, wait with timeout until readable on disk, and verify ALL
       `confirmed_disk_keys` + ALL Phase 2 keys exist with 0 loss!
    """
    eff_day, eff_ns = current_et_session_anchor()
    if day:
        eff_day = str(day)[:10]
    cmd = _resolve_subprocess_cmd(target_mode, repo_root, eff_day, kp1_cmd)

    with tempfile.TemporaryDirectory(prefix="kp2_t6_sigkill_") as td:
        base = Path(td)
        root_dir = base / "live_window"
        ocim01_dir = root_dir / "ocim01"
        ocim01_dir.mkdir(parents=True)
        r1 = base / "r1.ready"
        r2 = base / "r2.ready"

        p1 = subprocess.Popen(
            cmd + ["--root", str(root_dir), "--feed", "stdin", "--ready-file", str(r1)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=65536,
        )
        _wait_for_ready_file(p1, r1, timeout_s=30.0)
        watcher1 = FileVisibilityWatcher(ocim01_dir, eff_day)
        watcher1.start()

        gen1 = SyntheticStreamGenerator(day=eff_day, base_ns=eff_ns, stream_prefix="t6p1")
        p1_sent_trades: list[SyntheticTrade] = []
        assert p1.stdin is not None

        # Stream Phase 1 until confirmed rows are readable on disk (or timeout)
        disk_confirm_deadline = time.perf_counter() + float(disk_wait_timeout_s)
        want_before_kill = min(int(min_disk_rows_before_kill), max(1, int(phase1_trades) // 2))
        confirmed_on_disk_before_kill = False

        for i in range(phase1_trades):
            if p1.poll() is not None:
                break
            qs, tr = gen1.next_pair()
            try:
                for q in qs:
                    p1.stdin.write(json.dumps(q.as_kp1_event(), separators=(",", ":")) + "\n")
                p1.stdin.write(json.dumps(tr.as_kp1_event(), separators=(",", ":")) + "\n")
                p1_sent_trades.append(tr)
                if (i + 1) % 25 == 0:
                    p1.stdin.flush()
            except BrokenPipeError:
                break
            if watcher1.visible_count() >= want_before_kill:
                confirmed_on_disk_before_kill = True
                break
            if (i + 1) % 25 == 0:
                time.sleep(0.01)

        # If all Phase 1 trades were queued before seeing disk rows, wait up to remaining timeout (without sending FLUSH)
        while not confirmed_on_disk_before_kill and time.perf_counter() < disk_confirm_deadline:
            watcher1.poll_once()
            if watcher1.visible_count() >= want_before_kill:
                confirmed_on_disk_before_kill = True
                break
            time.sleep(0.02)

        confirmed_disk_keys = watcher1.visible_keys_snapshot()
        # Send one extra in-flight burst right before hard kill
        for _ in range(min(40, max(1, phase1_trades - len(p1_sent_trades)))):
            if p1.poll() is not None:
                break
            qs, tr = gen1.next_pair()
            try:
                for q in qs:
                    p1.stdin.write(json.dumps(q.as_kp1_event(), separators=(",", ":")) + "\n")
                p1.stdin.write(json.dumps(tr.as_kp1_event(), separators=(",", ":")) + "\n")
                p1_sent_trades.append(tr)
            except BrokenPipeError:
                break

        # Hard-kill recorder subprocess
        kill_process_hard(p1)
        p1.wait(timeout=5.0)
        watcher1.stop()

        v_after_kill = verify_zero_loss(ocim01_dir, eff_day, confirmed_disk_keys, allow_truncated_tail=True)

        # Inject a strictly NO-NEWLINE truncated trailing line (simulating real mid-write crash!)
        hourly_files = list_hourly_ocim01_files(ocim01_dir, eff_day)
        plain_files = [p for p in hourly_files if p.name.endswith(".jsonl")]
        truncated_tail_injected = False
        if plain_files:
            with plain_files[-1].open("ab") as fh:
                fh.write(b'{"event_key":"partial_crash_tail","price":5.0')  # STRICTLY NO \n!
                fh.flush()
            truncated_tail_injected = True

        # Phase 2: restart REAL recorder subprocess and measure recovery time to --ready-file
        t_restart0 = time.perf_counter()
        p2 = subprocess.Popen(
            cmd + ["--root", str(root_dir), "--feed", "stdin", "--ready-file", str(r2)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=65536,
        )
        restart_error = ""
        try:
            restart_recovery_s = _wait_for_ready_file(p2, r2, timeout_s=recovery_limit_s)
        except Exception as exc:
            restart_recovery_s = round(time.perf_counter() - t_restart0, 3)
            restart_error = str(exc)

        p2_keys: list[str] = []
        p2_no_q: list[str] = []
        p2_drain_timed_out = False
        rc2 = -1

        if not restart_error:
            watcher2 = FileVisibilityWatcher(ocim01_dir, eff_day)
            watcher2.start()
            assert p2.stdin is not None
            # Replay up to 10 confirmed pre-crash trades to test duplicate suppression
            replay_map = {t.event_key: t for t in p1_sent_trades if t.event_key in confirmed_disk_keys}
            for k in sorted(replay_map)[:10]:
                tr = replay_map[k]
                try:
                    p2.stdin.write(json.dumps(tr.as_kp1_event(), separators=(",", ":")) + "\n")
                except BrokenPipeError:
                    break

            gen2 = SyntheticStreamGenerator(day=eff_day, base_ns=eff_ns + 500_000_000, stream_prefix="t6p2")
            for _ in range(phase2_trades):
                qs, tr = gen2.next_pair()
                try:
                    for q in qs:
                        p2.stdin.write(json.dumps(q.as_kp1_event(), separators=(",", ":")) + "\n")
                    p2.stdin.write(json.dumps(tr.as_kp1_event(), separators=(",", ":")) + "\n")
                    p2_keys.append(tr.event_key)
                    if tr.expect_missing_quote:
                        p2_no_q.append(tr.event_key)
                except BrokenPipeError:
                    break
            try:
                p2.stdin.write("FLUSH\n")
                p2.stdin.flush()
            except BrokenPipeError:
                pass
            p2_ok, _ = watcher2.wait_until_readable(p2_keys, timeout_s=drain_timeout_s)
            p2_drain_timed_out = not p2_ok
            try:
                p2.stdin.close()
            except OSError:
                pass
            try:
                rc2 = p2.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                kill_process_hard(p2)
                rc2 = p2.wait(timeout=5.0)
            watcher2.stop()

        expected_all = list(dict.fromkeys(sorted(confirmed_disk_keys) + p2_keys))
        v_final = verify_zero_loss(
            ocim01_dir,
            eff_day,
            expected_all,
            expected_no_quote_keys=p2_no_q,
            allow_truncated_tail=True,
        )
        passed = bool(
            confirmed_on_disk_before_kill
            and len(confirmed_disk_keys) >= want_before_kill
            and truncated_tail_injected
            and v_after_kill["missing_count"] == 0
            and not restart_error
            and restart_recovery_s <= recovery_limit_s
            and rc2 == 0
            and not p2_drain_timed_out
            and v_final["missing_count"] == 0
            and v_final["corrupt_non_tail_lines"] == 0
        )
        return {
            "target": target_mode,
            "p1_sent_before_kill": len(p1_sent_trades),
            "p1_confirmed_on_disk_before_kill": len(confirmed_disk_keys),
            "min_disk_rows_required_before_kill": want_before_kill,
            "confirmed_on_disk_before_kill": confirmed_on_disk_before_kill,
            "flushed_rows_missing_after_kill": v_after_kill["missing_count"],
            "truncated_no_newline_tail_injected": truncated_tail_injected,
            "restart_recovery_s": restart_recovery_s,
            "recovery_limit_s": recovery_limit_s,
            "restart_error": restart_error,
            "p2_sent": len(p2_keys),
            "p2_drain_timed_out": p2_drain_timed_out,
            "final_file_unique_count": v_final["file_unique_count"],
            "duplicate_lines": v_final["duplicate_lines"],
            "final_missing_from_confirmed_plus_p2": v_final["missing_count"],
            "corrupt_lines": v_final["corrupt_lines"],
            "corrupt_non_tail_lines": v_final["corrupt_non_tail_lines"],
            "passed": passed,
        }
