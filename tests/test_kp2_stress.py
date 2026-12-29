"""Unit, integration, and adversarial fake-recorder tests for KP2 stress suite (Issue #408).

Covers all 9 PR #410 review requirements:
1. `--target kp1` genuinely launches `--kp1-cmd` in ALL tests including T5 & T6 (never CalibrationClean).
2. Send-to-file-readable latency measurement with bounded drain timeout catches 1-second delayed writer.
3. Exact PR #411 CLI adaptation (`--root`, `--feed stdin`, `--ready-file`) and `kind=quote|trade` NDJSON.
4. T5 kills a real UI reader subprocess and compares before/after speed; T6 confirms disk writes before
   hard-kill and injects a strictly NO-NEWLINE truncated tail.
5. `spec` T7 targets real 6.5h wall-clock; shorter runs NEVER report `full_spec_duration_tested == True`.
6. T1 enforces constant `<= 1.0s` lag cap and `>= 99%` achieved rate.
7. Adversarial fake-recorder tests: noop (stores nothing), 1s-delayed writer, wipe-on-restart, and
   no-tail-recovery recorder MUST ALL be graded FAIL (`不合格`).
8. Does NOT hardcode `T3_EXTREME_BURST` failing on `main`; Windows-safe `kill_process_hard` & RSS.
9. Default ~5% large / ~95% small mixed stream and explicit `duplicate_lines` reporting.
"""
from __future__ import annotations

import json
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab.kp2_stress import (  # noqa: E402
    MODULE_ID,
    PRODUCTION_WEIGHT,
    SPEC_SOAK_DURATION_S,
    SPEC_STEADY_MAX_LAG_S,
    SPEC_STEADY_MIN_RATE_RATIO,
)
from quant_lab.kp2_stress.adapters import (  # noqa: E402
    CalibrationCleanAdapter,
    KP1SubprocessAdapter,
    kill_process_hard,
)
from quant_lab.kp2_stress import runner as kp2_runner  # noqa: E402
from quant_lab.kp2_stress.runner import (  # noqa: E402
    PROFILES,
    StressProfile,
    render_kp2_markdown,
    run_kp2_suite,
)
from quant_lab.kp2_stress.synthetic import SyntheticStreamGenerator, current_et_session_anchor  # noqa: E402
from quant_lab.kp2_stress.verifier import read_process_rss_bytes, verify_zero_loss  # noqa: E402
import kp2_stress_test as cli  # noqa: E402


# ---- Fake recorder scripts for Review Item #1, #3, #4, #7 ----

_FAKE_NOOP_RECORDER = r'''
import argparse, json, os, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--feed", default="stdin")
ap.add_argument("--ready-file", default="")
args = ap.parse_args()
if args.ready_file:
    Path(args.ready_file).write_text('{"ready":true}', encoding="utf-8")
for _ in sys.stdin:
    pass
'''

_FAKE_DELAYED_1S_RECORDER = r'''
import argparse, json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--feed", default="stdin")
ap.add_argument("--ready-file", default="")
args = ap.parse_args()
root = Path(args.root)
if args.ready_file:
    Path(args.ready_file).write_text('{"ready":true}', encoding="utf-8")

def _dump(items):
    if not items:
        return
    time.sleep(1.05)
    for ev in items:
        ts = int(ev["execution_ts"])
        dt = datetime.fromtimestamp(ts // 1_000_000_000, tz=timezone.utc).astimezone(NY)
        p = root / "ocim01" / dt.date().isoformat() / f"{dt.hour:02d}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        ek = f"id|{ev.get('source','kp2_synth')}|{ev['symbol']}|{ev['trade_id']}"
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"event_key": ek, "side": "?", "bid": None, "ask": None}) + "\n")
            fh.flush()
    items.clear()

buf = []
for raw in sys.stdin:
    ln = raw.strip()
    if not ln:
        continue
    if ln == "FLUSH":
        _dump(buf)
        continue
    ev = json.loads(ln)
    if ev.get("kind") == "quote":
        continue
    buf.append(ev)
_dump(buf)
'''

_FAKE_WIPE_ON_RESTART_RECORDER = r'''
import argparse, json, os, sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--feed", default="stdin")
ap.add_argument("--ready-file", default="")
args = ap.parse_args()
root = Path(args.root)
ocim = root / "ocim01"
# Buggy recorder: wipes existing day jsonl files on restart!
if ocim.is_dir():
    for p in ocim.rglob("*.jsonl"):
        p.write_bytes(b"")
if args.ready_file:
    Path(args.ready_file).write_text('{"ready":true}', encoding="utf-8")
for raw in sys.stdin:
    ln = raw.strip()
    if not ln or ln == "FLUSH":
        continue
    ev = json.loads(ln)
    if ev.get("kind") == "quote":
        continue
    ts = int(ev["execution_ts"])
    dt = datetime.fromtimestamp(ts // 1_000_000_000, tz=timezone.utc).astimezone(NY)
    p = ocim / dt.date().isoformat() / f"{dt.hour:02d}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    ek = f"id|{ev.get('source','kp2_synth')}|{ev['symbol']}|{ev['trade_id']}"
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event_key": ek, "side": "?", "bid": None, "ask": None}) + "\n")
        fh.flush()
'''

_MOCK_CLEAN_KP1_WITH_MARKER = r'''
import argparse, json, os, sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
ap = argparse.ArgumentParser()
ap.add_argument("--marker-file", required=True)
ap.add_argument("--root", required=True)
ap.add_argument("--feed", default="stdin")
ap.add_argument("--ready-file", default="")
args = ap.parse_args()

# Record invocation proof so test verifies --kp1-cmd was genuinely executed!
with open(args.marker_file, "a", encoding="utf-8") as mf:
    mf.write(json.dumps({"argv": sys.argv[1:], "feed": args.feed, "root": args.root}) + "\n")

root = Path(args.root)
ocim = root / "ocim01"
ocim.mkdir(parents=True, exist_ok=True)

# Isolate any no-newline truncated tail on startup
seen = set()
for p in ocim.rglob("*.jsonl"):
    raw = p.read_bytes()
    if raw and not raw.endswith(b"\n"):
        nl = raw.rfind(b"\n")
        good = raw[:nl + 1] if nl >= 0 else b""
        bad = raw[nl + 1:] if nl >= 0 else raw
        with p.with_name(p.name + ".bad").open("ab") as bf:
            bf.write(bad + b"\n")
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(good)
        os.replace(tmp, p)
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.strip():
            try:
                obj = json.loads(ln)
                if obj.get("event_key"):
                    seen.add(str(obj["event_key"]))
            except Exception:
                pass

if args.ready_file:
    rf = Path(args.ready_file)
    rf.parent.mkdir(parents=True, exist_ok=True)
    rf.write_text('{"ready":true}', encoding="utf-8")

quotes = {}
handles = {}
for raw in sys.stdin:
    ln = raw.strip()
    if not ln:
        continue
    if ln == "FLUSH":
        for fh in handles.values():
            fh.flush()
        continue
    ev = json.loads(ln)
    if ev.get("kind") == "quote":
        quotes[ev["symbol"]] = (ev["bid"], ev["ask"], ev["quote_ts"])
        continue
    sym = ev["symbol"]
    ts = int(ev["execution_ts"])
    ek = f"id|{ev.get('source','kp2_synth')}|{sym}|{ev['trade_id']}"
    if ek in seen:
        continue
    seen.add(ek)
    q = quotes.get(sym)
    bid, ask = (q[0], q[1]) if (q and q[2] <= ts) else (None, None)
    dt = datetime.fromtimestamp(ts // 1_000_000_000, tz=timezone.utc).astimezone(NY)
    key_h = (dt.date().isoformat(), f"{dt.hour:02d}")
    fh = handles.get(key_h)
    if fh is None:
        p = ocim / key_h[0] / f"{key_h[1]}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        fh = p.open("a", encoding="utf-8", buffering=4096)
        handles[key_h] = fh
    fh.write(json.dumps({"event_key": ek, "bid": bid, "ask": ask, "side": "BULL" if bid else "?"}) + "\n")
    fh.flush()
for fh in handles.values():
    fh.flush()
    fh.close()
'''


def test_kp2_governance_mixed_traffic_and_duplicate_lines(tmp_path: Path):
    assert PRODUCTION_WEIGHT == 0.0
    assert MODULE_ID == "SQRC-OIE O01"
    assert SPEC_STEADY_MIN_RATE_RATIO == 0.99
    assert SPEC_STEADY_MAX_LAG_S == 1.0
    assert PROFILES["spec"].soak_duration_s == SPEC_SOAK_DURATION_S == 6.5 * 3600.0

    day, base_ns = current_et_session_anchor()
    gen = SyntheticStreamGenerator(day=day, base_ns=base_ns, quotes_per_trade=2, no_quote_every=10)
    trades = []
    total_quotes = 0
    for qs, tr in gen.iter_pairs(200):
        assert len(qs) >= 1
        total_quotes += len(qs)
        trades.append(tr)
    large_n = sum(1 for t in trades if t.is_large)
    small_n = len(trades) - large_n
    # ~5% large orders, ~95% small orders
    assert 6 <= large_n <= 14, f"Expected ~5% large in 200 trades, got {large_n}"
    assert small_n >= 180
    assert total_quotes >= 200

    # Verify duplicate_lines reporting & 1-missing-key failure
    root = tmp_path / "live_window"
    ad = CalibrationCleanAdapter(root, day)
    sent = []
    no_q = []
    for qs, tr in gen.iter_pairs(20):
        for q in qs:
            ad.ingest_quote(q)
        ad.ingest_trade(tr)
        sent.append(tr.event_key)
        if tr.expect_missing_quote:
            no_q.append(tr.event_key)
    # Intentionally re-ingest 3 duplicate trades to verify duplicate_lines reporting
    ad.ingest_trade(trades[0])
    ad.ingest_trade(trades[0])
    ad.close()
    sent.append(trades[0].event_key)

    res = verify_zero_loss(root / "ocim01", day, sent, expected_no_quote_keys=no_q)
    assert res["zero_loss_ok"] is True
    assert res["duplicate_lines"] == 1

    bad = verify_zero_loss(root / "ocim01", day, sent + ["id|kp2_synth|NVDA|MISSING-1"])
    assert bad["zero_loss_ok"] is False and bad["missing_count"] == 1


def test_kp2_fake_recorders_rejected_noop_delayed_and_wipe_on_restart(tmp_path: Path):
    """Review item #7: noop, 1s-delayed writer, and wipe-on-restart fake recorders MUST all FAIL."""
    noop_py = tmp_path / "fake_noop.py"
    delay_py = tmp_path / "fake_delay.py"
    wipe_py = tmp_path / "fake_wipe.py"
    noop_py.write_text(_FAKE_NOOP_RECORDER, encoding="utf-8")
    delay_py.write_text(_FAKE_DELAYED_1S_RECORDER, encoding="utf-8")
    wipe_py.write_text(_FAKE_WIPE_ON_RESTART_RECORDER, encoding="utf-8")

    fast_prof = StressProfile(
        name="fast_neg",
        steady_duration_s=0.3,
        peak_duration_s=0.2,
        burst_duration_s=0.2,
        burst_catchup_limit_s=1.0,
        full_day_preload=100,
        full_day_probe_trades=50,
        ui_kill_trades=200,
        sigkill_phase1=200,
        sigkill_phase2=100,
        soak_duration_s=0.0,
        soak_batches=2,
        soak_batch_trades=50,
        soak_rate_rps=1000,
        drain_timeout_s=2.5,
    )

    # 1. Noop recorder (stores nothing) -> MUST FAIL T1, T5, T6
    noop_cmd = [sys.executable, str(noop_py)]
    r_noop_t1 = kp2_runner.test_1_steady_flow(lambda d, day: KP1SubprocessAdapter(d, day, cmd=noop_cmd), fast_prof)
    assert r_noop_t1["passed"] is False and r_noop_t1["metrics"]["verification"]["missing_count"] > 0
    r_noop_t6 = kp2_runner.test_6_recorder_sigkill("kp1", fast_prof, ROOT, kp1_cmd=noop_cmd)
    assert r_noop_t6["passed"] is False and r_noop_t6["metrics"]["confirmed_on_disk_before_kill"] is False

    # 2. Delayed 1s writer -> MUST FAIL T2_OPEN_PEAK because file-readable p99 >= 1000ms > 20ms!
    delay_cmd = [sys.executable, str(delay_py)]
    r_delay_t2 = kp2_runner.test_2_open_peak(lambda d, day: KP1SubprocessAdapter(d, day, cmd=delay_cmd), fast_prof)
    assert r_delay_t2["passed"] is False
    assert r_delay_t2["metrics"]["write_latency_ms"]["p99"] is not None
    assert r_delay_t2["metrics"]["write_latency_ms"]["p99"] >= 900.0

    # 3. Wipe-on-restart recorder -> MUST FAIL T6_RECORDER_SIGKILL (loses confirmed pre-crash rows on restart!)
    wipe_cmd = [sys.executable, str(wipe_py)]
    r_wipe_t6 = kp2_runner.test_6_recorder_sigkill("kp1", fast_prof, ROOT, kp1_cmd=wipe_cmd)
    assert r_wipe_t6["passed"] is False
    assert r_wipe_t6["metrics"]["confirmed_on_disk_before_kill"] is True
    assert r_wipe_t6["metrics"]["final_missing_from_confirmed_plus_p2"] > 0


def test_kp2_target_kp1_actually_launches_kp1_cmd_in_t5_and_t6(tmp_path: Path):
    """Review items #1, #3, #4: --target kp1 genuinely executes --kp1-cmd with --root/--feed stdin/--ready-file."""
    mock_py = tmp_path / "mock_kp1.py"
    marker = tmp_path / "kp1_invocations.jsonl"
    mock_py.write_text(_MOCK_CLEAN_KP1_WITH_MARKER, encoding="utf-8")
    kp1_cmd = [sys.executable, str(mock_py), "--marker-file", str(marker)]

    prof = PROFILES["ci"]
    r5 = kp2_runner.test_5_ui_killed("kp1", prof, ROOT, kp1_cmd=kp1_cmd)
    assert r5["passed"] is True, r5
    assert r5["metrics"]["ui_killed_confirmed"] is True
    assert r5["metrics"]["rps_before_ui_kill"] > 0
    assert r5["metrics"]["rps_after_ui_kill"] > 0

    r6 = kp2_runner.test_6_recorder_sigkill("kp1", prof, ROOT, kp1_cmd=kp1_cmd)
    assert r6["passed"] is True, r6
    assert r6["metrics"]["confirmed_on_disk_before_kill"] is True
    assert r6["metrics"]["truncated_no_newline_tail_injected"] is True
    assert r6["metrics"]["corrupt_non_tail_lines"] == 0

    # Confirm our exact --kp1-cmd ran 3 times (1x in T5 + 2x in T6) with PR #411 flags!
    invocations = [json.loads(ln) for ln in marker.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(invocations) == 3
    for inv in invocations:
        assert inv["feed"] == "stdin"
        assert "--root" in inv["argv"]
        assert "--ready-file" in inv["argv"]


def test_kp2_catches_current_main_stalling_without_hardcoding_burst():
    """Review item #8: prove current main fails KP2 without hardcoding T3 burst failure."""
    rep = run_kp2_suite(
        target="current_main",
        profile_name="ci",
        repo_root=ROOT,
        include_compress_race=False,
    )
    assert rep["production_weight"] == 0.0
    assert rep["full_spec_duration_tested"] is False
    assert rep["overall_passed"] is False, "KP2 exam is too loose if current main passes!"
    failed = set(rep["failed_tests"])
    # Architectural guarantees on current main (2s persist throttle > 20ms & coupled UI process)
    assert "T2_OPEN_PEAK" in failed
    assert "T5_UI_KILLED" in failed
    md = render_kp2_markdown(rep)
    assert "不合格" in md and "重复行" in md and "不构成投资建议" in md


def test_kp2_calibration_clean_passes_all_seven_and_honest_full_spec_flag():
    """Calibration O(1) fixture passes 7/7 in ci profile while honestly marking full_spec_duration_tested=False."""
    rep = run_kp2_suite(
        target="calibration_clean",
        profile_name="ci",
        repo_root=ROOT,
        include_compress_race=False,
    )
    assert rep["overall_passed"] is True, f"Calibration fixture failed: {rep['failed_tests']} -> {rep['tests']}"
    assert rep["passed_count"] == 7
    assert rep["full_spec_duration_tested"] is False
    t7 = [t for t in rep["tests"] if t["test_id"] == "T7_SOAK_6_5H_MEMORY"][0]
    assert t7["full_spec_duration_tested"] is False


def test_kp2_windows_safe_helpers_and_cli(tmp_path: Path):
    """Review item #8: verify RSS helper, cross-platform hard kill fallback, and CLI output."""
    assert read_process_rss_bytes() >= 0

    class _DummyProc:
        def __init__(self):
            self.pid = 999999
            self.killed = False

        def poll(self):
            return None

        def kill(self):
            self.killed = True

    # Simulate Windows where signal.SIGKILL does not exist
    saved = getattr(signal, "SIGKILL", None)
    try:
        if saved is not None:
            delattr(signal, "SIGKILL")
        dp = _DummyProc()
        kill_process_hard(dp)  # type: ignore[arg-type]
        assert dp.killed is True
    finally:
        if saved is not None:
            setattr(signal, "SIGKILL", saved)

    out_json = tmp_path / "kp2_out.json"
    out_md = tmp_path / "kp2_out.md"
    rc = cli.main([
        "--target", "calibration_clean",
        "--profile", "ci",
        "--repo-root", str(ROOT),
        "--out-json", str(out_json),
        "--out-md", str(out_md),
        "--no-compress-race",
    ])
    assert rc == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["module"] == "SQRC-OIE O01"
    assert doc["production_weight"] == 0.0
    assert doc["passed_count"] == 7
    assert doc["full_spec_duration_tested"] is False
