"""KP2 7-criterion stress test runner and Chinese Markdown/JSON report renderer (Review-hardened v1.1).

Addresses all 9 PR #410 review items:
1. `--target kp1` runs the REAL `--kp1-cmd` subprocess across ALL 7 tests including T5 & T6.
2. Write latency is measured from send time until that JSON line is readable in the hourly file;
   always waits for recorder drain (with explicit timeout) before zero-loss reconciliation.
3. Adapts PR #411's exact CLI (`--root`, `--feed stdin`, `--ready-file`) and NDJSON event schema.
4. T5 kills a real UI reader subprocess and compares recording speed before vs after UI kill;
   T6 confirms real disk writes before hard-kill and injects a NO-NEWLINE truncated tail.
5. `spec` T7 genuinely runs 6.5 wall-clock hours (`soak_duration_s = 23400s`); shorter runs NEVER
   mark `full_spec_duration_tested = True`.
6. T1 tightened: constant max lag `<= 1.0s` (never relaxed with duration) and achieved rate >= 99%.
7. Mixed ~5% large / ~95% small traffic by default, reporting `large_trades_sent`,
   `small_trades_sent`, and `duplicate_lines` in every test.
"""
from __future__ import annotations

import gc
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from quant_lab.kp2_stress import (
    KP2_VERSION,
    MEM_LIMIT_GATEWAY_BYTES,
    MEM_LIMIT_RECORDER_BYTES,
    MEM_LIMIT_UI_BYTES,
    MODULE_ID,
    PRODUCTION_WEIGHT,
    SPEC_BURST_CATCHUP_S,
    SPEC_BURST_DURATION_S,
    SPEC_BURST_RPS,
    SPEC_DEFAULT_LARGE_ORDER_RATE,
    SPEC_FULL_DAY_PRELOAD,
    SPEC_FULL_DAY_SPEED_RATIO_MAX,
    SPEC_PEAK_DURATION_S,
    SPEC_PEAK_P99_WRITE_MS,
    SPEC_PEAK_RPS,
    SPEC_RECOVERY_MAX_S,
    SPEC_SOAK_DURATION_S,
    SPEC_SOAK_HOURS,
    SPEC_STEADY_DURATION_S,
    SPEC_STEADY_MAX_LAG_S,
    SPEC_STEADY_MIN_RATE_RATIO,
    SPEC_STEADY_RPS,
    SPEC_UI_KILL_MIN_SPEED_RATIO,
)
from quant_lab.kp2_stress.adapters import (
    BaseRecorderAdapter,
    CalibrationCleanAdapter,
    CurrentMainAdapter,
    KP1SubprocessAdapter,
    run_recorder_sigkill_experiment,
    run_ui_kill_subprocess_experiment,
)
from quant_lab.kp2_stress.synthetic import SyntheticStreamGenerator, current_et_session_anchor
from quant_lab.kp2_stress.verifier import (
    linear_slope_mb_per_hour,
    percentile,
    scan_ocim01_day,
    verify_zero_loss,
)

assert PRODUCTION_WEIGHT == 0.0


@dataclass(frozen=True)
class StressProfile:
    name: str
    steady_duration_s: float
    peak_duration_s: float
    burst_duration_s: float
    burst_catchup_limit_s: float
    full_day_preload: int
    full_day_probe_trades: int
    ui_kill_trades: int
    sigkill_phase1: int
    sigkill_phase2: int
    soak_duration_s: float  # >0 means genuine wall-clock soak (e.g. 6.5h = 23400s in spec!)
    soak_batches: int
    soak_batch_trades: int
    soak_rate_rps: int
    drain_timeout_s: float


PROFILES: dict[str, StressProfile] = {
    "spec": StressProfile(
        name="spec",
        steady_duration_s=float(SPEC_STEADY_DURATION_S),
        peak_duration_s=float(SPEC_PEAK_DURATION_S),
        burst_duration_s=float(SPEC_BURST_DURATION_S),
        burst_catchup_limit_s=float(SPEC_BURST_CATCHUP_S),
        full_day_preload=SPEC_FULL_DAY_PRELOAD,
        full_day_probe_trades=5_000,
        ui_kill_trades=3_000,
        sigkill_phase1=2_000,
        sigkill_phase2=1_000,
        soak_duration_s=float(SPEC_SOAK_DURATION_S),  # Real 6.5 wall-clock hours!
        soak_batches=0,
        soak_batch_trades=5_000,
        soak_rate_rps=SPEC_STEADY_RPS,
        drain_timeout_s=180.0,
    ),
    "benchmark": StressProfile(
        name="benchmark",
        steady_duration_s=5.0,
        peak_duration_s=4.0,
        burst_duration_s=2.0,
        burst_catchup_limit_s=4.0,
        full_day_preload=SPEC_FULL_DAY_PRELOAD,  # Full 50,000 preload
        full_day_probe_trades=2_000,
        ui_kill_trades=2_000,
        sigkill_phase1=600,
        sigkill_phase2=300,
        soak_duration_s=0.0,  # Batch soak -> full_spec_duration_tested == False
        soak_batches=12,
        soak_batch_trades=5_000,
        soak_rate_rps=SPEC_STEADY_RPS,
        drain_timeout_s=30.0,
    ),
    "ci": StressProfile(
        name="ci",
        steady_duration_s=1.5,
        peak_duration_s=1.5,
        burst_duration_s=0.6,
        burst_catchup_limit_s=1.2,
        full_day_preload=3_000,
        full_day_probe_trades=600,
        ui_kill_trades=1_200,
        sigkill_phase1=400,
        sigkill_phase2=200,
        soak_duration_s=0.0,  # Batch soak -> full_spec_duration_tested == False
        soak_batches=6,
        soak_batch_trades=1_500,
        soak_rate_rps=SPEC_STEADY_RPS,
        drain_timeout_s=15.0,
    ),
}


def make_adapter(
    target: str,
    root_dir: Path,
    day: str,
    *,
    kp1_cmd: list[str] | None = None,
    main_persist_interval_s: float = 2.0,
) -> BaseRecorderAdapter:
    t = target.strip().lower()
    if t == "current_main":
        return CurrentMainAdapter(root_dir, day, persist_interval_s=main_persist_interval_s)
    if t == "calibration_clean":
        return CalibrationCleanAdapter(root_dir, day)
    if t == "kp1":
        if not kp1_cmd:
            raise ValueError("--kp1-cmd is required when --target kp1 is selected")
        return KP1SubprocessAdapter(root_dir, day, cmd=kp1_cmd)
    raise ValueError(f"Unsupported target: {target!r}")


def _run_paced_rate_stream(
    adapter: BaseRecorderAdapter,
    *,
    target_rps: int,
    duration_s: float,
    day: str,
    base_ns: int,
    stream_prefix: str,
    drain_timeout_s: float,
    large_order_rate: float = SPEC_DEFAULT_LARGE_ORDER_RATE,
    ui_poll_every_trades: int = 0,
) -> dict[str, Any]:
    """Feed paired synthetic quotes + mixed 5% large / 95% small trades and measure true disk readability latency."""
    total_trades = max(1, int(round(target_rps * duration_s)))
    gen = SyntheticStreamGenerator(
        day=day,
        base_ns=base_ns,
        large_order_rate=large_order_rate,
        stream_prefix=stream_prefix,
    )
    sent_keys: list[str] = []
    no_q_keys: list[str] = []
    quotes_sent = 0
    large_sent = 0
    small_sent = 0
    ui_poll_ms_total = 0.0
    max_lag_s = 0.0

    t_start = time.perf_counter()
    for i in range(total_trades):
        scheduled = t_start + (i / float(target_rps))
        now = time.perf_counter()
        if scheduled > now:
            if (scheduled - now) >= 0.0005:
                time.sleep(scheduled - now)
        else:
            lag = now - scheduled
            if lag > max_lag_s:
                max_lag_s = lag

        qs, tr = gen.next_pair()
        for q in qs:
            adapter.ingest_quote(q)
            quotes_sent += 1
        sent_keys.append(tr.event_key)
        if tr.is_large:
            large_sent += 1
        else:
            small_sent += 1
        if tr.expect_missing_quote:
            no_q_keys.append(tr.event_key)
        adapter.ingest_trade(tr)

        if ui_poll_every_trades > 0 and i > 0 and (i % ui_poll_every_trades == 0):
            ui_poll_ms_total += adapter.ui_overhead_tick()

    # Wait until every sent trade is actually readable in the hourly JSONL file (with explicit timeout!)
    latencies_ms, drain_timed_out = adapter.drain_and_latencies(sent_keys, timeout_s=drain_timeout_s)
    total_elapsed_s = time.perf_counter() - t_start
    end_lag_s = max(0.0, total_elapsed_s - duration_s)
    if end_lag_s > max_lag_s:
        max_lag_s = end_lag_s

    ver = verify_zero_loss(
        adapter.ocim01_dir, day, sent_keys, expected_no_quote_keys=no_q_keys
    )
    return {
        "target_rps": target_rps,
        "planned_duration_s": round(duration_s, 3),
        "actual_elapsed_s": round(total_elapsed_s, 3),
        "achieved_rps": round(total_trades / max(total_elapsed_s, 1e-6), 1),
        "trades_sent": total_trades,
        "large_trades_sent": large_sent,
        "small_trades_sent": small_sent,
        "large_ratio": round(large_sent / total_trades, 4),
        "quotes_sent": quotes_sent,
        "end_lag_s": round(end_lag_s, 3),
        "max_lag_s": round(max_lag_s, 3),
        "drain_timed_out": drain_timed_out,
        "ui_poll_overhead_ms": round(ui_poll_ms_total, 2),
        "write_latency_ms": {
            "count": len(latencies_ms),
            "p50": percentile(latencies_ms, 50),
            "p95": percentile(latencies_ms, 95),
            "p99": percentile(latencies_ms, 99),
            "max": round(max(latencies_ms), 3) if latencies_ms else None,
        },
        "verification": ver,
    }


def test_1_steady_flow(
    adapter_factory: Callable[[Path, str], BaseRecorderAdapter],
    profile: StressProfile,
    day: str | None = None,
    base_ns: int | None = None,
) -> dict[str, Any]:
    """测试 1 · 平时流量：1,000 笔/秒，持续 30 分钟不落后（恒定 lag <= 1.0s，速率 >= 99%），0 丢行。"""
    eff_day, eff_ns = current_et_session_anchor()
    if day:
        eff_day = str(day)[:10]
    if base_ns is not None:
        eff_ns = int(base_ns)

    with tempfile.TemporaryDirectory(prefix="kp2_t1_steady_") as td:
        ad = adapter_factory(Path(td) / "live_window", eff_day)
        try:
            ui_every = 1000 if ad.coupled_ui_and_recorder else 0
            m = _run_paced_rate_stream(
                ad,
                target_rps=SPEC_STEADY_RPS,
                duration_s=profile.steady_duration_s,
                day=eff_day,
                base_ns=eff_ns,
                stream_prefix="t1",
                drain_timeout_s=profile.drain_timeout_s,
                ui_poll_every_trades=ui_every,
            )
        finally:
            ad.close()

    min_rps = SPEC_STEADY_RPS * SPEC_STEADY_MIN_RATE_RATIO  # 990.0 trades/s
    reasons = []
    if m["drain_timed_out"]:
        reasons.append(f"DRAIN_TIMED_OUT:{profile.drain_timeout_s}s")
    if not m["verification"]["zero_loss_ok"]:
        reasons.append(f"DATA_LOSS_OR_CORRUPT:missing={m['verification']['missing_count']}")
    if m["end_lag_s"] > SPEC_STEADY_MAX_LAG_S or m["max_lag_s"] > SPEC_STEADY_MAX_LAG_S:
        reasons.append(f"LAG_EXCEEDED:end={m['end_lag_s']}s,max={m['max_lag_s']}s>{SPEC_STEADY_MAX_LAG_S}s")
    if m["achieved_rps"] < min_rps:
        reasons.append(f"RATE_BELOW_99PCT:{m['achieved_rps']}<{min_rps:.1f}")
    passed = len(reasons) == 0
    full_tested = bool(
        profile.steady_duration_s >= SPEC_STEADY_DURATION_S
        and m["actual_elapsed_s"] >= SPEC_STEADY_DURATION_S * 0.99
    )
    return {
        "test_id": "T1_STEADY_FLOW",
        "name_zh": "平时流量",
        "criteria": f"{SPEC_STEADY_RPS:,} 笔/秒（达标 >= 99% 即 {min_rps:.0f}/s，恒定落后 <= {SPEC_STEADY_MAX_LAG_S}s），持续 30 分钟（本档 {profile.steady_duration_s}s），0 丢行",
        "full_spec_duration_tested": full_tested,
        "passed": passed,
        "verdict_zh": "合格" if passed else "不合格",
        "failure_reasons": reasons,
        "metrics": m,
    }


def test_2_open_peak(
    adapter_factory: Callable[[Path, str], BaseRecorderAdapter],
    profile: StressProfile,
    day: str | None = None,
    base_ns: int | None = None,
) -> dict[str, Any]:
    """测试 2 · 开盘高峰：3,000 笔/秒，持续 15 分钟，99% 在 20 毫秒内文件可读，0 丢行。"""
    eff_day, eff_ns = current_et_session_anchor()
    if day:
        eff_day = str(day)[:10]
    if base_ns is not None:
        eff_ns = int(base_ns)

    with tempfile.TemporaryDirectory(prefix="kp2_t2_peak_") as td:
        ad = adapter_factory(Path(td) / "live_window", eff_day)
        try:
            ui_every = 3000 if ad.coupled_ui_and_recorder else 0
            m = _run_paced_rate_stream(
                ad,
                target_rps=SPEC_PEAK_RPS,
                duration_s=profile.peak_duration_s,
                day=eff_day,
                base_ns=eff_ns,
                stream_prefix="t2",
                drain_timeout_s=profile.drain_timeout_s,
                ui_poll_every_trades=ui_every,
            )
        finally:
            ad.close()

    p99 = m["write_latency_ms"]["p99"]
    reasons = []
    if m["drain_timed_out"]:
        reasons.append(f"DRAIN_TIMED_OUT:{profile.drain_timeout_s}s")
    if not m["verification"]["zero_loss_ok"]:
        reasons.append(f"DATA_LOSS_OR_CORRUPT:missing={m['verification']['missing_count']}")
    if p99 is None or p99 > SPEC_PEAK_P99_WRITE_MS:
        reasons.append(f"FILE_READABLE_P99_EXCEEDED:{p99}ms>{SPEC_PEAK_P99_WRITE_MS}ms")
    if m["achieved_rps"] < SPEC_PEAK_RPS * 0.90:
        reasons.append(f"THROUGHPUT_BELOW_PEAK:{m['achieved_rps']}<{SPEC_PEAK_RPS}")
    passed = len(reasons) == 0
    full_tested = bool(
        profile.peak_duration_s >= SPEC_PEAK_DURATION_S
        and m["actual_elapsed_s"] >= SPEC_PEAK_DURATION_S * 0.99
    )
    return {
        "test_id": "T2_OPEN_PEAK",
        "name_zh": "开盘高峰",
        "criteria": f"{SPEC_PEAK_RPS:,} 笔/秒，持续 15 分钟（本档 {profile.peak_duration_s}s），文件可读 p99 <= {SPEC_PEAK_P99_WRITE_MS:.0f} ms，0 丢行",
        "full_spec_duration_tested": full_tested,
        "passed": passed,
        "verdict_zh": "合格" if passed else "不合格",
        "failure_reasons": reasons,
        "metrics": m,
    }


def test_3_extreme_burst(
    adapter_factory: Callable[[Path, str], BaseRecorderAdapter],
    profile: StressProfile,
    day: str | None = None,
    base_ns: int | None = None,
) -> dict[str, Any]:
    """测试 3 · 极限冲击：10,000 笔/秒，持续 60 秒；可暂缓，0 丢行，2 分钟内追上。"""
    eff_day, eff_ns = current_et_session_anchor()
    if day:
        eff_day = str(day)[:10]
    if base_ns is not None:
        eff_ns = int(base_ns)

    with tempfile.TemporaryDirectory(prefix="kp2_t3_burst_") as td:
        ad = adapter_factory(Path(td) / "live_window", eff_day)
        try:
            drain_t = max(profile.drain_timeout_s, profile.burst_catchup_limit_s * 2.0)
            m = _run_paced_rate_stream(
                ad,
                target_rps=SPEC_BURST_RPS,
                duration_s=profile.burst_duration_s,
                day=eff_day,
                base_ns=eff_ns,
                stream_prefix="t3",
                drain_timeout_s=drain_t,
                ui_poll_every_trades=0,
            )
        finally:
            ad.close()

    catchup_s = m["end_lag_s"]
    projected_60s_total_s = (SPEC_BURST_RPS * SPEC_BURST_DURATION_S) / max(m["achieved_rps"], 1.0)
    projected_60s_catchup_s = round(max(0.0, projected_60s_total_s - SPEC_BURST_DURATION_S), 2)
    m["catchup_s"] = catchup_s
    m["catchup_limit_s"] = profile.burst_catchup_limit_s
    m["projected_60s_catchup_s"] = projected_60s_catchup_s

    reasons = []
    if m["drain_timed_out"]:
        reasons.append(f"DRAIN_TIMED_OUT")
    if not m["verification"]["zero_loss_ok"]:
        reasons.append(f"DATA_LOSS_OR_CORRUPT:missing={m['verification']['missing_count']}")
    if catchup_s > profile.burst_catchup_limit_s:
        reasons.append(
            f"CATCHUP_TOO_SLOW:{catchup_s:.2f}s>{profile.burst_catchup_limit_s:.2f}s"
            f"(projected_60s_catchup={projected_60s_catchup_s}s)"
        )
    passed = len(reasons) == 0
    full_tested = bool(
        profile.burst_duration_s >= SPEC_BURST_DURATION_S
        and m["actual_elapsed_s"] >= SPEC_BURST_DURATION_S * 0.99
    )
    return {
        "test_id": "T3_EXTREME_BURST",
        "name_zh": "极限冲击",
        "criteria": f"{SPEC_BURST_RPS:,} 笔/秒，持续 60 秒（本档 {profile.burst_duration_s}s），0 丢行，追平 <= {profile.burst_catchup_limit_s:.1f}s（满档 <= 120s）",
        "full_spec_duration_tested": full_tested,
        "passed": passed,
        "verdict_zh": "合格" if passed else "不合格",
        "failure_reasons": reasons,
        "metrics": m,
    }


def test_4_full_day_50k(
    adapter_factory: Callable[[Path, str], BaseRecorderAdapter],
    profile: StressProfile,
    day: str | None = None,
    base_ns: int | None = None,
) -> dict[str, Any]:
    """测试 4 · 全天数据：已有 5 万笔大单时，混合流（5% 大单 / 95% 小单）速度与刚开盘一样，0 丢行。"""
    eff_day, eff_ns = current_et_session_anchor()
    if day:
        eff_day = str(day)[:10]
    if base_ns is not None:
        eff_ns = int(base_ns)

    with tempfile.TemporaryDirectory(prefix="kp2_t4_50k_") as td:
        ad = adapter_factory(Path(td) / "live_window", eff_day)
        probe_gen_a = SyntheticStreamGenerator(day=eff_day, base_ns=eff_ns, large_order_rate=SPEC_DEFAULT_LARGE_ORDER_RATE, stream_prefix="t4a")
        preload_gen = SyntheticStreamGenerator(day=eff_day, base_ns=eff_ns, large_order_rate=1.0, stream_prefix="t4pre")
        probe_gen_c = SyntheticStreamGenerator(day=eff_day, base_ns=eff_ns, large_order_rate=SPEC_DEFAULT_LARGE_ORDER_RATE, stream_prefix="t4c")

        sent_keys: list[str] = []
        no_q_keys: list[str] = []
        probe_n = profile.full_day_probe_trades
        preload_n = profile.full_day_preload
        drain_timed_out = False

        try:
            # Phase A: fresh open mixed-stream speed
            a_keys = []
            t0 = time.perf_counter()
            for i in range(probe_n):
                qs, tr = probe_gen_a.next_pair()
                for q in qs:
                    ad.ingest_quote(q)
                ad.ingest_trade(tr)
                a_keys.append(tr.event_key)
                sent_keys.append(tr.event_key)
                if tr.expect_missing_quote:
                    no_q_keys.append(tr.event_key)
                if ad.coupled_ui_and_recorder and i == probe_n // 2:
                    ad.ui_overhead_tick()
            _, to_a = ad.drain_and_latencies(a_keys, timeout_s=profile.drain_timeout_s)
            open_s = time.perf_counter() - t0
            open_rps = probe_n / max(open_s, 1e-6)

            # Phase B: preload 50,000 genuine large orders
            pre_keys = []
            t_pre0 = time.perf_counter()
            for _ in range(preload_n):
                qs, tr = preload_gen.next_pair()
                for q in qs:
                    ad.ingest_quote(q)
                ad.ingest_trade(tr)
                pre_keys.append(tr.event_key)
                sent_keys.append(tr.event_key)
                if tr.expect_missing_quote:
                    no_q_keys.append(tr.event_key)
            _, to_pre = ad.drain_and_latencies(pre_keys, timeout_s=max(profile.drain_timeout_s, 60.0))
            preload_s = time.perf_counter() - t_pre0

            # Phase C: mixed-stream speed AFTER 50,000 large orders
            c_keys = []
            t1 = time.perf_counter()
            ui_ms_at_50k = 0.0
            for i in range(probe_n):
                qs, tr = probe_gen_c.next_pair()
                for q in qs:
                    ad.ingest_quote(q)
                ad.ingest_trade(tr)
                c_keys.append(tr.event_key)
                sent_keys.append(tr.event_key)
                if tr.expect_missing_quote:
                    no_q_keys.append(tr.event_key)
                if ad.coupled_ui_and_recorder and i == probe_n // 2:
                    ui_ms_at_50k += ad.ui_overhead_tick()
            _, to_c = ad.drain_and_latencies(c_keys, timeout_s=profile.drain_timeout_s)
            late_s = time.perf_counter() - t1
            late_rps = probe_n / max(late_s, 1e-6)
            rss_after_mb = round(ad.memory_bytes() / (1024 * 1024), 2)
            drain_timed_out = bool(to_a or to_pre or to_c)
        finally:
            ad.close()
        ver = verify_zero_loss(ad.ocim01_dir, eff_day, sent_keys, expected_no_quote_keys=no_q_keys)

    slowdown_ratio = round(late_s / max(open_s, 1e-6), 3)
    reasons = []
    if drain_timed_out:
        reasons.append("DRAIN_TIMED_OUT")
    if not ver["zero_loss_ok"]:
        reasons.append(f"DATA_LOSS_OR_CORRUPT:missing={ver['missing_count']}")
    if slowdown_ratio > SPEC_FULL_DAY_SPEED_RATIO_MAX:
        reasons.append(
            f"DEGRADED_AT_{preload_n}:slowdown_ratio={slowdown_ratio}x>{SPEC_FULL_DAY_SPEED_RATIO_MAX}x"
            f"(open={open_rps:.0f}/s->late={late_rps:.0f}/s)"
        )
    if late_rps < SPEC_STEADY_RPS:
        reasons.append(f"LATE_RPS_BELOW_STEADY:{late_rps:.0f}<{SPEC_STEADY_RPS}")
    passed = len(reasons) == 0
    return {
        "test_id": "T4_FULL_DAY_50K",
        "name_zh": "全天数据（5万笔大单）",
        "criteria": f"已有 {preload_n:,} 笔大单后混合流速度不退化（<= {SPEC_FULL_DAY_SPEED_RATIO_MAX}x）且 >= {SPEC_STEADY_RPS:,}/s，0 丢行",
        "full_spec_duration_tested": preload_n >= SPEC_FULL_DAY_PRELOAD,
        "passed": passed,
        "verdict_zh": "合格" if passed else "不合格",
        "failure_reasons": reasons,
        "metrics": {
            "preload_large_trades": preload_n,
            "preload_elapsed_s": round(preload_s, 3),
            "probe_trades": probe_n,
            "open_elapsed_s": round(open_s, 3),
            "open_rps": round(open_rps, 1),
            "late_elapsed_s": round(late_s, 3),
            "late_rps": round(late_rps, 1),
            "slowdown_ratio": slowdown_ratio,
            "ui_poll_at_50k_ms": round(ui_ms_at_50k, 2),
            "rss_after_mb": rss_after_mb,
            "drain_timed_out": drain_timed_out,
            "verification": ver,
        },
    }


def test_5_ui_killed(
    target_name: str,
    profile: StressProfile,
    repo_root: Path,
    *,
    kp1_cmd: list[str] | None = None,
    day: str | None = None,
) -> dict[str, Any]:
    """测试 5 · 关掉画面：真正强杀画面进程并比较关画面前后录制速度，0 丢行。"""
    m = run_ui_kill_subprocess_experiment(
        target_name,
        repo_root,
        kp1_cmd=kp1_cmd,
        trades_count=profile.ui_kill_trades,
        day=day,
        min_speed_ratio=SPEC_UI_KILL_MIN_SPEED_RATIO,
        drain_timeout_s=profile.drain_timeout_s,
    )
    reasons = []
    if not m["ui_killed_confirmed"]:
        reasons.append("UI_PROCESS_NOT_KILLED")
    if not m["recorder_survived_ui_kill"]:
        reasons.append("RECORDER_DIED_WITH_UI:single_process_coupling")
    if m["speed_ratio"] < SPEC_UI_KILL_MIN_SPEED_RATIO:
        reasons.append(
            f"SPEED_DROPPED_AFTER_UI_KILL:before={m['rps_before_ui_kill']}/s,after={m['rps_after_ui_kill']}/s,ratio={m['speed_ratio']}"
        )
    if m["missing_vs_target"] > 0:
        reasons.append(f"DROPPED_AFTER_UI_KILL:missing={m['missing_vs_target']}/{m['target_trades']}")
    passed = len(reasons) == 0
    return {
        "test_id": "T5_UI_KILLED",
        "name_zh": "关掉画面",
        "criteria": f"强杀独立画面进程后录制存活、前后速度比 >= {SPEC_UI_KILL_MIN_SPEED_RATIO}、行数 0 丢失",
        "full_spec_duration_tested": True,
        "passed": passed,
        "verdict_zh": "合格" if passed else "不合格",
        "failure_reasons": reasons,
        "metrics": m,
    }


def test_6_recorder_sigkill(
    target_name: str,
    profile: StressProfile,
    repo_root: Path,
    *,
    kp1_cmd: list[str] | None = None,
    day: str | None = None,
) -> dict[str, Any]:
    """测试 6 · 强行关掉录制器：确认已有数据写盘后强关，注入无换行残缺尾行，重启 <= 60s 恢复且已写盘 0 丢失。"""
    m = run_recorder_sigkill_experiment(
        target_name,
        repo_root,
        kp1_cmd=kp1_cmd,
        phase1_trades=profile.sigkill_phase1,
        phase2_trades=profile.sigkill_phase2,
        recovery_limit_s=SPEC_RECOVERY_MAX_S,
        drain_timeout_s=profile.drain_timeout_s,
        day=day,
    )
    reasons = []
    if not m["confirmed_on_disk_before_kill"]:
        reasons.append(
            f"NO_DATA_CONFIRMED_ON_DISK_BEFORE_KILL:confirmed={m['p1_confirmed_on_disk_before_kill']}<{m['min_disk_rows_required_before_kill']}"
        )
    if m["flushed_rows_missing_after_kill"] > 0:
        reasons.append(f"CONFIRMED_DISK_ROWS_LOST_ON_KILL:{m['flushed_rows_missing_after_kill']}")
    if m["restart_error"]:
        reasons.append(f"RESTART_FAILED:{m['restart_error'][:160]}")
    if m["restart_recovery_s"] > SPEC_RECOVERY_MAX_S:
        reasons.append(f"RECOVERY_EXCEEDED_60S:{m['restart_recovery_s']}s")
    if m["p2_drain_timed_out"]:
        reasons.append("PHASE2_DRAIN_TIMED_OUT")
    if m["final_missing_from_confirmed_plus_p2"] > 0:
        reasons.append(f"POST_RESTART_ROWS_MISSING:{m['final_missing_from_confirmed_plus_p2']}")
    if m["corrupt_non_tail_lines"] > 0:
        reasons.append(f"NO_NEWLINE_TAIL_CORRUPTED_POST_RESTART_ROW:{m['corrupt_non_tail_lines']}")
    passed = len(reasons) == 0
    return {
        "test_id": "T6_RECORDER_SIGKILL",
        "name_zh": "强行关掉录制器",
        "criteria": f"确认已有数据写盘后强关、注入无换行残缺尾行、重启 <= {SPEC_RECOVERY_MAX_S:.0f}s 恢复且已写盘 + 新写入 0 丢失",
        "full_spec_duration_tested": True,
        "passed": passed,
        "verdict_zh": "合格" if passed else "不合格",
        "failure_reasons": reasons,
        "metrics": m,
    }


def test_7_soak_memory(
    adapter_factory: Callable[[Path, str], BaseRecorderAdapter],
    profile: StressProfile,
    day: str | None = None,
    base_ns: int | None = None,
) -> dict[str, Any]:
    """测试 7 · 连续 6.5 小时：spec 档按真实墙钟跑满 6.5 小时；没跑满绝不标 full_spec_duration_tested。"""
    eff_day, eff_ns = current_et_session_anchor()
    if day:
        eff_day = str(day)[:10]
    if base_ns is not None:
        eff_ns = int(base_ns)

    with tempfile.TemporaryDirectory(prefix="kp2_t7_soak_") as td:
        ad = adapter_factory(Path(td) / "live_window", eff_day)
        gen = SyntheticStreamGenerator(day=eff_day, base_ns=eff_ns, large_order_rate=SPEC_DEFAULT_LARGE_ORDER_RATE, stream_prefix="t7")
        sent_keys: list[str] = []
        no_q_keys: list[str] = []
        rss_samples: list[tuple[float, float]] = []
        batch_rss_mb: list[float] = []
        large_sent = 0
        small_sent = 0
        drain_timed_out = False

        gc.collect()
        t0 = time.monotonic()
        rss_start = ad.memory_bytes()
        peak_rss = rss_start
        try:
            if profile.soak_duration_s > 0:
                # Genuine wall-clock soak (e.g. 6.5 hours in --profile spec)
                target_end = t0 + profile.soak_duration_s
                sample_every_s = min(60.0, max(1.0, profile.soak_duration_s / 12.0))
                next_sample = t0 + sample_every_s
                pace_rps = max(1, int(profile.soak_rate_rps))
                sent_total = 0
                while time.monotonic() < target_end:
                    # Send 1-second slice paced at `pace_rps`
                    slice_start = time.monotonic()
                    slice_keys = []
                    for _ in range(min(pace_rps, 500)):
                        qs, tr = gen.next_pair()
                        for q in qs:
                            ad.ingest_quote(q)
                        ad.ingest_trade(tr)
                        sent_keys.append(tr.event_key)
                        slice_keys.append(tr.event_key)
                        if tr.is_large:
                            large_sent += 1
                        else:
                            small_sent += 1
                        if tr.expect_missing_quote:
                            no_q_keys.append(tr.event_key)
                        sent_total += 1
                    ad.flush()
                    now_m = time.monotonic()
                    if now_m >= next_sample:
                        gc.collect()
                        cur_rss = ad.memory_bytes()
                        peak_rss = max(peak_rss, cur_rss)
                        rss_samples.append((now_m - t0, float(cur_rss)))
                        batch_rss_mb.append(round(cur_rss / (1024 * 1024), 2))
                        next_sample = now_m + sample_every_s
                    sleep_s = (len(slice_keys) / float(pace_rps)) - (time.monotonic() - slice_start)
                    if sleep_s > 0.001:
                        time.sleep(min(sleep_s, max(0.0, target_end - time.monotonic())))
                _, drain_timed_out = ad.drain_and_latencies(sent_keys, timeout_s=profile.drain_timeout_s)
            else:
                # Batch-driven scaled soak (benchmark / ci) -> full_spec_duration_tested MUST stay False
                for _ in range(profile.soak_batches):
                    batch_keys = []
                    for _ in range(profile.soak_batch_trades):
                        qs, tr = gen.next_pair()
                        for q in qs:
                            ad.ingest_quote(q)
                        ad.ingest_trade(tr)
                        sent_keys.append(tr.event_key)
                        batch_keys.append(tr.event_key)
                        if tr.is_large:
                            large_sent += 1
                        else:
                            small_sent += 1
                        if tr.expect_missing_quote:
                            no_q_keys.append(tr.event_key)
                    _, to_b = ad.drain_and_latencies(batch_keys, timeout_s=profile.drain_timeout_s)
                    drain_timed_out = drain_timed_out or to_b
                    gc.collect()
                    elapsed = time.monotonic() - t0
                    cur_rss = ad.memory_bytes()
                    peak_rss = max(peak_rss, cur_rss)
                    rss_samples.append((elapsed, float(cur_rss)))
                    batch_rss_mb.append(round(cur_rss / (1024 * 1024), 2))
        finally:
            ad.close()
        total_s = time.monotonic() - t0
        ver = verify_zero_loss(ad.ocim01_dir, eff_day, sent_keys, expected_no_quote_keys=no_q_keys)

    total_trades = len(sent_keys)
    half = max(1, len(rss_samples) // 2)
    second_half = rss_samples[half:]
    rss_mid = second_half[0][1] if second_half else rss_start
    rss_end = rss_samples[-1][1] if rss_samples else rss_start
    delta_second_half_mb = round((rss_end - rss_mid) / (1024 * 1024), 2)
    trades_second_half = max(1, total_trades // 2)
    mb_per_100k_trades = round((delta_second_half_mb / trades_second_half) * 100_000.0, 2)
    projected_6_5h_rss_mb = round((rss_end / (1024 * 1024)) + max(0.0, mb_per_100k_trades * 5.0), 2)
    slope_mb_h = linear_slope_mb_per_hour(second_half)
    peak_rss_mb = round(peak_rss / (1024 * 1024), 2)
    limit_mb = round(MEM_LIMIT_RECORDER_BYTES / (1024 * 1024), 1)
    # ONLY True when genuine 6.5 wall-clock hours actually elapsed!
    full_tested = bool(total_s >= SPEC_SOAK_DURATION_S * 0.99)

    reasons = []
    if drain_timed_out:
        reasons.append("DRAIN_TIMED_OUT")
    if not ver["zero_loss_ok"]:
        reasons.append(f"DATA_LOSS_OR_CORRUPT:missing={ver['missing_count']}")
    if peak_rss > MEM_LIMIT_RECORDER_BYTES:
        reasons.append(f"PEAK_RSS_EXCEEDED:{peak_rss_mb}MB>{limit_mb}MB")
    if mb_per_100k_trades > 25.0 or projected_6_5h_rss_mb > limit_mb:
        reasons.append(
            f"UNBOUNDED_MEMORY_GROWTH:second_half_delta=+{delta_second_half_mb}MB,"
            f"rate={mb_per_100k_trades}MB/100k_trades,projected_6.5h={projected_6_5h_rss_mb}MB(limit={limit_mb}MB)"
        )
    passed = len(reasons) == 0
    return {
        "test_id": "T7_SOAK_6_5H_MEMORY",
        "name_zh": "连续 6.5 小时内存稳定",
        "criteria": f"录制器峰值 <= {limit_mb} MB（0.7 GB）且稳态不持续上涨（需真实跑满 {SPEC_SOAK_HOURS}h 方可标 full_spec_duration_tested）",
        "full_spec_duration_tested": full_tested,
        "passed": passed,
        "verdict_zh": "合格" if passed else "不合格",
        "failure_reasons": reasons,
        "metrics": {
            "total_trades_streamed": total_trades,
            "large_trades_sent": large_sent,
            "small_trades_sent": small_sent,
            "elapsed_s": round(total_s, 3),
            "rss_start_mb": round(rss_start / (1024 * 1024), 2),
            "rss_peak_mb": peak_rss_mb,
            "rss_end_mb": round(rss_end / (1024 * 1024), 2),
            "recorder_limit_mb": limit_mb,
            "ui_limit_mb": round(MEM_LIMIT_UI_BYTES / (1024 * 1024), 1),
            "gateway_limit_mb": round(MEM_LIMIT_GATEWAY_BYTES / (1024 * 1024), 1),
            "second_half_delta_mb": delta_second_half_mb,
            "growth_mb_per_100k_trades": mb_per_100k_trades,
            "projected_6_5h_500k_rss_mb": projected_6_5h_rss_mb,
            "wall_slope_mb_per_hour": slope_mb_h,
            "batch_rss_mb_series": batch_rss_mb,
            "drain_timed_out": drain_timed_out,
            "verification": ver,
        },
    }


def diagnose_main_compress_shard_race() -> dict[str, Any]:
    """Bonus diagnostic reproducing the Issue #407 `live_record_io.compress_finished_shard` data-loss race on `main`."""
    from quant_lab.live_record_io import append_day_records, compress_finished_shard

    past_day = "2026-12-28"
    with tempfile.TemporaryDirectory(prefix="kp2_compress_race_") as td:
        ocim_dir = Path(td) / "ocim01"
        gen = SyntheticStreamGenerator(day=past_day, base_ns=1_798_468_200_000_000_000, stream_prefix="race")
        all_keys: list[str] = []
        seed_rows = []
        for _ in range(400):
            _, tr = gen.next_pair()
            all_keys.append(tr.event_key)
            seed_rows.append({"event_key": tr.event_key, "execution_ts": tr.execution_ts, "symbol": tr.symbol, "price": tr.price, "size": tr.size})
        append_day_records(ocim_dir, past_day, seed_rows)

        stop = threading.Event()
        err: list[str] = []

        def appender():
            try:
                for _ in range(25):
                    batch = []
                    for _ in range(40):
                        _, tr = gen.next_pair()
                        all_keys.append(tr.event_key)
                        batch.append({"event_key": tr.event_key, "execution_ts": tr.execution_ts, "symbol": tr.symbol, "price": tr.price, "size": tr.size})
                    append_day_records(ocim_dir, past_day, batch)
            except Exception as exc:
                err.append(str(exc))
            finally:
                stop.set()

        t = threading.Thread(target=appender)
        t.start()
        compress_calls = 0
        while not stop.is_set():
            compress_finished_shard(ocim_dir, past_day, "09")
            compress_calls += 1
        t.join(timeout=10.0)
        compress_finished_shard(ocim_dir, past_day, "09")

        scan = scan_ocim01_day(ocim_dir, past_day)
        missing = len(set(all_keys) - set(scan["records_by_key"].keys()))
        return {
            "diagnostic": "live_record_io_compress_finished_shard_race",
            "sent_unique": len(set(all_keys)),
            "file_unique": scan["unique_event_keys"],
            "duplicate_lines": scan["duplicate_lines"],
            "lost_rows": missing,
            "compress_calls": compress_calls,
            "race_reproduced": missing > 0,
            "errors": err,
        }


def run_kp2_suite(
    *,
    target: str,
    profile_name: str = "benchmark",
    repo_root: Path,
    kp1_cmd: list[str] | None = None,
    include_compress_race: bool = True,
) -> dict[str, Any]:
    """Run all 7 KP2 criteria on `target` under `profile_name` and return structured report."""
    if profile_name not in PROFILES:
        raise ValueError(f"Unknown profile {profile_name!r}; expected one of {list(PROFILES)}")
    profile = PROFILES[profile_name]

    def _factory(root_dir: Path, day: str) -> BaseRecorderAdapter:
        return make_adapter(target, root_dir, day, kp1_cmd=kp1_cmd)

    results = [
        test_1_steady_flow(_factory, profile),
        test_2_open_peak(_factory, profile),
        test_3_extreme_burst(_factory, profile),
        test_4_full_day_50k(_factory, profile),
        test_5_ui_killed(target, profile, repo_root, kp1_cmd=kp1_cmd),
        test_6_recorder_sigkill(target, profile, repo_root, kp1_cmd=kp1_cmd),
        test_7_soak_memory(_factory, profile),
    ]
    passed_count = sum(1 for r in results if r["passed"])
    failed_ids = [r["test_id"] for r in results if not r["passed"]]
    overall_passed = (passed_count == len(results))
    all_full_spec = all(bool(r["full_spec_duration_tested"]) for r in results)

    out: dict[str, Any] = {
        "kp2_version": KP2_VERSION,
        "module": MODULE_ID,
        "production_weight": PRODUCTION_WEIGHT,
        "target": target,
        "profile": profile.name,
        "full_spec_duration_tested": all_full_spec,
        "overall_passed": overall_passed,
        "overall_verdict_zh": "全部合格" if overall_passed else "不合格（存在卡顿/丢行/内存超标项）",
        "passed_count": passed_count,
        "total_tests": len(results),
        "failed_tests": failed_ids,
        "tests": results,
    }
    if include_compress_race and target == "current_main":
        out["bonus_main_compress_race"] = diagnose_main_compress_shard_race()
    return out


def render_kp2_markdown(report: dict[str, Any]) -> str:
    """Render concise Chinese Markdown benchmark report for PR / Issue #408."""
    L: list[str] = [
        f"# KP2 大数据流压力测试报告（目标：`{report['target']}` · 档位：`{report['profile']}`）",
        "",
        f"> 模块：`{report['module']}` · 工具版本：`{report['kp2_version']}` · `PRODUCTION_WEIGHT = {report['production_weight']}`",
        f"> 总评：**{report['overall_verdict_zh']}**（通过 `{report['passed_count']} / {report['total_tests']}`；`full_spec_duration_tested = {report['full_spec_duration_tested']}`；失败项：`{', '.join(report['failed_tests']) or '无'}`）",
        f"> 数据声明：100% 合成期权成交（约 5% 大单 + 95% 小单混合）+ 同步报价（含缺报价 `?` 样本），仅写临时目录，不触碰真实录制文件。",
        "",
        "## 一、7 项标准逐项成绩",
        "",
        "| 测试项 | 结论 | 实际测量数据 | 失败/不合格原因 |",
        "|---|---|---|---|",
    ]
    for r in report["tests"]:
        m = r["metrics"]
        tid = r["test_id"]
        if tid in {"T1_STEADY_FLOW", "T2_OPEN_PEAK", "T3_EXTREME_BURST"}:
            v = m["verification"]
            wl = m["write_latency_ms"]
            num_str = (
                f"实测 {m['achieved_rps']:,.0f} 笔/s（送入 {v['sent_count']:,}[大单 {m['large_trades_sent']:,}/小单 {m['small_trades_sent']:,}] + {m['quotes_sent']:,} 报价，"
                f"文件去重 {v['file_unique_count']:,}，重复行 {v['duplicate_lines']:,}，缺 {v['missing_count']}）；"
                f"文件可读延迟 p50={wl['p50']}ms / p99={wl['p99']}ms；落后 end={m['end_lag_s']}s / max={m['max_lag_s']}s"
            )
            if tid == "T3_EXTREME_BURST":
                num_str += f"（折算 60s 满冲击需追平 {m['projected_60s_catchup_s']}s）"
        elif tid == "T4_FULL_DAY_50K":
            v = m["verification"]
            num_str = (
                f"预载 {m['preload_large_trades']:,} 笔大单后：开盘 {m['open_rps']:,.0f}/s → 5万笔后 {m['late_rps']:,.0f}/s"
                f"（退化 {m['slowdown_ratio']}x，画面轮询 {m['ui_poll_at_50k_ms']}ms，RSS {m['rss_after_mb']}MB，重复行 {v['duplicate_lines']}，缺 {v['missing_count']}）"
            )
        elif tid == "T5_UI_KILLED":
            num_str = (
                f"强杀画面={m['ui_killed_confirmed']}，录制存活={m['recorder_survived_ui_kill']}，"
                f"速度 前 {m['rps_before_ui_kill']:,.0f}/s → 后 {m['rps_after_ui_kill']:,.0f}/s（比值 {m['speed_ratio']}），"
                f"目标 {m['target_trades']:,} / 文件 {m['file_unique_count']:,}（重复行 {m['duplicate_lines']}，缺 {m['missing_vs_target']}）"
            )
        elif tid == "T6_RECORDER_SIGKILL":
            num_str = (
                f"强杀前确认落盘 {m['p1_confirmed_on_disk_before_kill']}（送入 {m['p1_sent_before_kill']}），强杀后缺失 {m['flushed_rows_missing_after_kill']}；"
                f"无换行残缺尾行注入={m['truncated_no_newline_tail_injected']}；重启恢复 {m['restart_recovery_s']}s；"
                f"最终文件 {m['final_file_unique_count']}（重复行 {m['duplicate_lines']}，非尾行损坏 {m['corrupt_non_tail_lines']}，缺 {m['final_missing_from_confirmed_plus_p2']}）"
            )
        else:
            v = m["verification"]
            num_str = (
                f"连续 {m['total_trades_streamed']:,} 笔（耗时 {m['elapsed_s']}s，full_spec={r['full_spec_duration_tested']}）："
                f"起始 {m['rss_start_mb']}MB → 峰值 {m['rss_peak_mb']}MB（上限 {m['recorder_limit_mb']}MB）；"
                f"后半段净增 +{m['second_half_delta_mb']}MB（{m['growth_mb_per_100k_trades']}MB/10万笔，推算 6.5h={m['projected_6_5h_500k_rss_mb']}MB）；"
                f"重复行 {v['duplicate_lines']}，缺 {v['missing_count']}"
            )
        badge = "✅ 合格" if r["passed"] else "❌ 不合格"
        reason_str = "；".join(r["failure_reasons"]) if r["failure_reasons"] else "—"
        L.append(f"| **{r['name_zh']}** (`{tid}`) | {badge} | {num_str} | {reason_str} |")

    if "bonus_main_compress_race" in report:
        br = report["bonus_main_compress_race"]
        L += [
            "",
            "## 二、附加诊断：`live_record_io.compress_finished_shard` 并发竞态复现",
            "",
            f"- 并发追加 + 压缩已结束小时分片（临时目录）：送入 `{br['sent_unique']}` 笔，最终文件保留 `{br['file_unique']}` 笔（重复行 `{br['duplicate_lines']}`），**丢失 `{br['lost_rows']}` 笔**（`race_reproduced = {br['race_reproduced']}`）。",
        ]

    L += [
        "",
        "仅供研究，不构成投资建议。",
        "",
    ]
    return "\n".join(L)
