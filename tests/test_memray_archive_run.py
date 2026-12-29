"""Memray wrapper for option-trades-store archive steps: fallback, reports, workflow wiring."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "memray_archive_run.py"
WORKFLOW = ROOT / ".github" / "workflows" / "option-trades-store.yml"
MEMRAY_PRESENT = bool(shutil.which("memray") or (Path.home() / ".local/bin/memray").is_file())


def _write_script(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def _run(args, env, cwd):
    merged = os.environ.copy()
    merged.update(
        {
            "MEMRAY_NATIVE": "0",
            "MEMRAY_AGGREGATE": "0",
            "MEMRAY_PREVIOUS_OOM": "0",
            "MEMRAY_TIGHT_AVAILABLE_BYTES": "1",
            "MEMRAY_TIGHT_FRACTION": "0",
        }
    )
    merged.update(env)
    if "PATH" not in env:
        merged["PATH"] = str(Path.home() / ".local/bin") + os.pathsep + merged.get("PATH", "")
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=cwd,
        env=merged,
        capture_output=True,
        text=True,
        check=False,
    )


def test_workflow_profiles_archive_steps_and_keeps_existing_guards():
    text = WORKFLOW.read_text(encoding="utf-8")
    script = SCRIPT.read_text(encoding="utf-8")
    assert "memray" in text
    assert "scripts/memray_archive_run.py" in text
    assert "memray_profile_native" in text
    assert "MEMRAY_NATIVE" in text
    assert "retention-days: 7" in text
    assert "GITHUB_STEP_SUMMARY" in script
    assert "memray-out/*.stats.txt" in text
    assert "memray-out/*.flamegraph.html" in text
    assert "MEMRAY_PROFILE" in text
    assert "--aggregate" in script
    assert "if: always()" in text
    upload = text.split("name: 上传内存分析", 1)[1].split("name: 存进私库", 1)[0]
    assert "if: always()" in upload
    summarize = text.split("name: 汇总内存峰值", 1)[1].split("name: 上传内存分析", 1)[0]
    assert "if: always()" in summarize
    # Default scheduled path must not turn native tracking on.
    assert "memray run --native" not in text
    assert "git add -A --sparse" in text
    assert "52428800" in text
    assert 'cron: "41 16,18,21 * * 1-5"' in text
    assert 'cron: "15 10-16 * * 1-5"' in text
    assert "cancel-in-progress: false" in text
    assert "option_trades_store.py" in text
    # Profiling artifacts must not be committed or mixed into the private archive push.
    assert "memray-out" not in text.split("name: 存进私库", 1)[1]


def test_profile_disabled_runs_script_without_reports(tmp_path):
    marker = tmp_path / "ran.txt"
    script = _write_script(tmp_path / "ok.py", f"from pathlib import Path\nPath({str(marker)!r}).write_text('ok')\n")
    out = tmp_path / "out"
    proc = _run(
        ["demo", str(script)],
        {"MEMRAY_PROFILE": "0", "MEMRAY_OUT_DIR": str(out), "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md")},
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    assert marker.read_text(encoding="utf-8") == "ok"
    assert not out.exists() or not list(out.glob("*.stats.txt"))


def test_missing_memray_falls_back_to_plain_python(tmp_path):
    marker = tmp_path / "ran.txt"
    script = _write_script(tmp_path / "ok.py", f"from pathlib import Path\nPath({str(marker)!r}).write_text('plain')\n")
    proc = _run(
        ["demo", str(script)],
        {
            "MEMRAY_PROFILE": "1",
            "MEMRAY_OUT_DIR": str(tmp_path / "out"),
            "PATH": "/usr/bin:/bin",
        },
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert marker.read_text(encoding="utf-8") == "plain"
    assert "unprofiled" in (proc.stdout + proc.stderr)


def test_archive_exit_code_is_preserved_when_profiling(tmp_path):
    if not MEMRAY_PRESENT:
        pytest.skip("memray is not installed")
    script = _write_script(tmp_path / "fail.py", "raise SystemExit(7)\n")
    proc = _run(
        ["failing", str(script)],
        {"MEMRAY_PROFILE": "1", "MEMRAY_OUT_DIR": str(tmp_path / "out")},
        tmp_path,
    )
    assert proc.returncode == 7
    # A real script failure must not be retried unprofiled.
    assert "falling back" not in (proc.stdout + proc.stderr)


@pytest.mark.skipif(not MEMRAY_PRESENT, reason="memray is not installed")
def test_default_profile_is_not_native(tmp_path):
    script = _write_script(tmp_path / "alloc.py", "blob = bytearray(200_000)\nprint(len(blob))\n")
    out = tmp_path / "out"
    proc = _run(["alloc", str(script)], {"MEMRAY_PROFILE": "1", "MEMRAY_OUT_DIR": str(out)}, tmp_path)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    peak = json.loads((out / "alloc.peak.json").read_text(encoding="utf-8"))
    assert peak["native"] is False
    assert peak["aggregate"] is False
    assert peak["peak_heap_bytes"] > 0


@pytest.mark.skipif(not MEMRAY_PRESENT, reason="memray is not installed")
def test_native_is_opt_in(tmp_path):
    script = _write_script(tmp_path / "alloc.py", "blob = bytearray(200_000)\nprint(len(blob))\n")
    out = tmp_path / "out"
    proc = _run(
        ["alloc", str(script)],
        {"MEMRAY_PROFILE": "1", "MEMRAY_NATIVE": "1", "MEMRAY_OUT_DIR": str(out)},
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    peak = json.loads((out / "alloc.peak.json").read_text(encoding="utf-8"))
    assert peak["native"] is True
    assert peak["aggregate"] is False


@pytest.mark.skipif(not MEMRAY_PRESENT, reason="memray is not installed")
def test_tight_memory_uses_aggregate_and_disables_native(tmp_path):
    script = _write_script(tmp_path / "alloc.py", "blob = bytearray(200_000)\nprint(len(blob))\n")
    out = tmp_path / "out"
    proc = _run(
        ["alloc", str(script)],
        {
            "MEMRAY_PROFILE": "1",
            "MEMRAY_NATIVE": "1",
            "MEMRAY_OUT_DIR": str(out),
            "MEMRAY_TIGHT_AVAILABLE_BYTES": str(1 << 60),
        },
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "low-overhead" in (proc.stdout + proc.stderr)
    peak = json.loads((out / "alloc.peak.json").read_text(encoding="utf-8"))
    assert peak["native"] is False
    assert peak["aggregate"] is True
    stats = (out / "alloc.stats.txt").read_text(encoding="utf-8")
    assert "aggregated capture" in stats
    assert (out / "alloc.flamegraph.html").is_file()


@pytest.mark.skipif(not MEMRAY_PRESENT, reason="memray is not installed")
def test_previous_oom_uses_aggregate(tmp_path):
    script = _write_script(tmp_path / "alloc.py", "print('ok')\n")
    out = tmp_path / "out"
    proc = _run(
        ["alloc", str(script)],
        {"MEMRAY_PROFILE": "1", "MEMRAY_PREVIOUS_OOM": "1", "MEMRAY_OUT_DIR": str(out)},
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    peak = json.loads((out / "alloc.peak.json").read_text(encoding="utf-8"))
    assert peak["aggregate"] is True
    assert peak["native"] is False


def test_oom_log_markers():
    sys.path.insert(0, str(ROOT / "scripts"))
    import memray_archive_run as wrap

    assert wrap.logs_indicate_oom("line 13:  2263 Killed                     python scripts/option_trades_store.py private")
    assert wrap.logs_indicate_oom("Process completed with exit code 143.")
    assert not wrap.logs_indicate_oom("期权明细：26 只，9491 笔，有报价 1168 笔")


@pytest.mark.skipif(not MEMRAY_PRESENT, reason="memray is not installed")
def test_profiled_run_writes_stats_flamegraph_and_peak_summary(tmp_path):
    script = _write_script(
        tmp_path / "alloc.py",
        "blob = bytearray(2_000_000)\nprint(len(blob))\n",
    )
    out = tmp_path / "out"
    summary = tmp_path / "summary.md"
    proc = _run(
        ["alloc", str(script)],
        {
            "MEMRAY_PROFILE": "1",
            "MEMRAY_OUT_DIR": str(out),
            "GITHUB_STEP_SUMMARY": str(summary),
        },
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    stats = out / "alloc.stats.txt"
    flame = out / "alloc.flamegraph.html"
    peak = json.loads((out / "alloc.peak.json").read_text(encoding="utf-8"))
    assert stats.is_file() and stats.stat().st_size > 0
    assert flame.is_file() and "html" in flame.read_text(encoding="utf-8", errors="ignore").lower()
    assert not (out / "alloc.bin").exists()
    assert peak["peak_heap_bytes"] is None or peak["peak_heap_bytes"] > 0
    text = summary.read_text(encoding="utf-8")
    assert "峰值堆内存" in text
    assert "RSS" in text

    summed = _run(["--summarize"], {"MEMRAY_OUT_DIR": str(out), "GITHUB_STEP_SUMMARY": str(summary)}, tmp_path)
    assert summed.returncode == 0
    assert "本次最高" in summary.read_text(encoding="utf-8")


@pytest.mark.skipif(not MEMRAY_PRESENT, reason="memray is not installed")
def test_oversize_reports_are_dropped(tmp_path):
    script = _write_script(tmp_path / "tiny.py", "print('ok')\n")
    out = tmp_path / "out"
    proc = _run(
        ["tiny", str(script)],
        {
            "MEMRAY_PROFILE": "1",
            "MEMRAY_OUT_DIR": str(out),
            "MEMRAY_MAX_ARTIFACT_BYTES": "50",
        },
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert not (out / "tiny.stats.txt").exists()
    assert not (out / "tiny.flamegraph.html").exists()
    assert not (out / "tiny.bin").exists()
