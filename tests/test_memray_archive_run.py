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


def _write_script(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def _run(args, env, cwd):
    merged = os.environ.copy()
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
    assert "memray" in text
    assert "scripts/memray_archive_run.py" in text
    assert "memray run --native" in text or "--native" in text
    assert "retention-days: 7" in text
    assert "GITHUB_STEP_SUMMARY" in SCRIPT.read_text(encoding="utf-8")
    assert "memray-out/*.stats.txt" in text
    assert "memray-out/*.flamegraph.html" in text
    assert "MEMRAY_PROFILE" in text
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
    if not shutil.which("memray") and not (Path.home() / ".local/bin/memray").is_file():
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


@pytest.mark.skipif(
    not shutil.which("memray") and not (Path.home() / ".local/bin/memray").is_file(),
    reason="memray is not installed",
)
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


@pytest.mark.skipif(
    not shutil.which("memray") and not (Path.home() / ".local/bin/memray").is_file(),
    reason="memray is not installed",
)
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
