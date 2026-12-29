"""Wrap private-archive scripts with optional Memray profiling.

Usage:
  python scripts/memray_archive_run.py <label> <script.py> [args...]
  python scripts/memray_archive_run.py --summarize

MEMRAY_PROFILE: 1/true/on enables capture (default). 0/false/off disables it.
If Memray is missing or cannot start a capture, the archive script still runs
unprofiled. Archive exit status is preserved. Reports go to MEMRAY_OUT_DIR
(default: memray-out) and never include market data.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LABEL_RE = re.compile(r"^[A-Za-z0-9_-]+$")
DEFAULT_MAX_ARTIFACT_BYTES = 100 * 1024 * 1024
KILLED_RETURNCODES = {137, 143, -9, -15, 247}  # 247 == -9 as unsigned 8-bit


def profile_enabled() -> bool:
    raw = os.environ.get("MEMRAY_PROFILE", "1").strip().lower()
    return raw not in {"", "0", "false", "off", "no"}


def out_dir() -> Path:
    path = Path(os.environ.get("MEMRAY_OUT_DIR", "memray-out"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def max_artifact_bytes() -> int:
    raw = os.environ.get("MEMRAY_MAX_ARTIFACT_BYTES", "").strip()
    if not raw:
        return DEFAULT_MAX_ARTIFACT_BYTES
    return max(1, int(raw))


def memray_bin() -> str | None:
    return shutil.which("memray")


def fmt_bytes(n: int | None) -> str:
    if n is None:
        return "unknown"
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{n} B"


def run_plain(script: str, args: list[str]) -> int:
    return subprocess.call([sys.executable, script, *args])


def _read_status_hwm(pid: int) -> int:
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return 0
    for line in text.splitlines():
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2:
                return int(parts[1]) * 1024
    return 0


def _child_pids(pid: int) -> list[int]:
    kids: list[int] = []
    try:
        for task in Path(f"/proc/{pid}/task").iterdir():
            children = task / "children"
            try:
                kids.extend(int(x) for x in children.read_text(encoding="utf-8").split())
            except OSError:
                continue
    except OSError:
        return []
    return kids


def process_tree_hwm(pid: int) -> int:
    seen: set[int] = set()
    stack = [pid]
    best = 0
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        best = max(best, _read_status_hwm(cur))
        stack.extend(_child_pids(cur))
    return best


def run_tracked(cmd: list[str]) -> tuple[int, int]:
    proc = subprocess.Popen(cmd)
    hwm = 0
    while True:
        hwm = max(hwm, process_tree_hwm(proc.pid))
        rc = proc.poll()
        if rc is not None:
            hwm = max(hwm, process_tree_hwm(proc.pid))
            return rc, hwm
        time.sleep(0.5)


def append_summary(lines: list[str]) -> None:
    text = "\n".join(lines) + "\n"
    print(text, end="", flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(text)


def drop_if_too_big(path: Path, limit: int) -> bool:
    if not path.is_file():
        return False
    size = path.stat().st_size
    if size <= limit:
        return False
    path.unlink(missing_ok=True)
    print(f"::warning::{path.name} is {size} bytes (> {limit}); dropped from artifacts", flush=True)
    return True


def write_reports(label: str, bin_path: Path, rss_hwm: int, rc: int) -> dict:
    dest = out_dir()
    stats_txt = dest / f"{label}.stats.txt"
    stats_json = dest / f"{label}.stats.json"
    flame = dest / f"{label}.flamegraph.html"
    peak_path = dest / f"{label}.peak.json"
    memray = memray_bin()
    peak_heap = None
    notes: list[str] = []

    if memray and bin_path.is_file() and bin_path.stat().st_size > 0:
        stats = subprocess.run(
            [memray, "stats", "-n", "15", str(bin_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        body = stats.stdout or ""
        if stats.returncode != 0:
            notes.append(f"memray stats failed (exit {stats.returncode})")
            if stats.stderr:
                body += "\n" + stats.stderr
        stats_txt.write_text(body or "(empty memray stats)\n", encoding="utf-8")

        js = subprocess.run(
            [memray, "stats", "--json", "-f", "-o", str(stats_json), str(bin_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        if js.returncode == 0 and stats_json.is_file():
            try:
                payload = json.loads(stats_json.read_text(encoding="utf-8"))
                peak_heap = (payload.get("metadata") or {}).get("peak_memory")
            except (OSError, json.JSONDecodeError, TypeError):
                notes.append("could not parse memray stats JSON")
        else:
            notes.append("memray stats --json failed")
        stats_json.unlink(missing_ok=True)

        flame_run = subprocess.run(
            [memray, "flamegraph", "-f", "-o", str(flame), str(bin_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        if flame_run.returncode != 0 or not flame.is_file():
            notes.append(f"memray flamegraph failed (exit {flame_run.returncode})")
            if flame_run.stderr:
                print(flame_run.stderr, end="", flush=True)
    else:
        notes.append("no usable Memray capture file")
        stats_txt.write_text("no usable Memray capture file\n", encoding="utf-8")

    limit = max_artifact_bytes()
    drop_if_too_big(stats_txt, limit)
    drop_if_too_big(flame, limit)

    # Never keep the raw capture: native traces can exceed GitHub's 100 MB artifact cap.
    bin_size = bin_path.stat().st_size if bin_path.is_file() else 0
    bin_path.unlink(missing_ok=True)

    record = {
        "label": label,
        "exit_code": rc,
        "peak_heap_bytes": peak_heap,
        "rss_hwm_bytes": rss_hwm or None,
        "capture_bytes_dropped": bin_size,
        "notes": notes,
        "stats": stats_txt.name if stats_txt.is_file() else None,
        "flamegraph": flame.name if flame.is_file() else None,
    }
    peak_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    append_summary(
        [
            f"### Memray `{label}`",
            f"- 峰值堆内存（Memray high-water）：**{fmt_bytes(peak_heap)}**",
            f"- 进程 RSS 高水位：**{fmt_bytes(rss_hwm or None)}**",
            f"- 退出码：{rc}",
            f"- 原始 `.bin` 已丢弃（{fmt_bytes(bin_size)}），只保留 stats / flamegraph",
            *( [f"- 备注：{'; '.join(notes)}"] if notes else [] ),
        ]
    )
    return record


def summarize() -> int:
    dest = out_dir()
    rows = []
    for path in sorted(dest.glob("*.peak.json")):
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    lines = [
        "## 归档内存分析（Memray）",
        "",
        "峰值用来对照 GitHub runner 内存上限。火焰图按峰值时刻的分配栈展开，越宽的框占用越多。",
        "原生帧（pandas / pyarrow / libc）和 Python 帧颜色不同。原始 `.bin` 不上传。",
        "",
    ]
    if not rows:
        lines.append("这次运行没有 Memray 报告（分析关闭、安装失败，或捕获文件不可用）。")
    else:
        lines.append("| 步骤 | 峰值堆内存 | RSS 高水位 | 退出码 |")
        lines.append("|---|---:|---:|---:|")
        peak_heap = 0
        peak_rss = 0
        for row in rows:
            heap = row.get("peak_heap_bytes")
            rss = row.get("rss_hwm_bytes")
            if isinstance(heap, int):
                peak_heap = max(peak_heap, heap)
            if isinstance(rss, int):
                peak_rss = max(peak_rss, rss)
            lines.append(
                f"| `{row.get('label', '?')}` | {fmt_bytes(heap if isinstance(heap, int) else None)} "
                f"| {fmt_bytes(rss if isinstance(rss, int) else None)} | {row.get('exit_code', '')} |"
            )
        lines.extend(
            [
                "",
                f"**本次最高堆内存：{fmt_bytes(peak_heap or None)}**  ",
                f"**本次最高 RSS：{fmt_bytes(peak_rss or None)}**",
            ]
        )
    append_summary(lines)
    return 0


def profile_script(label: str, script: str, args: list[str]) -> int:
    if not LABEL_RE.match(label):
        print(f"invalid memray label: {label}", file=sys.stderr)
        return 2
    if not profile_enabled():
        return run_plain(script, args)
    memray = memray_bin()
    if not memray:
        print("::warning::memray not installed; running archive unprofiled", flush=True)
        return run_plain(script, args)

    dest = out_dir()
    bin_path = dest / f"{label}.bin"
    bin_path.unlink(missing_ok=True)
    cmd = [memray, "run", "--native", "--force", "-o", str(bin_path), script, *args]
    rc, rss_hwm = run_tracked(cmd)
    capture_ok = bin_path.is_file() and bin_path.stat().st_size > 0
    killed = rc in KILLED_RETURNCODES or rc >= 128
    if not capture_ok:
        if killed:
            print("::warning::archive process was killed before Memray wrote a capture; not re-running", flush=True)
            write_reports(label, bin_path, rss_hwm, rc)
            return rc if rc >= 0 else 128 + abs(rc)
        print("::warning::Memray capture missing; falling back to unprofiled archive run", flush=True)
        return run_plain(script, args)
    try:
        write_reports(label, bin_path, rss_hwm, rc)
    except Exception as exc:  # noqa: BLE001  profiling must not fail the archive
        print(f"::warning::Memray report failed: {exc}", flush=True)
        bin_path.unlink(missing_ok=True)
    return rc if rc >= 0 else 128 + abs(rc)


def main(argv: list[str]) -> int:
    if argv == ["--summarize"]:
        return summarize()
    if len(argv) < 2:
        print("usage: memray_archive_run.py <label> <script.py> [args...]", file=sys.stderr)
        return 2
    label, script, *rest = argv
    if script == "python" and rest:
        script, *rest = rest
    return profile_script(label, script, rest)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
