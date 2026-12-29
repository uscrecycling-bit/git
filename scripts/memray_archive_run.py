"""Wrap private-archive scripts with optional Memray profiling.

Usage:
  python scripts/memray_archive_run.py <label> <script.py> [args...]
  python scripts/memray_archive_run.py --prepare
  python scripts/memray_archive_run.py --summarize

MEMRAY_PROFILE: 1/true/on enables capture (default). 0/false/off disables it.
MEMRAY_NATIVE: 1 enables --native (default off; extra overhead).
If the runner is short on memory or the previous archive run OOMed, capture
stays on but uses --aggregate and never --native.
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
import urllib.error
import urllib.request
from pathlib import Path

LABEL_RE = re.compile(r"^[A-Za-z0-9_-]+$")
DEFAULT_MAX_ARTIFACT_BYTES = 100 * 1024 * 1024
DEFAULT_TIGHT_AVAILABLE_BYTES = 3 * 1024 * 1024 * 1024
DEFAULT_TIGHT_FRACTION = 0.25
KILLED_RETURNCODES = {137, 143, -9, -15, 247}  # 247 == -9 as unsigned 8-bit
OOM_LOG_MARKERS = (
    "killed",
    "exit code 143",
    "exit code 137",
    "out of memory",
    "oom-kill",
    "oom killer",
    "memoryerror",
    "cannot allocate memory",
)
WORKFLOW_FILE = "option-trades-store.yml"


def _flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"", "0", "false", "off", "no"}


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


def write_github_env(pairs: dict[str, str]) -> None:
    path = os.environ.get("GITHUB_ENV")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        for key, value in pairs.items():
            fh.write(f"{key}={value}\n")


def drop_if_too_big(path: Path, limit: int) -> bool:
    if not path.is_file():
        return False
    size = path.stat().st_size
    if size <= limit:
        return False
    path.unlink(missing_ok=True)
    print(f"::warning::{path.name} is {size} bytes (> {limit}); dropped from artifacts", flush=True)
    return True


def _meminfo_kb(key: str) -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith(key):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _cgroup_available_bytes() -> int | None:
    candidates = (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"), Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
    )
    for limit_path, used_path in candidates:
        try:
            raw_limit = limit_path.read_text(encoding="utf-8").strip()
            if raw_limit in {"", "max"}:
                continue
            limit = int(raw_limit)
            used = int(used_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        if limit <= 0 or limit >= 1 << 60:
            continue
        return max(0, limit - used)
    return None


def mem_total_bytes() -> int | None:
    return _meminfo_kb("MemTotal:")


def mem_available_bytes() -> int | None:
    values = [v for v in (_meminfo_kb("MemAvailable:"), _cgroup_available_bytes()) if v is not None]
    return min(values) if values else None


def tight_available_bytes() -> int:
    raw = os.environ.get("MEMRAY_TIGHT_AVAILABLE_BYTES", "").strip()
    if raw:
        return max(0, int(raw))
    return DEFAULT_TIGHT_AVAILABLE_BYTES


def tight_fraction() -> float:
    raw = os.environ.get("MEMRAY_TIGHT_FRACTION", "").strip()
    if raw:
        return max(0.0, float(raw))
    return DEFAULT_TIGHT_FRACTION


def memory_is_tight() -> tuple[bool, str]:
    available = mem_available_bytes()
    total = mem_total_bytes()
    if available is None:
        return False, ""
    threshold = tight_available_bytes()
    if available < threshold:
        return True, f"available {fmt_bytes(available)} < {fmt_bytes(threshold)}"
    fraction = tight_fraction()
    if total and fraction > 0 and available < total * fraction:
        return True, f"available {fmt_bytes(available)} < {fraction:.0%} of {fmt_bytes(total)}"
    return False, ""


def logs_indicate_oom(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in OOM_LOG_MARKERS)


def _github_request(url: str, token: str) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "sqrc-memray-guard",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def previous_archive_oomed() -> tuple[bool, str]:
    if "MEMRAY_PREVIOUS_OOM" in os.environ:
        flagged = _flag("MEMRAY_PREVIOUS_OOM", False)
        return flagged, "MEMRAY_PREVIOUS_OOM env" if flagged else ""
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    repo = os.environ.get("GITHUB_REPOSITORY") or ""
    if not token or not repo:
        return False, ""
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    current = os.environ.get("GITHUB_RUN_ID", "")
    try:
        payload = json.loads(
            _github_request(
                f"{api}/repos/{repo}/actions/workflows/{WORKFLOW_FILE}/runs?status=completed&per_page=8",
                token,
            )
        )
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        print(f"::warning::could not read previous archive runs: {exc}", flush=True)
        return False, ""
    for run in payload.get("workflow_runs") or []:
        run_id = str(run.get("id") or "")
        if not run_id or run_id == current:
            continue
        if run.get("conclusion") != "failure":
            return False, ""
        try:
            jobs = json.loads(_github_request(f"{api}/repos/{repo}/actions/runs/{run_id}/jobs", token))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            print(f"::warning::could not read previous archive jobs: {exc}", flush=True)
            return False, ""
        for job in jobs.get("jobs") or []:
            job_id = job.get("id")
            if not job_id:
                continue
            try:
                logs = _github_request(f"{api}/repos/{repo}/actions/jobs/{job_id}/logs", token).decode("utf-8", "replace")
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                print(f"::warning::could not read previous archive logs: {exc}", flush=True)
                continue
            if logs_indicate_oom(logs):
                return True, f"previous run {run_id} OOMed"
        return False, ""
    return False, ""


def capture_mode() -> dict[str, str | bool]:
    reasons: list[str] = []
    tight, tight_reason = memory_is_tight()
    if tight:
        reasons.append(tight_reason)
    previous, previous_reason = previous_archive_oomed()
    if previous:
        reasons.append(previous_reason or "previous archive OOM")
    low = bool(reasons) or _flag("MEMRAY_AGGREGATE", False)
    native = _flag("MEMRAY_NATIVE", False) and not low
    return {
        "native": native,
        "aggregate": low,
        "low_overhead": low,
        "reason": "; ".join(reasons),
    }


def probe_memray(mode: dict[str, str | bool]) -> bool:
    memray = memray_bin()
    if not memray:
        return False
    probe = Path("/tmp/memray_probe.py")
    bin_path = Path("/tmp/memray_probe.bin")
    probe.write_text('print("memray-probe")\n', encoding="utf-8")
    bin_path.unlink(missing_ok=True)
    cmd = memray_command(memray, bin_path, str(probe), [], mode)
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    ok = proc.returncode == 0 and bin_path.is_file() and bin_path.stat().st_size > 0
    if not ok:
        print(proc.stdout, end="", flush=True)
        print(proc.stderr, end="", flush=True)
    bin_path.unlink(missing_ok=True)
    probe.unlink(missing_ok=True)
    return ok


def prepare() -> int:
    previous, previous_reason = previous_archive_oomed()
    mode = capture_mode()
    if previous and previous_reason and previous_reason not in str(mode["reason"]):
        mode["reason"] = "; ".join(x for x in (str(mode["reason"]), previous_reason) if x)
    write_github_env(
        {
            "MEMRAY_NATIVE": "1" if mode["native"] else "0",
            "MEMRAY_AGGREGATE": "1" if mode["aggregate"] else "0",
            "MEMRAY_PREVIOUS_OOM": "1" if previous else "0",
        }
    )
    available = mem_available_bytes()
    lines = [
        "### Memray 开销评估",
        f"- 可用内存：{fmt_bytes(available)}",
        f"- native：{'on' if mode['native'] else 'off'}",
        f"- aggregate：{'on' if mode['aggregate'] else 'off'}",
    ]
    if mode["reason"]:
        lines.append(f"- 低开销原因：{mode['reason']}")
    else:
        lines.append("- 低开销原因：无（默认 Python 分配追踪，不开 native）")
    if profile_enabled() and not probe_memray(mode):
        lines.append("- Memray 探测失败，归档改为原样运行")
        write_github_env({"MEMRAY_PROFILE": "0"})
        print("::warning::memray 无法启动，归档按原样运行", flush=True)
    append_summary(lines)
    print(
        f"MEMRAY_NATIVE={'1' if mode['native'] else '0'} "
        f"MEMRAY_AGGREGATE={'1' if mode['aggregate'] else '0'}",
        flush=True,
    )
    return 0


def write_reports(label: str, bin_path: Path, rss_hwm: int, rc: int, mode: dict[str, str | bool]) -> dict:
    dest = out_dir()
    stats_txt = dest / f"{label}.stats.txt"
    stats_json = dest / f"{label}.stats.json"
    flame = dest / f"{label}.flamegraph.html"
    peak_path = dest / f"{label}.peak.json"
    memray = memray_bin()
    peak_heap = None
    notes: list[str] = []
    aggregated = bool(mode.get("aggregate"))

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
            summary = subprocess.run(
                [memray, "summary", "-r", "30", str(bin_path)],
                check=False,
                capture_output=True,
                text=True,
            )
            if summary.returncode == 0 and summary.stdout:
                body = (
                    "aggregated capture: memray stats is unavailable; "
                    "memray summary of peak allocations follows.\n\n"
                    + summary.stdout
                )
                notes.append("used memray summary for aggregated capture")
            else:
                if stats.stderr:
                    body += "\n" + stats.stderr
                if summary.stderr:
                    body += "\n" + summary.stderr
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
        elif aggregated:
            notes.append("aggregated capture has no memray stats JSON peak; using RSS high-water")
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
        if aggregated and rc in KILLED_RETURNCODES:
            notes.append("aggregated captures are empty if the process is OOM-killed")
    else:
        notes.append("no usable Memray capture file")
        stats_txt.write_text("no usable Memray capture file\n", encoding="utf-8")

    limit = max_artifact_bytes()
    drop_if_too_big(stats_txt, limit)
    drop_if_too_big(flame, limit)

    # Never keep the raw capture: traces can exceed GitHub's 100 MB artifact cap.
    bin_size = bin_path.stat().st_size if bin_path.is_file() else 0
    bin_path.unlink(missing_ok=True)

    record = {
        "label": label,
        "exit_code": rc,
        "peak_heap_bytes": peak_heap,
        "rss_hwm_bytes": rss_hwm or None,
        "capture_bytes_dropped": bin_size,
        "native": bool(mode.get("native")),
        "aggregate": aggregated,
        "guard_reason": mode.get("reason") or "",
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
            f"- 模式：native={'on' if mode.get('native') else 'off'}，aggregate={'on' if aggregated else 'off'}",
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
        "默认只追踪 Python 分配；`--native` 需手动打开。内存紧张或上次 OOM 时改用 aggregate。",
        "原始 `.bin` 不上传。",
        "",
    ]
    if not rows:
        lines.append("这次运行没有 Memray 报告（分析关闭、安装失败，或捕获文件不可用）。")
    else:
        lines.append("| 步骤 | 峰值堆内存 | RSS 高水位 | 模式 | 退出码 |")
        lines.append("|---|---:|---:|---|---:|")
        peak_heap = 0
        peak_rss = 0
        for row in rows:
            heap = row.get("peak_heap_bytes")
            rss = row.get("rss_hwm_bytes")
            if isinstance(heap, int):
                peak_heap = max(peak_heap, heap)
            if isinstance(rss, int):
                peak_rss = max(peak_rss, rss)
            mode = f"native={'on' if row.get('native') else 'off'}, aggregate={'on' if row.get('aggregate') else 'off'}"
            lines.append(
                f"| `{row.get('label', '?')}` | {fmt_bytes(heap if isinstance(heap, int) else None)} "
                f"| {fmt_bytes(rss if isinstance(rss, int) else None)} | {mode} | {row.get('exit_code', '')} |"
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


def memray_command(memray: str, bin_path: Path, script: str, args: list[str], mode: dict[str, str | bool]) -> list[str]:
    cmd = [memray, "run", "--force", "-o", str(bin_path)]
    if mode.get("native"):
        cmd.append("--native")
    if mode.get("aggregate"):
        cmd.append("--aggregate")
    cmd.extend([script, *args])
    return cmd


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

    mode = capture_mode()
    if mode["low_overhead"]:
        print(f"::warning::Memray low-overhead mode: {mode['reason'] or 'aggregate requested'}", flush=True)

    dest = out_dir()
    bin_path = dest / f"{label}.bin"
    bin_path.unlink(missing_ok=True)
    cmd = memray_command(memray, bin_path, script, args, mode)
    rc, rss_hwm = run_tracked(cmd)
    capture_ok = bin_path.is_file() and bin_path.stat().st_size > 0
    killed = rc in KILLED_RETURNCODES or rc >= 128
    if not capture_ok:
        if killed:
            print("::warning::archive process was killed before Memray wrote a capture; not re-running", flush=True)
            write_reports(label, bin_path, rss_hwm, rc, mode)
            return rc if rc >= 0 else 128 + abs(rc)
        print("::warning::Memray capture missing; falling back to unprofiled archive run", flush=True)
        return run_plain(script, args)
    try:
        write_reports(label, bin_path, rss_hwm, rc, mode)
    except Exception as exc:  # noqa: BLE001  profiling must not fail the archive
        print(f"::warning::Memray report failed: {exc}", flush=True)
        bin_path.unlink(missing_ok=True)
    return rc if rc >= 0 else 128 + abs(rc)


def main(argv: list[str]) -> int:
    if argv == ["--summarize"]:
        return summarize()
    if argv == ["--prepare"]:
        return prepare()
    if len(argv) < 2:
        print("usage: memray_archive_run.py <label> <script.py> [args...]", file=sys.stderr)
        return 2
    label, script, *rest = argv
    if script == "python" and rest:
        script, *rest = rest
    return profile_script(label, script, rest)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
