"""Windows GitHub downloads: retry 429/5xx and honor Retry-After. Do not weaken install checks."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FETCH = (ROOT / "windows" / "github-fetch.ps1").read_text(encoding="utf-8")
SETUP = (ROOT / "windows" / "window-setup.ps1").read_text(encoding="utf-8-sig")
UPDATE = (ROOT / "windows" / "window-update.ps1").read_text(encoding="utf-8-sig")
WINDOW_WF = (ROOT / ".github" / "workflows" / "windows-window-test.yml").read_text(encoding="utf-8")
SETUP_WF = (ROOT / ".github" / "workflows" / "windows-setup-test.yml").read_text(encoding="utf-8")
FILES = (ROOT / "windows" / "window-files.txt").read_text(encoding="utf-8")


def retry_wait(retry_after, attempt: int) -> int:
    wait = min(32, 2 ** max(1, attempt))
    if retry_after is None or retry_after == "":
        return wait
    try:
        seconds = int(retry_after)
        if seconds > 0:
            return min(60, seconds)
    except (TypeError, ValueError):
        pass
    return wait


def test_retry_after_header_is_honored_and_capped():
    assert retry_wait("7", 1) == 7
    assert retry_wait("90", 1) == 60
    assert retry_wait(None, 1) == 2
    assert retry_wait(None, 4) == 16
    assert retry_wait(None, 8) == 32


def test_fetch_helper_retries_429_and_5xx_with_optional_token():
    assert "Retry-After" in FETCH
    assert "429" in FETCH
    assert "500" in FETCH
    assert "GITHUB_TOKEN" in FETCH and "GH_TOKEN" in FETCH
    assert "Authorization" in FETCH and "Bearer" in FETCH
    assert "Start-Sleep" in FETCH
    assert "Invoke-SqrcGitHubWebRequest" in SETUP
    assert "Invoke-SqrcGitHubWebRequest" in UPDATE
    assert "github-fetch.ps1" in SETUP and "github-fetch.ps1" in UPDATE
    assert "windows/github-fetch.ps1" in FILES
    assert "SQRC_FROM_DIR" in SETUP and "SQRC_FROM_DIR" in UPDATE
    assert "function Import-SqrcFetch" not in SETUP
    assert SETUP.index(". $sqrcFetch") < SETUP.index("function Get-App")
    assert "FetchCheck" in SETUP and "FetchCheck" in UPDATE


def test_windows_workflows_checkout_or_use_token_instead_of_bare_raw_download():
    assert "actions/checkout@v4" in WINDOW_WF
    assert "GITHUB_TOKEN" in WINDOW_WF
    assert "SQRC_FROM_DIR" in WINDOW_WF
    assert 'irm "https://raw.githubusercontent.com' not in WINDOW_WF
    assert "actions/checkout@v4" in SETUP_WF
    assert "GITHUB_TOKEN" in SETUP_WF
    assert "sparse-checkout" in WINDOW_WF and "sparse-checkout" in SETUP_WF
    assert "core.protectNTFS false" in WINDOW_WF and "core.protectNTFS false" in SETUP_WF
    assert 'irm "https://raw.githubusercontent.com' not in SETUP_WF
    # Original install, open, update, and rollback checks stay.
    assert "install failed" in WINDOW_WF
    assert "window did not start" in WINDOW_WF
    assert "no data" in WINDOW_WF
    assert "expected no change" in WINDOW_WF
    assert "broken version was installed" in WINDOW_WF
    assert "broken live version was not rolled back" in WINDOW_WF
    assert "Run -Break $stubPath" in WINDOW_WF
    assert "manual rollback crashed" in WINDOW_WF
    assert "install pass $i failed" in SETUP_WF
    assert "keys not encrypted" in SETUP_WF
    assert "tasks left" in SETUP_WF
    assert "FetchCheck" in WINDOW_WF
    assert "download branch" in WINDOW_WF


def _powershell() -> str | None:
    for name in ("pwsh", "powershell"):
        found = shutil.which(name)
        if found:
            return found
    return None


def run_download_branch_probe(root: Path, dest: Path) -> None:
    """Serve this checkout over local HTTP and run Get-App without SQRC_FROM_DIR."""
    shell = _powershell()
    if not shell:
        raise RuntimeError("powershell is required for the download-branch probe")
    sha = "probe-sha"
    hits = {"files": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path.endswith("/commits/probe") or path.endswith("/commits/" + sha):
                body = json.dumps({"sha": sha}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            prefix = "/" + sha + "/"
            if not path.startswith(prefix):
                self.send_error(404)
                return
            rel = path[len(prefix):]
            target = root / rel
            if not target.is_file():
                self.send_error(404)
                return
            if rel == "windows/window-files.txt":
                hits["files"] += 1
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    port = srv.server_address[1]
    env = os.environ.copy()
    env.pop("SQRC_FROM_DIR", None)
    env["SQRC_RAW_BASE"] = f"http://127.0.0.1:{port}"
    env["SQRC_API_BASE"] = f"http://127.0.0.1:{port}"
    try:
        if dest.exists():
            shutil.rmtree(dest)
        cmd = [
            shell, "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(root / "windows" / "window-setup.ps1"),
            "-FetchCheck", "-FetchTo", str(dest), "-Ref", "probe",
        ]
        proc = subprocess.run(cmd, cwd=str(root), env=env, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            raise RuntimeError((proc.stdout or "") + (proc.stderr or ""))
        if hits["files"] < 1:
            raise RuntimeError("download branch did not request window-files.txt")
        if not (dest / "scripts" / "live_window.py").is_file():
            raise RuntimeError("download branch did not write live_window.py")
        update = subprocess.run(
            [
                shell, "-NoProfile", "-ExecutionPolicy", "Bypass",
                "-File", str(root / "windows" / "window-update.ps1"),
                "-FetchCheck", "-FetchTo", str(dest) + "-update", "-Ref", "probe",
                "-Home2", str(dest) + "-home",
            ],
            cwd=str(root), env=env, capture_output=True, text=True, timeout=120,
        )
        if update.returncode != 0:
            raise RuntimeError((update.stdout or "") + (update.stderr or ""))
    finally:
        srv.shutdown()
        srv.server_close()


def test_setup_loads_fetch_helpers_and_download_branch_runs(tmp_path):
    if not _powershell():
        raise AssertionError("powershell is required to prove the download branch")
    run_download_branch_probe(ROOT, tmp_path / "fetched")


if __name__ == "__main__":
    import sys
    run_download_branch_probe(ROOT, Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "fetch-probe-out")
    print("download branch ok")

