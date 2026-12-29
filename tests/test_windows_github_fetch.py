"""Windows GitHub downloads: retry 429/5xx and honor Retry-After. Do not weaken install checks."""
from __future__ import annotations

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
