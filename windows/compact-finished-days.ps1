# After-close compact of finished 看盘 day JSONL into hourly gzip shards.
# Existing after-close tasks can call this file. This script does not register a task.
# Does not stop 8765. Does not touch nbbo_quotes. Does not delete history.
# Market hours (09:20-16:20 ET on trading days) exit 0 without writing.
param(
    [string]$Home2 = "$env:USERPROFILE\sqrc",
    [string]$Day = "",
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
$app = "$Home2\window"
$py = "$Home2\window-venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
$script = "$app\scripts\compact_finished_days.py"
if (-not (Test-Path $script)) { throw "没有 compact_finished_days.py，请先更新窗口程序。" }
New-Item -ItemType Directory -Force "$Home2\logs" | Out-Null
$root = "$app\data\live_window"
$args = @($script, "--root", $root, "--log", "$Home2\logs\compact-finished-days.log")
if ($Day) { $args += @("--day", $Day) }
if ($DryRun) { $args += "--dry-run" }
& $py @args
exit $LASTEXITCODE
