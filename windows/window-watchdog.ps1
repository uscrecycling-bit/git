# SQRC看盘看门狗：看内容是否还在更新，不只看 8765 端口。失败不影响正在运行的窗口。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [int]$Port = 8765, [switch]$Once)
$ErrorActionPreference = "Continue"
$app = "$Home2\window"
$py = "$Home2\window-venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
$script = "$app\scripts\window_watchdog.py"
if (-not (Test-Path $script)) { $script = "$PSScriptRoot\..\scripts\window_watchdog.py" }
$pyArgs = @($script, "--port", "$Port", "--home", "$Home2")
if ($Once) { $pyArgs += "--once" }
& $py @pyArgs
exit $LASTEXITCODE
