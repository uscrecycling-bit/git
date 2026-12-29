# 定期清理：过去交易日的本机录制，只有私库核对通过才删。默认演练，加 -Delete 才真删。
# 不停 8765，不停 SQRC BOT。钥匙不写日志。
param(
    [string]$Home2 = "$env:USERPROFILE\sqrc",
    [switch]$Delete
)
$ErrorActionPreference = "Stop"
$app = "$Home2\window"
$py = "$Home2\window-venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
$script = "$app\scripts\recording_cleanup.py"
if (-not (Test-Path $script)) { throw "没有 recording_cleanup.py，请先更新窗口程序。" }
New-Item -ItemType Directory -Force "$Home2\logs" | Out-Null
$args = @($script, "--home", $Home2, "--log", "$Home2\logs\recording-cleanup.log")
if ($Delete) { $args += "--delete" }
& $py @args
exit $LASTEXITCODE
