# 收盘后对账计划任务。当前用户，不需要管理员。约 20:20 ET 跑一次，稍后再跑一次补 16 分钟延迟。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [switch]$Test)
$ErrorActionPreference = "Stop"
function Say($t) { Write-Host "`n== $t" -ForegroundColor Cyan }

$app = "$Home2\window"
$py = "$Home2\window-venv\Scripts\python.exe"
$script = "$app\scripts\after_close_reconcile.py"
if (-not $Test -and -not (Test-Path $script)) { throw "请先安装或更新 SQRC看盘：$script" }

$runner = "$app\windows\reconcile-run.ps1"
if (-not $Test -and -not (Test-Path $runner)) { throw "请先安装或更新 SQRC看盘：$runner" }
$arg = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$runner`" -Home2 `"$Home2`""
$act = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arg
# Local clock is assumed to be the machine timezone; 20:20 and 21:30 cover the 15-minute SIP delay after 20:00.
$trg1 = New-ScheduledTaskTrigger -Daily -At "20:20"
$trg2 = New-ScheduledTaskTrigger -Daily -At "21:30"
$set = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 2)
$who = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
if (-not $Test) {
    Register-ScheduledTask -TaskName "SQRC 收盘对账" -Action $act -Trigger @($trg1, $trg2) -Settings $set -Principal $who -Force | Out-Null
}
Say "计划任务：每天 20:20 和 21:30 合并补漏，只追加不覆盖"
Say "取消任务：Unregister-ScheduledTask -TaskName 'SQRC 收盘对账'"
