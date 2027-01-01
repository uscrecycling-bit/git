# 给当前用户登记 SQRC看盘看门狗计划任务。不需要管理员。不停 SQRC BOT，不碰 tailscaled。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [switch]$Test)
$ErrorActionPreference = "Stop"
function Say($t) { Write-Host "`n== $t" -ForegroundColor Cyan }

$app = "$Home2\window"
$script = "$app\windows\window-watchdog.ps1"
if (-not $Test -and -not (Test-Path $script)) { throw "请先安装或更新 SQRC看盘：$script" }

$arg = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`" -Home2 `"$Home2`" -Once"
$act = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arg
$trg = New-ScheduledTaskTrigger -Once -At ((Get-Date).AddMinutes(1)) -RepetitionInterval (New-TimeSpan -Minutes 1) -RepetitionDuration (New-TimeSpan -Days 3650)
$set = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 5)
$who = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
if (-not $Test) {
    Register-ScheduledTask -TaskName "SQRC 看盘看门狗" -Action $act -Trigger $trg -Settings $set -Principal $who -Force | Out-Null
}
Say "计划任务：每 1 分钟检查 8765 内容是否还在更新"
Say "取消任务：Unregister-ScheduledTask -TaskName 'SQRC 看盘看门狗'"
