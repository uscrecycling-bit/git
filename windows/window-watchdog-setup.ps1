# 给当前用户登记 SQRC看盘看门狗。不需要管理员。长驻运行，状态写在 logs\window-watchdog-state.json。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [switch]$Test)
$ErrorActionPreference = "Stop"
function Say($t) { Write-Host "`n== $t" -ForegroundColor Cyan }

$app = "$Home2\window"
$script = "$app\windows\window-watchdog.ps1"
if (-not $Test -and -not (Test-Path $script)) { throw "请先安装或更新 SQRC看盘：$script" }

$arg = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`" -Home2 `"$Home2`""
$act = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arg
$trg = New-ScheduledTaskTrigger -AtLogOn
$set = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
$who = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
if (-not $Test) {
    Register-ScheduledTask -TaskName "SQRC 看盘看门狗" -Action $act -Trigger $trg -Settings $set -Principal $who -Force | Out-Null
    Start-ScheduledTask -TaskName "SQRC 看盘看门狗" -ErrorAction SilentlyContinue
}
Say "计划任务：登录后长驻检查 8765；宽限和退避写在状态文件里"
Say "取消任务：Unregister-ScheduledTask -TaskName 'SQRC 看盘看门狗'"
