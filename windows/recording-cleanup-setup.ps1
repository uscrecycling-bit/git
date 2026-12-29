# 安装“SQRC 录制清理”计划任务。不需要管理员。默认演练；确认日志后再加 -Delete。
# 工作日和周末都在美东 20:30 跑（收盘归档之后）。电脑若不是美东时区，按本机时钟换算。
# 不停 8765，不停 SQRC BOT，不碰 tailscaled。
param(
    [string]$Home2 = "$env:USERPROFILE\sqrc",
    [switch]$Delete,
    [switch]$Test
)
$ErrorActionPreference = "Stop"
function Say($t) { Write-Host "`n== $t" -ForegroundColor Cyan }

$app = "$Home2\window"
$script = "$app\windows\recording-cleanup.ps1"
if (-not $Test -and -not (Test-Path $script)) { throw "请先安装或更新 SQRC看盘：$script" }

$tz = [TimeZoneInfo]::FindSystemTimeZoneById("Eastern Standard Time")
$nowEt = [TimeZoneInfo]::ConvertTimeFromUtc([datetime]::UtcNow, $tz)
$unspec = [datetime]::new($nowEt.Year, $nowEt.Month, $nowEt.Day, 20, 30, 0)
$utc = [TimeZoneInfo]::ConvertTimeToUtc($unspec, $tz)
$local = [TimeZoneInfo]::ConvertTimeFromUtc($utc, [TimeZoneInfo]::Local)
$at = $local.ToString("HH:mm")

$arg = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`" -Home2 `"$Home2`""
if ($Delete) { $arg += " -Delete" }
$act = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arg
$trg = New-ScheduledTaskTrigger -Daily -At $at
$set = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 2)
$who = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
if (-not $Test) {
    Register-ScheduledTask -TaskName "SQRC 录制清理" -Action $act -Trigger $trg -Settings $set -Principal $who -Force | Out-Null
}

Say "计划任务：每天 $at 本机时间（对应美东 20:30），含周末"
if ($Delete) { Say "本次登记为真删（-Delete）" } else { Say "本次登记为演练。看 $Home2\logs\recording-cleanup.log 后再运行本脚本并加 -Delete" }
Say "手动演练：powershell -NoProfile -ExecutionPolicy Bypass -File `"$script`" -Home2 `"$Home2`""
Say "手动真删：同上再加 -Delete"
Say "取消任务：Unregister-ScheduledTask -TaskName 'SQRC 录制清理'"
if ((Get-TimeZone).Id -ne "Eastern Standard Time") {
    Write-Warning "电脑不是美东时区（$((Get-TimeZone).Id)），任务按本机 $at 启动，对应美东 20:30。"
}
