# 让自己的手机也能看“实时大单”：经自己的 Tailscale 网络转发，不公开到互联网。先装好窗口，再运行这个。
# 另建一个计划任务：周一到周五 9:15 自动在后台打开程序，手机随时能看。重复运行是安全的。
# 关闭手机访问：运行时加 -Off
param([string]$Home2 = "$env:USERPROFILE\sqrc", [switch]$Off)
$ErrorActionPreference = "Stop"
$name = "SQRC 实时大单"
$note = "$Home2\window-phone.txt"
$ts = (Get-Command tailscale -ErrorAction SilentlyContinue).Source
if (-not $ts) { $ts = "$env:ProgramFiles\Tailscale\tailscale.exe" }
if (-not (Test-Path $ts)) { throw "这台电脑没有找到 Tailscale。" }
if ($Off) {
    & $ts serve --http=8765 off
    Remove-Item $note -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $name -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "已关闭手机访问。"
    exit 0
}
if (-not (Test-Path "$Home2\window\windows\window.ps1")) { throw "请先安装电脑窗口。" }
$me = (& $ts status --json | Out-String | ConvertFrom-Json)
if ($me.BackendState -ne "Running") { throw "Tailscale 没有登录或没有打开，请先打开它。" }
$dns = $me.Self.DNSName.TrimEnd(".")
& $ts serve --bg --http=8765 http://127.0.0.1:8765
if ($LASTEXITCODE -ne 0) { throw "Tailscale 没有设置成功，请截图给 Claude。" }
Set-Content -Path $note -Value $dns -Encoding ASCII

$a = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$Home2\window\windows\window.ps1`" -Home2 `"$Home2`" -Quiet"
$t = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At "09:15"
$t.Repetition = (New-ScheduledTaskTrigger -Once -At "09:15" -RepetitionInterval (New-TimeSpan -Minutes 10) -RepetitionDuration (New-TimeSpan -Hours 7)).Repetition
$s = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$p = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $name -Action $a -Trigger $t -Settings $s -Principal $p -Force | Out-Null

# 重新打开程序，让它认识手机的网址
Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*$Home2\window\scripts\live_window.py*" -or $_.CommandLine -like "*window_alerts.py*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
Start-Sleep 1
& powershell -NoProfile -ExecutionPolicy Bypass -File "$Home2\window\windows\window.ps1" -Home2 $Home2 -Quiet
if ($LASTEXITCODE -ne 0) { throw "程序没有启动，请把 $Home2\logs\window-error.log 发给 Claude。" }
Write-Host "`n好了。手机打开 Tailscale（和电脑同一个账号），再用浏览器打开：" -ForegroundColor Cyan
Write-Host "http://${dns}:8765" -ForegroundColor Green
