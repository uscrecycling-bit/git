# 安装“闹钟”：装 GitHub 官方命令行工具、登录一次、建一个计划任务。重复运行是安全的。
# 不需要管理员，不需要任何 Alpaca / Discord 钥匙。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [string]$Ref = "main", [switch]$Test)
$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
function Say($t) { Write-Host "`n== $t" -ForegroundColor Cyan }
$gh = (Get-Command gh -ErrorAction SilentlyContinue).Source
if (-not $gh) {
    Say "安装 GitHub 官方工具（弹出确认请点“是”）"
    winget install --id GitHub.cli -e --source winget --accept-package-agreements --accept-source-agreements | Out-Host
    $gh = "$env:ProgramFiles\GitHub CLI\gh.exe"
    if (-not (Test-Path $gh)) { throw "没有装上 GitHub 工具，请截图给 Claude。" }
}
if (-not $Test) {
    & cmd /c "`"$gh`" auth status >nul 2>&1"
    if ($LASTEXITCODE -ne 0) {
        Say "登录 GitHub：屏幕会显示一个 8 位代码，按回车打开网页，把代码填进去"
        & $gh auth login --hostname github.com --git-protocol https --web
        if ($LASTEXITCODE -ne 0) { throw "没有登录成功，请重新运行。" }
    }
}
Say "下载检查脚本"
New-Item -ItemType Directory -Force $Home2 | Out-Null
Invoke-WebRequest -UseBasicParsing "https://raw.githubusercontent.com/uscrecycling-bit/git/$Ref/windows/keep.ps1" -OutFile "$Home2\keep.ps1"

Say "建立计划任务：每 10 分钟检查一次"
$at = "00:05"
$a = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$Home2\keep.ps1`" -Home2 `"$Home2`""
$t = New-ScheduledTaskTrigger -Daily -At $at
$t.Repetition = (New-ScheduledTaskTrigger -Once -At $at -RepetitionInterval (New-TimeSpan -Minutes 10) -RepetitionDuration (New-TimeSpan -Hours 23 -Minutes 50)).Repetition
$s = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 5)
$p = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName "SQRC 闹钟" -Action $a -Trigger $t -Settings $s -Principal $p -Force | Out-Null

Say "试一次"
& powershell -NoProfile -ExecutionPolicy Bypass -File "$Home2\keep.ps1" -Home2 $Home2 -DryRun
if ($LASTEXITCODE -ne 0) { throw "检查没有成功，请截图给 Claude。" }
Say "装好了。电脑不要睡眠、不要注销。要删除：Unregister-ScheduledTask -TaskName 'SQRC 闹钟'；退出 GitHub：gh auth logout"
