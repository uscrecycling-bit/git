# SQRC 监控安装（Windows）。在 PowerShell 里运行；重复运行是安全的，也用来更新程序或换钥匙。
# 装在 %USERPROFILE%\sqrc：git 稀疏克隆（不下载行情数据）+ 独立 Python 环境 + 两个计划任务。
# 钥匙在本机输入，用 Windows 自带加密（DPAPI）保存，只有你这个 Windows 账户能解开；不显示、不上传。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [string]$Ref = "main", [switch]$Test)
$ErrorActionPreference = "Stop"
function Say($t) { Write-Host "`n== $t" -ForegroundColor Cyan }
function Need($cmd, $id) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
        Say "安装 $id"
        winget install --id $id -e --source winget --accept-package-agreements --accept-source-agreements | Out-Host
        $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
        if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { throw "$id 装好后请关掉这个窗口，重新打开 PowerShell 再运行一次。" }
    }
}
function Run($exe) {     # 外部程序出错不会自动停，这里检查退出码
    & $exe @args | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "$exe $args 失败（退出码 $LASTEXITCODE）" }
}

Need "git" "Git.Git"
Need "py" "Python.Python.3.12"
New-Item -ItemType Directory -Force $Home2 | Out-Null
$repo = "$Home2\git"

Say "下载或更新程序"
if (Test-Path "$repo\.git") {
    Run git -C $repo fetch --depth 1 origin $Ref
    Run git -C $repo reset --hard FETCH_HEAD
} else {
    # 仓库里有 data/kline/CON.csv（股票代码 CON），Windows 不允许这个文件名；只对这个仓库放行，反正 data 不会下载
    $clone = "https://github.com/uscrecycling-bit/git.git"
    if ($env:GITHUB_TOKEN) { $clone = "https://x-access-token:$($env:GITHUB_TOKEN)@github.com/uscrecycling-bit/git.git" }
    $ok = $false
    for ($i = 1; $i -le 6; $i++) {
        try {
            & git clone -c core.protectNTFS=false --depth 1 --filter=blob:none --sparse --branch $Ref $clone $repo
            if ($LASTEXITCODE -eq 0) { $ok = $true; break }
        } catch { }
        if (Test-Path $repo) { Remove-Item $repo -Recurse -Force -ErrorAction SilentlyContinue }
        Start-Sleep -Seconds ([Math]::Min(32, [Math]::Pow(2, $i)))
    }
    if (-not $ok) { throw "git clone 失败" }
    if ($env:GITHUB_TOKEN) { Run git -C $repo remote set-url origin https://github.com/uscrecycling-bit/git.git }
    Run git -C $repo sparse-checkout set scripts quant_lab shared windows
}

Say "准备 Python 环境"
$python = "$Home2\venv\Scripts\python.exe"
if (-not (Test-Path $python)) { Run py -3 -m venv "$Home2\venv" }
Run $python -m pip install -q --disable-pip-version-check pandas numpy requests tzdata

Say "钥匙（输入时不显示；直接按回车表示不改）"
$file = "$Home2\keys.xml"
$keys = if (Test-Path $file) { Import-Clixml $file } else { @{} }
foreach ($k in "APCA_API_KEY_ID", "APCA_API_SECRET_KEY", "DISCORD_WEBHOOK_URL", "SEC_USER_AGENT") {
    if ($Test) { $keys[$k] = ConvertTo-SecureString "test" -AsPlainText -Force; continue }
    $hint = if ($k -eq "SEC_USER_AGENT") { "（SEC 要求的联系方式：名字 + 邮箱）" } else { "" }
    $v = Read-Host "$k$hint" -AsSecureString
    if ($v.Length -gt 0) { $keys[$k] = $v }
    if (-not $keys[$k]) { throw "$k 还没有填，请重新运行。" }
}
$keys | Export-Clixml $file

Say "建立计划任务（周一到周五；每 10 分钟确认一次，没在跑就重新启动）"
$me = [Security.Principal.WindowsIdentity]::GetCurrent().Name
function Plan($name, $script, $at, $hours) {
    $a = New-ScheduledTaskAction -Execute "powershell.exe" -WorkingDirectory $repo `
        -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$repo\windows\run.ps1`" -Name $script -Home2 `"$Home2`""
    $t = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At $at
    $t.Repetition = (New-ScheduledTaskTrigger -Once -At $at -RepetitionInterval (New-TimeSpan -Minutes 10) -RepetitionDuration (New-TimeSpan -Hours $hours)).Repetition
    $s = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 16)
    $p = New-ScheduledTaskPrincipal -UserId $me -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $name -Action $a -Trigger $t -Settings $s -Principal $p -Force | Out-Null
    Write-Host "已建立 $name"
}
# 时间按本机时钟；程序内部按美东时间判断开盘和收盘
Plan "SQRC 价格监控" "price_watch" "09:20" 7
Plan "SQRC 新闻监控" "news_monitor" "05:55" 14
if ((Get-TimeZone).Id -ne "Eastern Standard Time") { Write-Warning "电脑不是美东时区（$((Get-TimeZone).Id)），计划任务会按本机时间启动，请告诉 Claude。" }

Say "装好了。日志在 $Home2\logs。先别关 GitHub 上的监控，确认两边都正常后再切换，否则 Discord 会收到两份。"
