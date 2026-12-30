# 安装“实时大单”窗口（只用来看，不下单、不存盘）。重复运行是安全的，也用来更新；钥匙存过就不再问，换钥匙加 -NewKeys。
# 不需要管理员。Alpaca 钥匙在本机输入，用 Windows 自带加密保存，只有你这个 Windows 账户能解开；不显示、不上传。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [string]$Ref = "main", [switch]$NewKeys, [switch]$Test, [switch]$FetchCheck, [string]$FetchTo = "")
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
function Say($t) { Write-Host "`n== $t" -ForegroundColor Cyan }
function Run($exe) {
    & $exe @args | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "$exe 失败（退出码 $LASTEXITCODE），请截图给 Claude。" }
}
function Get-SqrcRawBase {
    if ($env:SQRC_RAW_BASE) { return $env:SQRC_RAW_BASE.TrimEnd('/') }
    return "https://raw.githubusercontent.com/uscrecycling-bit/git"
}
function Get-SqrcApiBase {
    if ($env:SQRC_API_BASE) { return $env:SQRC_API_BASE.TrimEnd('/') }
    return "https://api.github.com/repos/uscrecycling-bit/git"
}
# Dot-source at script scope. Doing this inside a function drops the helpers when the function returns.
$sqrcFetch = $null
foreach ($p in @(
    (Join-Path $PSScriptRoot "github-fetch.ps1"),
    (Join-Path $Home2 "window\windows\github-fetch.ps1")
)) {
    if ($p -and (Test-Path $p)) { $sqrcFetch = $p; break }
}
if (-not $sqrcFetch) {
    $sqrcFetch = Join-Path $env:TEMP "sqrc-github-fetch.ps1"
    $uri = "$(Get-SqrcRawBase)/$Ref/windows/github-fetch.ps1"
    $headers = @{}
    if ($env:GITHUB_TOKEN) { $headers["Authorization"] = "Bearer $($env:GITHUB_TOKEN)" }
    elseif ($env:GH_TOKEN) { $headers["Authorization"] = "Bearer $($env:GH_TOKEN)" }
    $loaded = $false
    for ($i = 1; $i -le 6; $i++) {
        try { Invoke-WebRequest -UseBasicParsing -Headers $headers -Uri $uri -OutFile $sqrcFetch; $loaded = $true; break } catch {
            if ($i -ge 6) { throw }
            Start-Sleep -Seconds ([Math]::Min(32, [Math]::Pow(2, $i)))
        }
    }
    if (-not $loaded) { throw "github-fetch.ps1 download failed" }
}
. $sqrcFetch
if (-not (Get-Command Invoke-SqrcGitHubWebRequest -ErrorAction SilentlyContinue)) { throw "github fetch helpers missing" }
function Get-App($Ref, $to) {     # 固定到同一个版本下载，全部成功才算
    $from = $env:SQRC_FROM_DIR
    if ($from -and (Test-Path (Join-Path $from "windows\window-files.txt"))) {
        if (Test-Path $to) { Remove-Item $to -Recurse -Force }
        New-Item -ItemType Directory -Force $to | Out-Null
        foreach ($f in (Get-Content (Join-Path $from "windows\window-files.txt") | Where-Object { $_.Trim() })) {
            $src = Join-Path $from ($f.Trim() -replace '/', '\')
            $out = Join-Path $to ($f.Trim() -replace '/', '\')
            New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
            Copy-Item $src $out -Force
        }
        return
    }
    $base = Get-SqrcRawBase
    try { $Ref = (Invoke-SqrcGitHubRestMethod "$(Get-SqrcApiBase)/commits/$Ref").sha } catch { }
    if (Test-Path $to) { Remove-Item $to -Recurse -Force }
    New-Item -ItemType Directory -Force $to | Out-Null
    $list = "$to\files.txt"
    Invoke-SqrcGitHubWebRequest "$base/$Ref/windows/window-files.txt" -OutFile $list
    foreach ($f in (Get-Content $list | Where-Object { $_.Trim() })) {
        $out = "$to\$($f.Trim() -replace '/', '\')"
        New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
        Invoke-SqrcGitHubWebRequest "$base/$Ref/$($f.Trim())" -OutFile $out
    }
    Remove-Item $list
}
if ($FetchCheck) {
    if (-not $FetchTo) { $FetchTo = Join-Path $env:TEMP "sqrc-fetch-check" }
    Get-App $Ref $FetchTo
    if (-not (Test-Path (Join-Path (Join-Path $FetchTo "scripts") "live_window.py"))) { throw "download branch did not fetch live_window.py" }
    Write-Host "fetch ok"
    exit 0
}
if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    Say "安装 Python"
    winget install --id Python.Python.3.12 -e --source winget --accept-package-agreements --accept-source-agreements | Out-Host
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) { throw "Python 装好后请关掉这个窗口，重新打开 PowerShell 再运行一次。" }
}

Say "下载程序"
$app = "$Home2\window"
Get-App $Ref "$app.new"
New-Item -ItemType Directory -Force $app | Out-Null
Copy-Item "$app.new\*" $app -Recurse -Force
Remove-Item "$app.new" -Recurse -Force

Say "准备运行环境（第一次要几分钟）"
$venv = "$Home2\window-venv"
if (-not (Test-Path "$venv\Scripts\python.exe")) { Run py -3 -m venv $venv }
Run "$venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check pandas numpy requests tzdata "zstandard>=0.23" "websocket-client>=1.8,<2" "msgpack>=1.0"
# 用来核对 GitHub 盘中录制；装不上也不影响看窗口
$ErrorActionPreference = "Continue"
& "$venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check --only-binary=:all: cryptography 2>&1 | Out-Null
# Binance 加密录制：有 3.13 就用 3.13，否则用本机默认 py（例如 3.15）。失败不影响 8765。
try {
    $cryptoVenv = "$Home2\crypto-venv"
    if (-not (Test-Path "$cryptoVenv\Scripts\python.exe")) {
        $ok = $false
        foreach ($ver in @("-3.13", "-3")) {
            try { & py $ver -m venv $cryptoVenv 2>&1 | Out-Null } catch { }
            if (Test-Path "$cryptoVenv\Scripts\python.exe") { $ok = $true; break }
        }
        if (-not $ok) { throw "no python for crypto-venv" }
    }
    & "$cryptoVenv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r "$app\windows\crypto-requirements.txt" 2>&1 | Out-Null
} catch { Write-Host "加密录制环境没有装好，看盘窗口仍可继续。" }
$ErrorActionPreference = "Stop"

$file = "$Home2\window-keys.xml"
$keys = if (Test-Path $file) { Import-Clixml $file } else { @{} }
$need = @("APCA_API_KEY_ID", "APCA_API_SECRET_KEY" | Where-Object { $NewKeys -or -not $keys[$_] })
if ($need) { Say "Alpaca 钥匙（粘贴后按回车，不会显示）" } else { Say "钥匙已经存过，不用再填" }
foreach ($k in $need) {
    if ($Test) { $keys[$k] = ConvertTo-SecureString "test" -AsPlainText -Force; continue }
    $v = Read-Host $k -AsSecureString
    if ($v.Length -gt 0) { $keys[$k] = $v }
    if (-not $keys[$k]) { throw "$k 还没有填，请重新运行。" }
}
$keys | Export-Clixml $file

Say "建立桌面图标"
$link = (New-Object -ComObject WScript.Shell).CreateShortcut("$Home2\window.lnk")     # 英文版 Windows 不能直接建中文名，先建再改名
$link.TargetPath = "powershell.exe"
$link.Arguments = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$app\windows\window.ps1`" -Home2 `"$Home2`""
$link.IconLocation = "$env:SystemRoot\System32\imageres.dll,144"
$link.WindowStyle = 7
$link.Save()
Move-Item -LiteralPath "$Home2\window.lnk" -Destination "$([Environment]::GetFolderPath('Desktop'))\实时大单.lnk" -Force
Say "设置自动更新（周一到周五 8:50，盘中不更新）"
$act = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$app\windows\window-update.ps1`" -Home2 `"$Home2`""
$trg = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At "08:50"
$set = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
$who = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName "SQRC 窗口自动更新" -Action $act -Trigger $trg -Settings $set -Principal $who -Force | Out-Null
$cact = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$app\windows\crypto-recorder.ps1`" -Home2 `"$Home2`""
$ctrg = New-ScheduledTaskTrigger -AtLogOn
$cset = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero)
Register-ScheduledTask -TaskName "SQRC 加密录制" -Action $cact -Trigger $ctrg -Settings $cset -Principal $who -Force | Out-Null
# 收盘归档后的定期清理：默认演练，不停 8765。
if (Test-Path "$app\windows\recording-cleanup-setup.ps1") {
    if ($Test) {
        & powershell -NoProfile -ExecutionPolicy Bypass -File "$app\windows\recording-cleanup-setup.ps1" -Home2 $Home2 -Test
    } else {
        & powershell -NoProfile -ExecutionPolicy Bypass -File "$app\windows\recording-cleanup-setup.ps1" -Home2 $Home2
    }
}

if (-not $Test) {     # 旧窗口还开着就先关掉，换成新程序
    Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*$app\scripts\live_window.py*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
    & powershell -NoProfile -ExecutionPolicy Bypass -File "$app\windows\window.ps1" -Home2 $Home2
}
Say "装好了。以后双击桌面的「实时大单」就能打开；以后有新版会自己更新。"
