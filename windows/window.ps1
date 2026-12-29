# 打开“实时大单”窗口：解开钥匙（只放进这个程序的环境变量），启动本机程序，再开窗口。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [switch]$Demo, [switch]$Quiet)
$ErrorActionPreference = "Stop"
$app = "$Home2\window"
$url = "http://127.0.0.1:8765"
function Up { try { $c = (Invoke-WebRequest -UseBasicParsing $url -TimeoutSec 2).Content; $c -like "*SQRC看盘*" -or $c -like "*实时大单*" } catch { $false } }
function CryptoUp { @(Get-CimInstance Win32_Process -Filter "Name like 'python%' or Name like 'powershell%'" | Where-Object { $_.CommandLine -like "*crypto_recorder.py*" -or $_.CommandLine -like "*crypto-recorder.ps1*" }).Count -gt 0 }
function AlertsUp { @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*window_alerts.py*" }).Count -gt 0 }
function Load-DiscordHook {
    # 和其他 SQRC 本机组件一样，从 keys.xml 解开 DISCORD_WEBHOOK_URL。不打印。
    if ($env:DISCORD_WEBHOOK_URL) { return }
    $hookFile = "$Home2\keys.xml"
    if (-not (Test-Path $hookFile)) { return }
    try {
        $hookKeys = Import-Clixml $hookFile
        if ($hookKeys -and $hookKeys["DISCORD_WEBHOOK_URL"]) {
            Set-Item "env:DISCORD_WEBHOOK_URL" ([Net.NetworkCredential]::new("", $hookKeys["DISCORD_WEBHOOK_URL"]).Password.Trim())
        }
    } catch { }
}
function Start-WindowAlerts {
    # 独立进程；失败不得挡住 8765。
    try {
        Load-DiscordHook
        if (AlertsUp) { return }
        New-Item -ItemType Directory -Force "$Home2\logs" | Out-Null
        $alertPy = "$Home2\window-venv\Scripts\python.exe"
        $alertScript = "$app\scripts\window_alerts.py"
        if (-not (Test-Path $alertPy) -or -not (Test-Path $alertScript)) { return }
        Start-Process $alertPy -ArgumentList "`"$alertScript`"", "--base", "http://127.0.0.1:8765" -WindowStyle Hidden -WorkingDirectory $app `
            -RedirectStandardOutput "$Home2\logs\window-alerts.log" -RedirectStandardError "$Home2\logs\window-alerts-error.log"
    } catch { }
}
try {
    $cryptoSvc = Get-Service -Name "SQRCCrypto" -ErrorAction SilentlyContinue
    if ($cryptoSvc) {
        if ($cryptoSvc.Status -ne "Running") { Start-Service -Name "SQRCCrypto" -ErrorAction SilentlyContinue }
    } elseif (-not (CryptoUp) -and (Test-Path "$app\windows\crypto-recorder.ps1")) {
        Start-Process powershell.exe -ArgumentList "-NoProfile", "-WindowStyle", "Hidden", "-ExecutionPolicy", "Bypass", "-File", "`"$app\windows\crypto-recorder.ps1`"", "-Home2", "`"$Home2`"" -WindowStyle Hidden
    }
} catch { }     # 加密录制失败不得挡住 8765
if (-not (Up)) {
    $svc = Get-Service -Name "SQRCWindow" -ErrorAction SilentlyContinue
    if ($svc) {
        if ($svc.Status -ne "Running") { Start-Service -Name "SQRCWindow" -ErrorAction SilentlyContinue }
        foreach ($i in 1..40) { if (Up) { break }; Start-Sleep -Milliseconds 250 }
    }
}
if (-not (Up)) {
    $keys = Import-Clixml "$Home2\window-keys.xml"
    foreach ($k in $keys.Keys) { Set-Item "env:$k" ([Net.NetworkCredential]::new("", $keys[$k]).Password.Trim()) }
    $phone = "$Home2\window-phone.txt"     # 装过手机访问才有
    if (Test-Path $phone) { $env:WINDOW_HOST = (Get-Content $phone -Raw).Trim() }
    $env:PYTHONUTF8 = "1"
    $env:APCA_REALTIME = "1"
    $env:APCA_MIN_INTERVAL = "0.05"
    New-Item -ItemType Directory -Force "$Home2\logs" | Out-Null
    $a = @("`"$app\scripts\live_window.py`"")
    if ($Demo) { $a += "--demo" }
    Start-Process "$Home2\window-venv\Scripts\python.exe" -ArgumentList $a -WindowStyle Hidden -WorkingDirectory $app `
        -RedirectStandardOutput "$Home2\logs\window.log" -RedirectStandardError "$Home2\logs\window-error.log"
    foreach ($i in 1..60) { if (Up) { break }; Start-Sleep -Milliseconds 500 }
}
if (-not (Up)) {
    if ($Quiet) { exit 1 }
    (New-Object -ComObject WScript.Shell).Popup("没有启动成功，请把 $Home2\logs\window-error.log 发给 Claude。", 0, "实时大单") | Out-Null
    exit 1
}
Start-WindowAlerts
if ($Demo -or $Quiet) { exit 0 }
$edge = @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe", "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($edge) { Start-Process $edge "--app=$url" } else { Start-Process $url }
