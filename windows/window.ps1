# 打开“实时大单”窗口：解开钥匙（只放进这个程序的环境变量），启动本机程序，再开窗口。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [switch]$Demo, [switch]$Quiet)
$ErrorActionPreference = "Stop"
$app = "$Home2\window"
$url = "http://127.0.0.1:8765"
function Up { try { $c = (Invoke-WebRequest -UseBasicParsing $url -TimeoutSec 2).Content; $c -like "*SQRC看盘*" -or $c -like "*实时大单*" } catch { $false } }
function CryptoUp { @(Get-CimInstance Win32_Process -Filter "Name like 'python%' or Name like 'powershell%'" | Where-Object { $_.CommandLine -like "*crypto_recorder.py*" -or $_.CommandLine -like "*crypto-recorder.ps1*" }).Count -gt 0 }
try {
    if ($env:CRYPTO_RECORDER -in @("1", "true", "yes", "on")) {
        $cryptoSvc = Get-Service -Name "SQRCCrypto" -ErrorAction SilentlyContinue
        if ($cryptoSvc) {
            if ($cryptoSvc.Status -ne "Running") { Start-Service -Name "SQRCCrypto" -ErrorAction SilentlyContinue }
        } elseif (-not (CryptoUp) -and (Test-Path "$app\windows\crypto-recorder.ps1")) {
            Start-Process powershell.exe -ArgumentList "-NoProfile", "-WindowStyle", "Hidden", "-ExecutionPolicy", "Bypass", "-File", "`"$app\windows\crypto-recorder.ps1`"", "-Home2", "`"$Home2`"" -WindowStyle Hidden
        }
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
    if (-not $env:SQRC_ALPACA_TIER) { $env:SQRC_ALPACA_TIER = "free" }
    if ($env:SQRC_ALPACA_TIER -ne "free") { $env:APCA_REALTIME = "1" }
    if (-not $env:APCA_REST_PER_MIN) { $env:APCA_REST_PER_MIN = "180" }
    if (-not $env:SQRC_RATE_BUDGET_PATH) { $env:SQRC_RATE_BUDGET_PATH = "$Home2\logs\alpaca-rate-budget.json" }
    if (-not $env:APCA_MIN_INTERVAL) { $env:APCA_MIN_INTERVAL = "0.34" }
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
if ($Demo) {
    $ready = $false
    foreach ($i in 1..40) {
        try {
            $d = Invoke-RestMethod -UseBasicParsing "$url/data" -TimeoutSec 2
            if (@($d.options).Count -ge 5 -and @($d.dark).Count -ge 5) { $ready = $true; break }
        } catch { }
        Start-Sleep -Milliseconds 500
    }
    if (-not $ready) { exit 1 }
}
if ($Demo -or $Quiet) { exit 0 }
$edge = @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe", "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($edge) { Start-Process $edge "--app=$url" } else { Start-Process $url }
