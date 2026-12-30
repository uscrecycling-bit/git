# 打开“实时大单”窗口：解开钥匙（只放进这个程序的环境变量），启动本机程序，再开窗口。
# -Trial 只给升级器试跑：旁路端口、不连 OPRA websocket、不启动加密录制、不打开浏览器。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [switch]$Demo, [switch]$Quiet, [switch]$Trial, [int]$Port = 8765, [string]$App = "")
$ErrorActionPreference = "Stop"
if (-not $App) { $App = "$Home2\window" }
$app = $App
$url = "http://127.0.0.1:$Port"
function Up { try { $c = (Invoke-WebRequest -UseBasicParsing $url -TimeoutSec 2).Content; $c -like "*SQRC看盘*" -or $c -like "*实时大单*" -or $c -like "*Options*" } catch { $false } }
function CryptoUp { @(Get-CimInstance Win32_Process -Filter "Name like 'python%' or Name like 'powershell%'" | Where-Object { $_.CommandLine -like "*crypto_recorder.py*" -or $_.CommandLine -like "*crypto-recorder.ps1*" }).Count -gt 0 }
if (-not $Trial) {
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
    if ($svc -and $Port -eq 8765) {
        if ($svc.Status -ne "Running") { Start-Service -Name "SQRCWindow" -ErrorAction SilentlyContinue }
        foreach ($i in 1..40) { if (Up) { break }; Start-Sleep -Milliseconds 250 }
    }
}
}
if (-not (Up)) {
    if (-not $Trial) {
        $keys = Import-Clixml "$Home2\window-keys.xml"
        foreach ($k in $keys.Keys) { Set-Item "env:$k" ([Net.NetworkCredential]::new("", $keys[$k]).Password.Trim()) }
        $phone = "$Home2\window-phone.txt"     # 装过手机访问才有
        if (Test-Path $phone) { $env:WINDOW_HOST = (Get-Content $phone -Raw).Trim() }
        $env:APCA_REALTIME = "1"
        $env:APCA_MIN_INTERVAL = "0.05"
    } else {
        $env:LIVE_WINDOW_OPRA_WS = "0"
        $env:SQRC_WINDOW_TRIAL = "1"
        $env:CRYPTO_RECORDER = "0"
        $env:LIVE_WINDOW_KEEP = "1"
        Remove-Item Env:WINDOW_HOST -ErrorAction SilentlyContinue
    }
    $env:PYTHONUTF8 = "1"
    New-Item -ItemType Directory -Force "$Home2\logs" | Out-Null
    $a = @("`"$app\scripts\live_window.py`"")
    if ($Port -ne 8765) { $a += @("--port", "$Port") }
    if ($Demo) { $a += "--demo" }
    if ($Trial) { $a += "--trial" }
    $outLog = if ($Trial) { "$Home2\logs\window-trial.log" } else { "$Home2\logs\window.log" }
    $errLog = if ($Trial) { "$Home2\logs\window-trial-error.log" } else { "$Home2\logs\window-error.log" }
    Start-Process "$Home2\window-venv\Scripts\python.exe" -ArgumentList $a -WindowStyle Hidden -WorkingDirectory $app `
        -RedirectStandardOutput $outLog -RedirectStandardError $errLog
    foreach ($i in 1..60) { if (Up) { break }; Start-Sleep -Milliseconds 500 }
}
if (-not (Up)) {
    if ($Quiet -or $Trial) { exit 1 }
    (New-Object -ComObject WScript.Shell).Popup("没有启动成功，请把 $Home2\logs\window-error.log 发给 Claude。", 0, "实时大单") | Out-Null
    exit 1
}
if ($Demo -or $Quiet -or $Trial) { exit 0 }
$edge = @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe", "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($edge) { Start-Process $edge "--app=$url" } else { Start-Process $url }
