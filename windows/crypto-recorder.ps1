# 24/7 Binance BTC/ETH recorder. Separate from SQRC看盘 :8765.
# Restarts the Python process if it exits. Does not use Alpaca. No API key.
param([string]$Home2 = "$env:USERPROFILE\sqrc")
$ErrorActionPreference = "Stop"
$app = "$Home2\window"
$logDir = "$Home2\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
function Note($t) { $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $t"; Add-Content "$logDir\crypto-recorder.log" $line -Encoding UTF8 }

function Get-CryptoPython {
    $cryptoPy = "$Home2\crypto-venv\Scripts\python.exe"
    if (Test-Path $cryptoPy) { return $cryptoPy }
    $winPy = "$Home2\window-venv\Scripts\python.exe"
    if (Test-Path $winPy) { return $winPy }
    throw "没有找到 Python 虚拟环境。"
}

function Running {
    @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*crypto_recorder.py*" })
}

if (@(Running).Count -gt 0) { Note "already running"; exit 0 }

$py = Get-CryptoPython
$env:PYTHONUTF8 = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:CRYPTO_RECORD_FUTURES = "0"
if (-not $env:CRYPTO_BINANCE_VENUE) { $env:CRYPTO_BINANCE_VENUE = "auto" }
Note "supervisor start $py"
while ($true) {
    $p = Start-Process $py -ArgumentList "`"$app\scripts\crypto_recorder.py`"" -WorkingDirectory $app -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput "$logDir\crypto-recorder-out.log" -RedirectStandardError "$logDir\crypto-recorder-error.log"
    $p.WaitForExit()
    Note "recorder exited code $($p.ExitCode); restart in 5s"
    Start-Sleep 5
}
