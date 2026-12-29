# WinSW child for the optional Binance recorder. Missing script is not an error.
# Public market data only. Never touches tailscaled.
param([string]$Home2 = $(if ($env:SQRC_HOME) { $env:SQRC_HOME } else { "$env:USERPROFILE\sqrc" }))
$ErrorActionPreference = "Stop"
$app = "$Home2\window"
$script = "$app\scripts\crypto_recorder.py"
if (-not (Test-Path $script)) { exit 0 }
$cryptoPy = "$Home2\crypto-venv\Scripts\python.exe"
$winPy = "$Home2\window-venv\Scripts\python.exe"
$py = if (Test-Path $cryptoPy) { $cryptoPy } elseif (Test-Path $winPy) { $winPy } else { $null }
if (-not $py) { throw "没有找到 Python 虚拟环境。" }
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:CRYPTO_RECORD_FUTURES = "1"
Set-Location $app
& $py "`"$script`""
exit $LASTEXITCODE
