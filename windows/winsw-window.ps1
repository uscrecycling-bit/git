# WinSW child for SQRC看盘. Loads APCA_* from the existing environment or the
# local DPAPI file. Never writes secrets. Binds 127.0.0.1 only. Leaves Tailscale alone.
param([string]$Home2 = $(if ($env:SQRC_HOME) { $env:SQRC_HOME } else { "$env:USERPROFILE\sqrc" }))
$ErrorActionPreference = "Stop"
$app = "$Home2\window"
$py = "$Home2\window-venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "没有找到 $py" }
if (-not $env:APCA_API_KEY_ID -or -not $env:APCA_API_SECRET_KEY) {
    $keyFile = "$Home2\window-keys.xml"
    if (Test-Path $keyFile) {
        $keys = Import-Clixml $keyFile
        foreach ($k in $keys.Keys) {
            if (-not (Get-Item "env:$k" -ErrorAction SilentlyContinue)) {
                Set-Item "env:$k" ([Net.NetworkCredential]::new("", $keys[$k]).Password.Trim())
            }
        }
    }
}
$phone = "$Home2\window-phone.txt"
if ((Test-Path $phone) -and -not $env:WINDOW_HOST) { $env:WINDOW_HOST = (Get-Content $phone -Raw).Trim() }
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
if (-not $env:SQRC_ALPACA_TIER) { $env:SQRC_ALPACA_TIER = "free" }
if ($env:SQRC_ALPACA_TIER -ne "free") { $env:APCA_REALTIME = "1" }
if (-not $env:APCA_REST_PER_MIN) { $env:APCA_REST_PER_MIN = "180" }
if (-not $env:SQRC_RATE_BUDGET_PATH) { $env:SQRC_RATE_BUDGET_PATH = "$Home2\logs\alpaca-rate-budget.json" }
$env:CRYPTO_RECORDER = "0"
if (-not $env:APCA_MIN_INTERVAL -or $env:APCA_MIN_INTERVAL -eq "0.05") { $env:APCA_MIN_INTERVAL = "0.34" }
$env:LIVE_WINDOW_KEEP = "1"
Set-Location $app
& $py "`"$app\scripts\live_window.py`"" --port 8765
exit $LASTEXITCODE
