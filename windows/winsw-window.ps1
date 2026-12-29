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
if (-not $env:DISCORD_WEBHOOK_URL) {
    $hookFile = "$Home2\keys.xml"
    if (Test-Path $hookFile) {
        try {
            $hookKeys = Import-Clixml $hookFile
            if ($hookKeys -and $hookKeys["DISCORD_WEBHOOK_URL"]) {
                Set-Item "env:DISCORD_WEBHOOK_URL" ([Net.NetworkCredential]::new("", $hookKeys["DISCORD_WEBHOOK_URL"]).Password.Trim())
            }
        } catch { }
    }
}
$phone = "$Home2\window-phone.txt"
if ((Test-Path $phone) -and -not $env:WINDOW_HOST) { $env:WINDOW_HOST = (Get-Content $phone -Raw).Trim() }
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:APCA_REALTIME = "1"
$env:APCA_MIN_INTERVAL = "0.05"
$env:LIVE_WINDOW_KEEP = "1"
Set-Location $app
try {
    $alertScript = "$app\scripts\window_alerts.py"
    $alertsUp = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*window_alerts.py*" }).Count -gt 0
    if ((Test-Path $alertScript) -and -not $alertsUp) {
        Start-Process $py -ArgumentList "`"$alertScript`"", "--base", "http://127.0.0.1:8765" -WindowStyle Hidden -WorkingDirectory $app
    }
} catch { }
& $py "`"$app\scripts\live_window.py`"" --port 8765
exit $LASTEXITCODE
