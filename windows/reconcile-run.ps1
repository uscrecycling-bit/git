# 收盘对账启动器：读取本机钥匙，设置免费档和共享限速。不写密钥，不启动加密录制。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [string]$Day = "")
$ErrorActionPreference = "Stop"
$app = "$Home2\window"
$py = "$Home2\window-venv\Scripts\python.exe"
$script = "$app\scripts\after_close_reconcile.py"
if (-not (Test-Path $py)) { throw "没有找到 $py" }
if (-not (Test-Path $script)) { throw "没有找到 $script" }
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
if (-not $env:SQRC_ALPACA_TIER) { $env:SQRC_ALPACA_TIER = "free" }
if (-not $env:APCA_REST_PER_MIN) { $env:APCA_REST_PER_MIN = "180" }
if (-not $env:SQRC_RATE_BUDGET_PATH) { $env:SQRC_RATE_BUDGET_PATH = "$Home2\logs\alpaca-rate-budget.json" }
$env:CRYPTO_RECORDER = "0"
$env:PYTHONUTF8 = "1"
if (-not $Day) {
    $et = [TimeZoneInfo]::ConvertTimeFromUtc([datetime]::UtcNow, [TimeZoneInfo]::FindSystemTimeZoneById("Eastern Standard Time"))
    # 20:00 以后窗口已换到下一交易日；对账仍处理刚结束的这一天。
    if ($et.Hour -lt 20) { $et = $et.AddDays(-1) }
    while ($et.DayOfWeek -eq "Saturday" -or $et.DayOfWeek -eq "Sunday") { $et = $et.AddDays(-1) }
    $Day = $et.ToString("yyyy-MM-dd")
}
New-Item -ItemType Directory -Force "$Home2\logs" | Out-Null
& $py $script --day $Day --data-root "$app\data\live_window"
exit $LASTEXITCODE
