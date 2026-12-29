# Pack yesterday UTC crypto runtime files into Parquet shards for the private repo.
# Home PC uploads. Do not run a Binance download from GitHub Actions (US runners may be geo-blocked).
param(
    [string]$Home2 = "$env:USERPROFILE\sqrc",
    [string]$Day = "",
    [string]$Out = "$env:USERPROFILE\sqrc-data"
)
$ErrorActionPreference = "Stop"
$app = "$Home2\window"
$py = if (Test-Path "$Home2\crypto-venv\Scripts\python.exe") { "$Home2\crypto-venv\Scripts\python.exe" } else { "$Home2\window-venv\Scripts\python.exe" }
if (-not $Day) {
    $Day = [datetime]::UtcNow.AddDays(-1).ToString("yyyy-MM-dd")
}
New-Item -ItemType Directory -Force $Out | Out-Null
& $py "$app\scripts\crypto_archive.py" --day $Day --runtime "$app\data\live_window\crypto" --out $Out
if ($LASTEXITCODE -ne 0) { throw "crypto archive failed" }
Write-Host "packed $Day into $Out (crypto_trades / crypto_book / crypto_quality). Upload from this PC to uscrecycling-bit/sqrc-data."
