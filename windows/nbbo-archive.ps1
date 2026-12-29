# Pack local 8765 NBBO quotes into Parquet shards for the private repo.
# Home PC uploads. Does not call Alpaca.
param(
    [string]$Home2 = "$env:USERPROFILE\sqrc",
    [string]$Day = "",
    [string]$Out = "$env:USERPROFILE\sqrc-data"
)
$ErrorActionPreference = "Stop"
$app = "$Home2\window"
$py = if (Test-Path "$Home2\window-venv\Scripts\python.exe") { "$Home2\window-venv\Scripts\python.exe" } else { "python" }
if (-not $Day) {
    # Default to today so a finished hour can be packed during the session.
    $Day = [System.TimeZoneInfo]::ConvertTimeBySystemTimeZoneId([datetime]::UtcNow, "Eastern Standard Time").ToString("yyyy-MM-dd")
}
New-Item -ItemType Directory -Force $Out | Out-Null
& $py "$app\scripts\nbbo_archive.py" --day $Day --nbbo "$app\data\live_window\nbbo" --tape "$app\data\live_window\nbbo_quotes" --ocim01 "$app\data\live_window\ocim01" --out $Out --closed-hours-only
if ($LASTEXITCODE -ne 0) { throw "nbbo archive failed" }
Write-Host "packed $Day into $Out (option_nbbo_quotes). Upload from this PC to uscrecycling-bit/sqrc-data."
