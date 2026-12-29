# Stop and remove SQRC WinSW services. Leaves recorded data, logs, and tailscaled alone.
param([string]$Home2 = "$env:USERPROFILE\sqrc")
$ErrorActionPreference = "Stop"
$svcDir = "$Home2\services"
foreach ($id in @("SQRCWindow", "SQRCCrypto")) {
    $svc = Get-Service -Name $id -ErrorAction SilentlyContinue
    if (-not $svc) { continue }
    $exe = "$svcDir\$id.exe"
    if (Test-Path $exe) {
        if ($svc.Status -eq "Running") { & $exe stop | Out-Null }
        & $exe uninstall | Out-Null
    } else {
        if ($svc.Status -eq "Running") { Stop-Service -Name $id -Force -ErrorAction SilentlyContinue }
        & sc.exe delete $id | Out-Null
    }
    Write-Host "已删除服务 $id"
}
Write-Host "tailscaled 未改动。"
