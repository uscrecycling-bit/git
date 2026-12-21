param(
    [Parameter(Mandatory = $true)][string]$RepoRoot,
    [Parameter(Mandatory = $true)][string]$EnvFile
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path -LiteralPath $RepoRoot).Path
$EnvFile = (Resolve-Path -LiteralPath $EnvFile).Path
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    $Python = (Get-Command python.exe -ErrorAction Stop).Source
}
$Supervisor = Join-Path $RepoRoot "scripts\sqrc_discord_supervisor.py"
$Runtime = Join-Path $RepoRoot ".sqrc_bot_runtime"
$LogFile = Join-Path $Runtime "supervisor.log"
New-Item -ItemType Directory -Force -Path $Runtime | Out-Null
Set-Location -LiteralPath $RepoRoot
& $Python $Supervisor run --root $RepoRoot --env-file $EnvFile --log-file $LogFile
exit $LASTEXITCODE
