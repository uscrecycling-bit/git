param(
    [string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path,
    [string]$EnvFile = (Join-Path $env:LOCALAPPDATA "SQRC\discord-bot.env"),
    [string]$TaskName = "SQRC Discord Read-Only Bot"
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path -LiteralPath $RepoRoot).Path
$Runner = Join-Path $PSScriptRoot "run-sqrc-discord-task.ps1"
if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot "scripts\sqrc_discord_supervisor.py"))) {
    throw "The SQRC Discord supervisor was not found under RepoRoot."
}
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    $Python = (Get-Command python.exe -ErrorAction Stop).Source
}
$Directory = Split-Path -Parent $EnvFile
New-Item -ItemType Directory -Force -Path $Directory | Out-Null
$tokenSecure = Read-Host "Discord bot token (hidden input)" -AsSecureString
$pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($tokenSecure)
try {
    $token = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer)
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer)
}
$userIds = (Read-Host "Authorized Discord user IDs (comma-separated)").Trim()
$channelIds = (Read-Host "Authorized Discord channel IDs (comma-separated)").Trim()
if ([string]::IsNullOrWhiteSpace($token) -or [string]::IsNullOrWhiteSpace($userIds) -or [string]::IsNullOrWhiteSpace($channelIds)) {
    throw "The token and both allowlists are required."
}
if ($token.Contains([char]10) -or $token.Contains([char]13) -or $userIds.Contains([char]10) -or $userIds.Contains([char]13) -or $channelIds.Contains([char]10) -or $channelIds.Contains([char]13)) {
    throw "Values must each fit on one line."
}
$lines = @(
    "SQRC_DISCORD_BOT_TOKEN=$token",
    "SQRC_DISCORD_USER_IDS=$userIds",
    "SQRC_DISCORD_CHANNEL_IDS=$channelIds"
)
[IO.File]::WriteAllLines($EnvFile, $lines, [Text.UTF8Encoding]::new($false))
$token = $null
$lines = $null

$identity = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$acl = [Security.AccessControl.FileSecurity]::new()
$acl.SetOwner([Security.Principal.NTAccount]::new($identity))
$acl.SetAccessRuleProtection($true, $false)
$acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new(
    $identity, [Security.AccessControl.FileSystemRights]::FullControl, [Security.AccessControl.AccessControlType]::Allow
))
$acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new(
    "SYSTEM", [Security.AccessControl.FileSystemRights]::FullControl, [Security.AccessControl.AccessControlType]::Allow
))
Set-Acl -LiteralPath $EnvFile -AclObject $acl

$credential = Get-Credential -UserName $identity -Message "Windows account password for Task Scheduler (not the Discord token)."
$actionArgs = '-NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File "' + $Runner + '" -RepoRoot "' + $RepoRoot + '" -EnvFile "' + $EnvFile + '"'
$action = New-ScheduledTaskAction -Execute (Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe") -Argument $actionArgs
$trigger = New-ScheduledTaskTrigger -AtStartup -RandomDelay (New-TimeSpan -Seconds 30)
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -StartWhenAvailable -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId $identity -LogonType Password -RunLevel Limited
$definition = New-ScheduledTask -Action $action -Trigger $trigger -Settings $settings -Principal $principal
Register-ScheduledTask -TaskName $TaskName -InputObject $definition -User $credential.UserName -Password $credential.GetNetworkCredential().Password -Force | Out-Null
Start-ScheduledTask -TaskName $TaskName
Write-Output "Task installed and started. No credential value was printed."
Write-Output ("Check with: python scripts/sqrc_discord_supervisor.py status --root " + $RepoRoot)
