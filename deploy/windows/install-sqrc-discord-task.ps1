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
$EnvFile = [IO.Path]::GetFullPath($EnvFile)
$Directory = Split-Path -Parent $EnvFile
$identity = [Security.Principal.WindowsIdentity]::GetCurrent().Name

function Set-SqrcRestrictedAcl([string]$Path, [bool]$IsDirectory) {
    $acl = if ($IsDirectory) {
        [Security.AccessControl.DirectorySecurity]::new()
    } else {
        [Security.AccessControl.FileSecurity]::new()
    }
    $acl.SetOwner([Security.Principal.NTAccount]::new($identity))
    $acl.SetAccessRuleProtection($true, $false)
    foreach ($principal in @($identity, "SYSTEM")) {
        $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new(
            $principal, [Security.AccessControl.FileSystemRights]::FullControl,
            [Security.AccessControl.AccessControlType]::Allow
        ))
    }
    Set-Acl -LiteralPath $Path -AclObject $acl
    $actual = Get-Acl -LiteralPath $Path
    $rules = @($actual.GetAccessRules($true, $true, [Security.Principal.NTAccount]))
    if (-not $actual.AreAccessRulesProtected -or $rules.Count -ne 2) {
        throw "Could not verify restricted credential-path permissions."
    }
    $currentSid = ([Security.Principal.NTAccount]::new($identity)).Translate([Security.Principal.SecurityIdentifier]).Value
    $allowedSids = @($currentSid, "S-1-5-18")
    foreach ($rule in $rules) {
        $ruleSid = $rule.IdentityReference.Translate([Security.Principal.SecurityIdentifier]).Value
        if ($rule.AccessControlType -ne [Security.AccessControl.AccessControlType]::Allow -or
            $rule.FileSystemRights -ne [Security.AccessControl.FileSystemRights]::FullControl -or
            $ruleSid -notin $allowedSids) {
            throw "Credential-path permissions include an unexpected principal or right."
        }
    }
}

# Reject junctions/symlinks anywhere in the configured path before creating files.
$cursor = [IO.DirectoryInfo]::new($Directory)
while ($null -ne $cursor) {
    if (Test-Path -LiteralPath $cursor.FullName) {
        $entry = Get-Item -LiteralPath $cursor.FullName -Force
        if (($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Credential path cannot include a reparse point."
        }
    }
    $cursor = $cursor.Parent
}
if (Test-Path -LiteralPath $EnvFile) {
    throw "Refusing to overwrite an existing credential file."
}
New-Item -ItemType Directory -Force -Path $Directory | Out-Null
Set-SqrcRestrictedAcl $Directory $true

$tokenSecure = Read-Host "Discord bot token (hidden input)" -AsSecureString
$pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($tokenSecure)
try {
    $token = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer)
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer)
}
$userIds = (Read-Host "Authorized Discord user IDs (comma-separated)").Trim()
$channelIds = (Read-Host "Authorized Discord channel IDs (comma-separated)").Trim()
$messageContent = (Read-Host "Enable free-form private chat? Enter true/false (default false)").Trim().ToLowerInvariant()
if ([string]::IsNullOrWhiteSpace($messageContent)) { $messageContent = "false" }
$archiveChannelId = (Read-Host "Optional private report archive channel ID (blank disables archive)").Trim()
if ($messageContent -notin @("true", "false")) {
    $token = $null
    throw "Free-form chat setting must be true or false."
}
if ($archiveChannelId -and $archiveChannelId -notmatch '^(?!0+$)[0-9]{1,20}$') {
    $token = $null
    throw "Report archive channel ID must contain digits only."
}
if ([string]::IsNullOrWhiteSpace($token) -or [string]::IsNullOrWhiteSpace($userIds) -or [string]::IsNullOrWhiteSpace($channelIds)) {
    $token = $null
    throw "The token and both allowlists are required."
}
if ($token.Contains([char]10) -or $token.Contains([char]13) -or $userIds.Contains([char]10) -or $userIds.Contains([char]13) -or $channelIds.Contains([char]10) -or $channelIds.Contains([char]13)) {
    $token = $null
    throw "Values must each fit on one line."
}
$lines = @(
    "SQRC_DISCORD_BOT_TOKEN=$token",
    "SQRC_DISCORD_USER_IDS=$userIds",
    "SQRC_DISCORD_CHANNEL_IDS=$channelIds",
    "SQRC_DISCORD_MESSAGE_CONTENT_ENABLED=$messageContent"
)
if ($archiveChannelId) {
    $lines += "SQRC_DISCORD_REPORT_CHANNEL_ID=$archiveChannelId"
}
$token = $null
$userIds = $null
$channelIds = $null
try {
    # Create an empty file exclusively, lock down and verify its ACL, then write secrets.
    $stream = [IO.File]::Open($EnvFile, [IO.FileMode]::CreateNew,
        [IO.FileAccess]::Write, [IO.FileShare]::None)
    $stream.Dispose()
    Set-SqrcRestrictedAcl $EnvFile $false
    [IO.File]::WriteAllLines($EnvFile, $lines, [Text.UTF8Encoding]::new($false))
} catch {
    Remove-Item -LiteralPath $EnvFile -Force -ErrorAction SilentlyContinue
    $lines = $null
    throw "Credential file setup failed before safe completion."
}
$lines = $null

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
) {
    $token = $null
    throw "Report archive channel ID must contain digits only."
}
if ([string]::IsNullOrWhiteSpace($token) -or [string]::IsNullOrWhiteSpace($userIds) -or [string]::IsNullOrWhiteSpace($channelIds)) {
    $token = $null
    throw "The token and both allowlists are required."
}
if ($token.Contains([char]10) -or $token.Contains([char]13) -or $userIds.Contains([char]10) -or $userIds.Contains([char]13) -or $channelIds.Contains([char]10) -or $channelIds.Contains([char]13)) {
    $token = $null
    throw "Values must each fit on one line."
}
$lines = @(
    "SQRC_DISCORD_BOT_TOKEN=$token",
    "SQRC_DISCORD_USER_IDS=$userIds",
    "SQRC_DISCORD_CHANNEL_IDS=$channelIds",
    "SQRC_DISCORD_MESSAGE_CONTENT_ENABLED=$messageContent"
)
if ($archiveChannelId) {
    $lines += "SQRC_DISCORD_REPORT_CHANNEL_ID=$archiveChannelId"
}
$token = $null
$userIds = $null
$channelIds = $null
try {
    # Create an empty file exclusively, lock down and verify its ACL, then write secrets.
    $stream = [IO.File]::Open($EnvFile, [IO.FileMode]::CreateNew,
        [IO.FileAccess]::Write, [IO.FileShare]::None)
    $stream.Dispose()
    Set-SqrcRestrictedAcl $EnvFile $false
    [IO.File]::WriteAllLines($EnvFile, $lines, [Text.UTF8Encoding]::new($false))
} catch {
    Remove-Item -LiteralPath $EnvFile -Force -ErrorAction SilentlyContinue
    $lines = $null
    throw "Credential file setup failed before safe completion."
}
$lines = $null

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
