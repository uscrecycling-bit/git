# GitHub download helper: optional GITHUB_TOKEN / GH_TOKEN; retry 429 and 5xx using Retry-After.
# Used by install and update scripts. Never prints the token.
function Get-SqrcGitHubToken {
    foreach ($name in @("GITHUB_TOKEN", "GH_TOKEN")) {
        $v = [Environment]::GetEnvironmentVariable($name)
        if ($v) { return $v }
    }
    return ""
}

function Get-SqrcRetryWait([object]$Response, [int]$Attempt) {
    $wait = [Math]::Min(32, [Math]::Pow(2, [Math]::Max(1, $Attempt)))
    if (-not $Response) { return [int]$wait }
    $raw = $null
    try { $raw = $Response.Headers["Retry-After"] } catch { }
    if (-not $raw) { return [int]$wait }
    $seconds = 0
    if ([int]::TryParse([string]$raw, [ref]$seconds) -and $seconds -gt 0) {
        return [Math]::Min(60, $seconds)
    }
    try {
        $when = [DateTime]::Parse([string]$raw).ToUniversalTime()
        $delta = [int][Math]::Ceiling(($when - [DateTime]::UtcNow).TotalSeconds)
        if ($delta -gt 0) { return [Math]::Min(60, $delta) }
    } catch { }
    return [int]$wait
}

function Invoke-SqrcGitHubWebRequest {
    param(
        [Parameter(Mandatory = $true)][string]$Uri,
        [string]$OutFile = "",
        [int]$TimeoutSec = 60,
        [int]$MaxAttempts = 6
    )
    $headers = @{}
    $token = Get-SqrcGitHubToken
    if ($token) { $headers["Authorization"] = "Bearer $token" }
    for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
        try {
            if ($OutFile) {
                Invoke-WebRequest -UseBasicParsing -Headers $headers -Uri $Uri -OutFile $OutFile -TimeoutSec $TimeoutSec | Out-Null
                return
            }
            return Invoke-WebRequest -UseBasicParsing -Headers $headers -Uri $Uri -TimeoutSec $TimeoutSec
        } catch {
            $resp = $null
            $code = 0
            try { $resp = $_.Exception.Response; if ($resp) { $code = [int]$resp.StatusCode } } catch { }
            $retry = ($code -eq 429) -or ($code -ge 500 -and $code -le 599)
            if (-not $retry -or $attempt -ge $MaxAttempts) { throw }
            Start-Sleep -Seconds (Get-SqrcRetryWait $resp $attempt)
        }
    }
}

function Invoke-SqrcGitHubRestMethod {
    param(
        [Parameter(Mandatory = $true)][string]$Uri,
        [int]$TimeoutSec = 60,
        [int]$MaxAttempts = 6
    )
    $headers = @{}
    $token = Get-SqrcGitHubToken
    if ($token) { $headers["Authorization"] = "Bearer $token" }
    for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
        try {
            return Invoke-RestMethod -UseBasicParsing -Headers $headers -Uri $Uri -TimeoutSec $TimeoutSec
        } catch {
            $resp = $null
            $code = 0
            try { $resp = $_.Exception.Response; if ($resp) { $code = [int]$resp.StatusCode } } catch { }
            $retry = ($code -eq 429) -or ($code -ge 500 -and $code -le 599)
            if (-not $retry -or $attempt -ge $MaxAttempts) { throw }
            Start-Sleep -Seconds (Get-SqrcRetryWait $resp $attempt)
        }
    }
}
