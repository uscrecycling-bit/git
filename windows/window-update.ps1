# 自动更新实时大单窗口：先下载新版试跑，没问题才换上；换上后观察，出错退回旧版。盘中（9:20-16:20）不重启。不问钥匙。
# 手动退回：powershell -File window-update.ps1 -Rollback
# 第一次安装仍跑电脑上旧的 window-update.ps1，新的试跑和退回保护不到那一次。先单独换更新脚本，再用新脚本安装。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [string]$Ref = "main", [switch]$Force, [string]$Break = "", [switch]$Rollback, [int]$TrialSeconds = 120, [int]$WatchMinutes = 10, [int]$WatchSeconds = 0, [int]$TrialPort = 8766, [int]$StaleSeconds = 10, [switch]$FetchCheck, [string]$FetchTo = "")
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$app = "$Home2\window"
$py = "$Home2\window-venv\Scripts\python.exe"
New-Item -ItemType Directory -Force "$Home2\logs" | Out-Null
function Note($t) { $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm') $t"; Write-Host $line; Add-Content "$Home2\logs\window-update.log" $line -Encoding UTF8 }
$sqrcFetch = Join-Path $PSScriptRoot "github-fetch.ps1"
if (-not (Test-Path $sqrcFetch)) { throw "missing windows/github-fetch.ps1" }
. $sqrcFetch
function Get-SqrcRawBase {
    if ($env:SQRC_RAW_BASE) { return $env:SQRC_RAW_BASE.TrimEnd('/') }
    return "https://raw.githubusercontent.com/uscrecycling-bit/git"
}
function Get-SqrcApiBase {
    if ($env:SQRC_API_BASE) { return $env:SQRC_API_BASE.TrimEnd('/') }
    return "https://api.github.com/repos/uscrecycling-bit/git"
}
function Get-App($Ref, $to) {     # 固定到同一个版本下载，全部成功才算
    $from = $env:SQRC_FROM_DIR
    if ($from -and (Test-Path (Join-Path $from "windows\window-files.txt"))) {
        if (Test-Path $to) { Remove-Item $to -Recurse -Force }
        New-Item -ItemType Directory -Force $to | Out-Null
        foreach ($f in (Get-Content (Join-Path $from "windows\window-files.txt") | Where-Object { $_.Trim() })) {
            $src = Join-Path $from ($f.Trim() -replace '/', '\')
            $out = Join-Path $to ($f.Trim() -replace '/', '\')
            New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
            Copy-Item $src $out -Force
        }
        $sha = "$Ref"
        try {
            if (Test-Path (Join-Path $from ".git")) {
                $got = (& git -C $from rev-parse HEAD 2>$null)
                if ($got) { $sha = "$got".Trim() }
            }
        } catch { }
        $script:TargetSha = $sha
        return $sha
    }
    $base = Get-SqrcRawBase
    try { $Ref = (Invoke-SqrcGitHubRestMethod "$(Get-SqrcApiBase)/commits/$Ref").sha } catch { }
    $script:TargetSha = "$Ref"
    if (Test-Path $to) { Remove-Item $to -Recurse -Force }
    New-Item -ItemType Directory -Force $to | Out-Null
    $list = "$to\files.txt"
    Invoke-SqrcGitHubWebRequest "$base/$Ref/windows/window-files.txt" -OutFile $list
    foreach ($f in (Get-Content $list | Where-Object { $_.Trim() })) {
        $out = "$to\$($f.Trim() -replace '/', '\')"
        New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
        Invoke-SqrcGitHubWebRequest "$base/$Ref/$($f.Trim())" -OutFile $out
    }
    Remove-Item $list
    return "$Ref"
}
function Up($port) { try { @((Invoke-RestMethod -UseBasicParsing "http://127.0.0.1:$port/data" -TimeoutSec 5).options).Count -ge 0 } catch { $false } }
function Running { @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*$app\scripts\live_window.py*" }) }
function ServiceInstalled($name) { [bool](Get-Service -Name $name -ErrorAction SilentlyContinue) }
function Halt {
    # Prefer the WinSW service so a crash-restart cannot race the file swap. Never touch tailscaled.
    if (ServiceInstalled "SQRCWindow") {
        Stop-Service -Name "SQRCWindow" -Force -ErrorAction SilentlyContinue
        $deadline = (Get-Date).AddSeconds(8)
        while ((Get-Date) -lt $deadline) {
            $svc = Get-Service -Name "SQRCWindow" -ErrorAction SilentlyContinue
            if (-not $svc -or $svc.Status -ne "Running") { break }
            Start-Sleep -Milliseconds 200
        }
    }
    if (ServiceInstalled "SQRCCrypto") {
        Stop-Service -Name "SQRCCrypto" -Force -ErrorAction SilentlyContinue
    }
    Running | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Milliseconds 400
}
function Install-WindowDeps {
    # Existing PCs may still be on an old window-venv. zstandard is required for
    # compact sidecars; a failed install must not stop 8765. Works on 3.12–3.15.
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if (-not (Test-Path $py)) { Note "没有 window-venv，跳过 zstandard 安装"; return }
        & $py -c "import zstandard" 2>$null
        if ($LASTEXITCODE -ne 0) {
            & $py -m pip install -q --disable-pip-version-check "zstandard>=0.23" 2>&1 | Out-Null
            if ($LASTEXITCODE -ne 0) { Note "zstandard 安装失败，旧 jsonl 保持只读" }
        }
        & $py -c "import websocket, msgpack" 2>$null
        if ($LASTEXITCODE -ne 0) {
            & $py -m pip install -q --disable-pip-version-check "websocket-client>=1.8,<2" "msgpack>=1.0" 2>&1 | Out-Null
            if ($LASTEXITCODE -ne 0) { Note "OPRA websocket 依赖安装失败，8765 继续用 REST" }
        }
    } catch {
        Note "zstandard 安装失败，旧 jsonl 保持只读"
    } finally {
        $ErrorActionPreference = $prev
    }
}
function Install-CryptoDeps {
    # Optional. Uses crypto-venv only. Failure only warns.
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $req = "$app\windows\crypto-requirements.txt"
        if (-not (Test-Path $req)) { $req = "$app.new\windows\crypto-requirements.txt" }
        if (-not (Test-Path $req)) { Note "加密依赖清单不存在，跳过 cryptofeed 安装"; return }
        $cryptoPy = "$Home2\crypto-venv\Scripts\python.exe"
        if (-not (Test-Path $cryptoPy)) {
            $created = $false
            foreach ($ver in @("-3.13", "-3")) {
                try {
                    & py $ver -m venv "$Home2\crypto-venv" 2>&1 | Out-Null
                    if (Test-Path "$Home2\crypto-venv\Scripts\python.exe") { $created = $true; break }
                } catch { }
            }
            if (-not $created) { Note "没有可用的 py，跳过 cryptofeed 安装"; return }
            $cryptoPy = "$Home2\crypto-venv\Scripts\python.exe"
        }
        if (-not (Test-Path $cryptoPy)) { Note "没有 crypto-venv，跳过 cryptofeed 安装"; return }
        & $cryptoPy -m pip install -q --disable-pip-version-check -r $req 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) { Note "cryptofeed 安装失败，8765 继续运行" }
    } catch {
        Note "cryptofeed 安装失败，8765 继续运行"
    } finally {
        $ErrorActionPreference = $prev
    }
}
function Stop-CryptoRecorder {
    # Best-effort so Swap can replace crypto_recorder.py. Failure must not stop 8765.
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if (ServiceInstalled "SQRCCrypto") {
            Stop-Service -Name "SQRCCrypto" -Force -ErrorAction SilentlyContinue
        }
        Get-CimInstance Win32_Process -Filter "Name like 'python%' or Name like 'powershell%'" |
            Where-Object { $_.CommandLine -like "*crypto_recorder.py*" -or $_.CommandLine -like "*crypto-recorder.ps1*" } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    } catch { }
    finally { $ErrorActionPreference = $prev }
}
function Start-CryptoRecorder {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if (ServiceInstalled "SQRCCrypto") {
            Start-Service -Name "SQRCCrypto" -ErrorAction SilentlyContinue
            return
        }
        if (Test-Path "$app\windows\crypto-recorder.ps1") {
            Start-Process powershell.exe -ArgumentList "-NoProfile", "-WindowStyle", "Hidden", "-ExecutionPolicy", "Bypass", "-File", "`"$app\windows\crypto-recorder.ps1`"", "-Home2", "`"$Home2`"" -WindowStyle Hidden
        }
    } catch {
        Note "加密录制没有启动，8765 继续运行"
    } finally {
        $ErrorActionPreference = $prev
    }
}
function Swap($from) {     # 保留 data\（每日资金流、暗池、OI 快照、同步的 CSV 历史），只换代码文件
    Get-ChildItem $app -Force | Where-Object { $_.Name -ne "data" } | Remove-Item -Recurse -Force
    Get-ChildItem $from -Force | Where-Object { $_.Name -ne "data" } | Copy-Item -Destination $app -Recurse -Force }
function Open-Quiet {     # 服务已装就 start；否则沿用原来的进程启动。间隔控制在几秒内。
    if (ServiceInstalled "SQRCWindow") {
        Start-Service -Name "SQRCWindow" -ErrorAction SilentlyContinue
        if (ServiceInstalled "SQRCCrypto") { Start-Service -Name "SQRCCrypto" -ErrorAction SilentlyContinue }
        foreach ($i in 1..40) { if (Up 8765) { return $true }; Start-Sleep -Milliseconds 250 }
        return $false
    }
    $q = Start-Process powershell.exe -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$app\windows\window.ps1`"", "-Home2", "`"$Home2`"", "-Quiet" -WindowStyle Hidden -PassThru
    $null = $q.Handle
    $q.WaitForExit(90000) -and $q.ExitCode -eq 0
}
function Stop-Trial {
    Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*live_window.py*" -and $_.CommandLine -like "*--trial*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*$app.new\scripts\live_window.py*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}
function Copy-TrialData($fromApp, $toApp) {
    # 只复制最近一天的大单和暗池，以及小文件。不复制 nbbo_quotes，不改正在用的 data。
    $src = "$fromApp\data"
    $dst = "$toApp\data"
    $trialPy = "$toApp\scripts\window_trial.py"
    if (-not (Test-Path $trialPy)) { $trialPy = "$fromApp\scripts\window_trial.py" }
    if ((Test-Path $trialPy) -and (Test-Path $py)) {
        & $py $trialPy copy-trial-data --src $src --dst $dst | ForEach-Object { if ($_ -and $_ -ne "copy ok") { Note $_ } }
        return
    }
    New-Item -ItemType Directory -Force $dst | Out-Null
}
function Save-Env($name) {
    if (Test-Path "Env:$name") { return (Get-Item "Env:$name").Value }
    return $null
}
function Restore-Env($name, $old) {
    if ($null -eq $old) { Remove-Item "Env:$name" -ErrorAction SilentlyContinue }
    else { Set-Item "Env:$name" $old }
}
function Copy-CodeOnly($from, $to) {
    if (Test-Path $to) { Remove-Item $to -Recurse -Force }
    New-Item -ItemType Directory -Force $to | Out-Null
    Get-ChildItem $from -Force | Where-Object { $_.Name -ne "data" } | Copy-Item -Destination $to -Recurse -Force
}
function Test-TrialSmoke($port, $dataRoot) {
    $trialPy = "$app.new\scripts\window_trial.py"
    if (-not (Test-Path $trialPy)) { $trialPy = "$app\scripts\window_trial.py" }
    if (-not (Test-Path $trialPy)) { return $false }
    & $py $trialPy smoke --port $port --data-root $dataRoot
    return ($LASTEXITCODE -eq 0)
}
function Test-PageReady {
    # 换上之后 30 秒内：/data 的 now 要往前走；当天有记录时期权单数不能是 0；page_age_s < 10 且 page_error 为空。
    $trialPy = "$app\scripts\window_trial.py"
    if (-not (Test-Path $trialPy)) { $script:PageReason = "missing window_trial.py"; return $false }
    $out = & $py $trialPy page-check --port 8765 --seconds 30 --data-root "$app" 2>&1
    $script:PageReason = (($out | Out-String).Trim())
    return ($LASTEXITCODE -eq 0)
}
function Watch-Live($minutes, $stale, $seconds) {
    $trialPy = "$app\scripts\window_trial.py"
    if (-not (Test-Path $trialPy)) { return (Up 8765) }
    $sec = 0
    if ($seconds -gt 0) { $sec = [int]$seconds }
    elseif ($minutes -gt 0) { $sec = [Math]::Max(1, [int]$minutes * 60) }
    if ($sec -le 0) { return $true }
    & $py $trialPy watch --port 8765 --seconds $sec --stale $stale
    if ($LASTEXITCODE -ne 0) { return $false }
    if (-not (Running) -and -not ((ServiceInstalled "SQRCWindow") -and ((Get-Service -Name "SQRCWindow").Status -eq "Running"))) { return $false }
    return $true
}
function Protect-LiveData {
    # 退回前先留下当天大单。只恢复旧程序，数据只合并、不缩短。
    $keep = "$Home2\window-data-keep"
    if (Test-Path $keep) { Remove-Item $keep -Recurse -Force }
    New-Item -ItemType Directory -Force $keep | Out-Null
    foreach ($kind in @("ocim01", "dark")) {
        $src = "$app\data\live_window\$kind"
        if (Test-Path $src) { Copy-Item $src "$keep\$kind" -Recurse -Force }
    }
}
function Restore-KeptData {
    # 旧程序里可能没有 window_trial.py，所以用退回前留下的那一份来合并。
    $keep = "$Home2\window-data-keep"
    $trialPy = "$Home2\window-trial-keep.py"
    if (-not (Test-Path $keep) -or -not (Test-Path $trialPy)) { return }
    & $py $trialPy merge-keep-data --live "$app\data" --kept $keep | ForEach-Object { if ($_ -and $_ -ne "keep ok") { Note $_ } }
}
function Restore-Old($reason) {
    Protect-LiveData
    if (Test-Path "$app\scripts\window_trial.py") { Copy-Item "$app\scripts\window_trial.py" "$Home2\window-trial-keep.py" -Force }
    Halt
    Stop-CryptoRecorder
    Stop-Trial
    if (Test-Path "$app.old") { Swap "$app.old" }
    Restore-KeptData
    Open-Quiet | Out-Null
    Start-CryptoRecorder
    if ($script:TargetSha) { Set-Content "$Home2\window-skip-sha.txt" $script:TargetSha -Encoding ASCII }
    # 手动退回后，当前编号要改回旧版。自动退回时当前编号还是旧版，不要再往前改。
    $currentFile = "$Home2\window-current-sha.txt"
    $previousFile = "$Home2\window-previous-sha.txt"
    if ($script:TargetSha -and (Test-Path $currentFile) -and ((Get-Content $currentFile -Raw).Trim() -eq $script:TargetSha)) {
        if (Test-Path $previousFile) {
            $previous = (Get-Content $previousFile -Raw).Trim()
            if ($previous) { Set-Content $currentFile $previous -Encoding ASCII }
            else { Remove-Item $currentFile -ErrorAction SilentlyContinue }
        } else {
            Remove-Item $currentFile -ErrorAction SilentlyContinue
        }
    }
    Note "已退回旧版 [rollback] $reason"
}

if ($FetchCheck) {
    if (-not $FetchTo) { $FetchTo = Join-Path $env:TEMP "sqrc-fetch-check" }
    Get-App $Ref $FetchTo | Out-Null
    if (-not (Test-Path (Join-Path (Join-Path $FetchTo "scripts") "live_window.py"))) { throw "download branch did not fetch live_window.py" }
    Write-Host "fetch ok"
    exit 0
}

if ($Rollback) {
    # 退回是急救，盘中也可以执行。手动退回发生在 Get-App 之前，所以用上次成功更新记下的版本。
    if (-not (Test-Path "$app.old")) { Note "没有旧版可退回 [keep]"; exit 0 }
    $currentFile = "$Home2\window-current-sha.txt"
    if (-not $script:TargetSha -and (Test-Path $currentFile)) {
        $script:TargetSha = (Get-Content $currentFile -Raw).Trim()
    }
    Restore-Old "手动退回"
    exit 0
}

$et = [TimeZoneInfo]::ConvertTimeFromUtc([datetime]::UtcNow, [TimeZoneInfo]::FindSystemTimeZoneById("Eastern Standard Time"))
$t = $et.ToString("HH:mm")
if (-not $Force -and $et.DayOfWeek -notin "Saturday", "Sunday" -and $t -ge "09:20" -and $t -le "16:20") { Note "盘中不更新"; exit 0 }

try { $gotSha = Get-App $Ref "$app.new" } catch { Note "没有下载成功，继续用旧版"; exit 0 }
$skipFile = "$Home2\window-skip-sha.txt"
$rolled = ""
if (Test-Path $skipFile) { $rolled = (Get-Content $skipFile -Raw).Trim() }
if (-not $Force -and $rolled -and $gotSha -and ($gotSha -eq $rolled -or $gotSha.StartsWith($rolled) -or $rolled.StartsWith($gotSha))) {
    Remove-Item "$app.new" -Recurse -Force -ErrorAction SilentlyContinue
    Note "这个版本刚退回过，等 main 有新提交再装 [keep]"
    exit 0
}
if ($Break) {
    # 只给自动测试用。可以是源码，也可以是文件路径，避免多行参数被拆开。
    $breakText = $Break
    if (Test-Path -LiteralPath $Break) { $breakText = Get-Content -LiteralPath $Break -Raw }
    Set-Content "$app.new\scripts\live_window.py" $breakText
}
$changed = Get-ChildItem "$app.new" -Recurse -File | Where-Object {
    $old = "$app$($_.FullName.Substring("$app.new".Length))"
    -not (Test-Path $old) -or (Get-FileHash $old).Hash -ne (Get-FileHash $_.FullName).Hash }
if (-not $changed) { Remove-Item "$app.new" -Recurse -Force; Note "已经是最新 [same]"; exit 0 }

# 先在另一个端口试跑新版：不连 OPRA，数据用副本。旧版继续占 8765。
$prevOpra = Save-Env "LIVE_WINDOW_OPRA_WS"
$prevCrypto = Save-Env "CRYPTO_RECORDER"
$prevKeep = Save-Env "LIVE_WINDOW_KEEP"
$env:PYTHONUTF8 = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:LIVE_WINDOW_OPRA_WS = "0"
$env:CRYPTO_RECORDER = "0"
$env:LIVE_WINDOW_KEEP = "1"
Copy-TrialData $app "$app.new"
& $py "$app.new\scripts\window_trial.py" imports
if ($LASTEXITCODE -ne 0) {
    Restore-Env "LIVE_WINDOW_OPRA_WS" $prevOpra
    Restore-Env "CRYPTO_RECORDER" $prevCrypto
    Restore-Env "LIVE_WINDOW_KEEP" $prevKeep
    Remove-Item "$app.new" -Recurse -Force -ErrorAction SilentlyContinue
    Note "新版导入失败，继续用旧版 [keep]"
    exit 0
}
$p = Start-Process powershell.exe -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$app.new\windows\window.ps1`"", "-Home2", "`"$Home2`"", "-App", "`"$app.new`"", "-Trial", "-Port", "$TrialPort", "-Quiet" -WindowStyle Hidden -PassThru
$good = $false
$deadline = (Get-Date).AddSeconds([Math]::Max(8, $TrialSeconds))
while ((Get-Date) -lt $deadline) {
    Start-Sleep 1
    if ((Up $TrialPort) -and (Test-TrialSmoke $TrialPort "$app.new")) { $good = $true; break }
    if ($p.HasExited -and $p.ExitCode -ne 0 -and -not (Up $TrialPort)) { break }
}
Stop-Trial
Start-Sleep 1
Restore-Env "LIVE_WINDOW_OPRA_WS" $prevOpra
Restore-Env "CRYPTO_RECORDER" $prevCrypto
Restore-Env "LIVE_WINDOW_KEEP" $prevKeep
if (-not $good) { Remove-Item "$app.new" -Recurse -Force; Note "新版试开失败，继续用旧版 [keep]"; exit 0 }

$was = (@(Running).Count -gt 0) -or ((ServiceInstalled "SQRCWindow") -and ((Get-Service -Name "SQRCWindow").Status -eq "Running"))
Copy-CodeOnly $app "$app.old"
if ($was) { Halt }
Stop-CryptoRecorder
Swap "$app.new"
$rolled = $false
if ($was -and -not (Open-Quiet)) {
    Restore-Old "新版打不开"
    $rolled = $true
} elseif ($was -and -not (Test-PageReady)) {
    Restore-Old "装完画面没有更新 $script:PageReason"
    $rolled = $true
} elseif ($was -and -not (Watch-Live $WatchMinutes $StaleSeconds $WatchSeconds)) {
    Restore-Old "观察期内健康检查失败或进程退出"
    $rolled = $true
} else {
    Remove-Item "$Home2\window-skip-sha.txt" -ErrorAction SilentlyContinue
    $currentFile = "$Home2\window-current-sha.txt"
    if (Test-Path $currentFile) {
        $previous = (Get-Content $currentFile -Raw).Trim()
        if ($previous) { Set-Content "$Home2\window-previous-sha.txt" $previous -Encoding ASCII }
    }
    if ($script:TargetSha) { Set-Content $currentFile $script:TargetSha -Encoding ASCII }
    Note "已更新 [updated]"
}
# 8765 已经按原路径换上或退回。zstandard / cryptofeed 失败不得改退出码，也不得再停窗口。
Install-WindowDeps
Install-CryptoDeps
Start-CryptoRecorder
# Register the post-close cleanup task if missing. Dry-run until David re-runs setup with -Delete.
# Failure must not stop 8765 or SQRC BOT.
try {
    if (-not (Get-ScheduledTask -TaskName "SQRC 录制清理" -ErrorAction SilentlyContinue)) {
        $setup = "$app\windows\recording-cleanup-setup.ps1"
        if (Test-Path $setup) {
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $setup -Home2 $Home2 | Out-Null
        }
    }
} catch {
    Note "录制清理计划任务没有登记，8765 继续运行"
}
Remove-Item "$app.new" -Recurse -Force -ErrorAction SilentlyContinue
exit 0
