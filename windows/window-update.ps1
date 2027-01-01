# 自动更新实时大单窗口：先下载新版试跑，没问题才换上；换上后打不开就退回旧版。盘中（9:20-16:20）不更新。不问钥匙。
param(
    [string]$Home2 = "$env:USERPROFILE\sqrc",
    [string]$Ref = "main",
    [switch]$Force,
    [string]$Break = "",
    [int]$TrialSeconds = 60,
    [int]$RollbackMinutes = 30,
    [int]$MemoryCapMB = 2048
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$app = "$Home2\window"
$py = "$Home2\window-venv\Scripts\python.exe"
New-Item -ItemType Directory -Force "$Home2\logs" | Out-Null
function Note($t) { $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm') $t"; Write-Host $line; Add-Content "$Home2\logs\window-update.log" $line -Encoding UTF8 }
function Get-App($Ref, $to) {     # 固定到同一个版本下载，全部成功才算
    $base = "https://raw.githubusercontent.com/uscrecycling-bit/git"
    try { $Ref = (Invoke-RestMethod -UseBasicParsing "https://api.github.com/repos/uscrecycling-bit/git/commits/$Ref").sha } catch { }
    if (Test-Path $to) { Remove-Item $to -Recurse -Force }
    New-Item -ItemType Directory -Force $to | Out-Null
    $list = "$to\files.txt"
    Invoke-WebRequest -UseBasicParsing "$base/$Ref/windows/window-files.txt" -OutFile $list
    foreach ($f in (Get-Content $list | Where-Object { $_.Trim() })) {
        $out = "$to\$($f.Trim() -replace '/', '\')"
        New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
        Invoke-WebRequest -UseBasicParsing "$base/$Ref/$($f.Trim())" -OutFile $out
    }
    Remove-Item $list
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
    if ($env:CRYPTO_RECORDER -notin @("1", "true", "yes", "on")) { return }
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
        if ($env:CRYPTO_RECORDER -in @("1", "true", "yes", "on") -and (ServiceInstalled "SQRCCrypto")) { Start-Service -Name "SQRCCrypto" -ErrorAction SilentlyContinue }
        foreach ($i in 1..40) { if (Up 8765) { return $true }; Start-Sleep -Milliseconds 250 }
        return $false
    }
    $q = Start-Process powershell.exe -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$app\windows\window.ps1`"", "-Home2", "`"$Home2`"", "-Quiet" -WindowStyle Hidden -PassThru
    $null = $q.Handle
    $q.WaitForExit(90000) -and $q.ExitCode -eq 0
}

function Test-NyseTradingDay($et) {
    if ($et.DayOfWeek -in "Saturday", "Sunday") { return $false }
    $holidays = @(
        "2026-01-01","2026-01-19","2026-02-16","2026-04-03","2026-05-25","2026-06-19","2026-07-03","2026-09-07","2026-11-26","2026-12-25",
        "2027-01-01","2027-01-18","2027-02-15","2027-03-26","2027-05-31","2027-06-18","2027-07-05","2027-09-06","2027-11-25","2027-12-24"
    )
    return ($holidays -notcontains $et.ToString("yyyy-MM-dd"))
}
function Stop-Trial {
    Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*live_window.py*" -and $_.CommandLine -like "*--port 8766*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}
function Get-Json($port, $path) {
    try { return Invoke-RestMethod -UseBasicParsing "http://127.0.0.1:$port$path" -TimeoutSec 5 } catch { return $null }
}

$et = [TimeZoneInfo]::ConvertTimeFromUtc([datetime]::UtcNow, [TimeZoneInfo]::FindSystemTimeZoneById("Eastern Standard Time"))
$t = $et.ToString("HH:mm")
if (-not $Force -and (Test-NyseTradingDay $et) -and $t -ge "09:20" -and $t -le "16:20") { Note "盘中不更新（NYSE 交易日 09:20-16:20 ET）"; exit 0 }
try { Get-App $Ref "$app.new" } catch { Note "没有下载成功，继续用旧版"; exit 0 }
if ($Break) { Set-Content "$app.new\scripts\live_window.py" $Break }     # 只给自动测试用：故意弄坏新版
$changed = Get-ChildItem "$app.new" -Recurse -File | Where-Object {
    $old = "$app$($_.FullName.Substring("$app.new".Length))"
    -not (Test-Path $old) -or (Get-FileHash $old).Hash -ne (Get-FileHash $_.FullName).Hash }
if (-not $changed) { Remove-Item "$app.new" -Recurse -Force; Note "已经是最新 [same]"; exit 0 }

# 8766 试跑：复制当天数据，禁止另连 OPRA，开盘冲击回放，页面/状态/内存/行数都过关才换。
$env:PYTHONUTF8 = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$trialRoot = "$Home2\window-trial"
$trialData = "$trialRoot\data"
if (Test-Path $trialRoot) { Remove-Item $trialRoot -Recurse -Force }
New-Item -ItemType Directory -Force $trialData | Out-Null
$liveData = "$app\data\live_window"
if (Test-Path $liveData) { Copy-Item $liveData "$trialData\live_window" -Recurse -Force }
elseif (Test-Path "$app\data") { Copy-Item "$app\data" "$trialData" -Recurse -Force }
Note "已复制当天数据到试跑目录，开始 8766 试跑 $TrialSeconds 秒"
$env:SQRC_WINDOW_TRIAL = "1"
$env:SQRC_WINDOW_BURST = "1"
$env:LIVE_WINDOW_DATA_ROOT = "$trialData\live_window"
$env:LIVE_WINDOW_KEEP = "1"
$env:CRYPTO_RECORDER = "0"
$env:LIVE_WINDOW_OPRA_WS = "0"
$liveSnap = Get-Json 8765 "/data"
$liveDemo = $false
if ($liveSnap -and (($liveSnap.day -eq "演示") -or ($liveSnap.option_day -eq "演示"))) { $liveDemo = $true }
if ($liveDemo) {
    # CI / 演示窗口没有落盘大单。8766 用同一套演示数据试跑，不另连行情。
    $p = Start-Process $py -ArgumentList "`"$app.new\scripts\live_window.py`"", "--demo", "--port", "8766" -WorkingDirectory "$app.new" -WindowStyle Hidden -PassThru
} else {
    $p = Start-Process $py -ArgumentList "`"$app.new\scripts\live_window.py`"", "--trial", "--burst", "--port", "8766", "--data-root", "`"$trialData\live_window`"" -WorkingDirectory "$app.new" -WindowStyle Hidden -PassThru
}
$good = $false
foreach ($i in 1..40) { Start-Sleep 1; if (Up 8766) { $good = $true; break }; if ($p.HasExited) { break } }
$trialOk = $false
if ($good) {
    $trialPy = "$app.new\scripts\window_trial.py"
    if (-not (Test-Path $trialPy)) { $trialPy = "$app\scripts\window_trial.py" }
    try {
        $out = & $py $trialPy --port 8766 --live-port 8765 --seconds $TrialSeconds --memory-cap-mb $MemoryCapMB --pid $p.Id
        Note "试跑结果 $out"
        $parsed = $out | ConvertFrom-Json
        $trialOk = [bool]$parsed.ok
    } catch {
        Note "试跑检查失败 $($_.Exception.Message)"
        $trialOk = $false
    }
}
Stop-Trial
Start-Sleep 1
Remove-Item Env:SQRC_WINDOW_TRIAL -ErrorAction SilentlyContinue
Remove-Item Env:SQRC_WINDOW_BURST -ErrorAction SilentlyContinue
Remove-Item Env:LIVE_WINDOW_DATA_ROOT -ErrorAction SilentlyContinue
if (-not $good -or -not $trialOk) { Remove-Item "$app.new" -Recurse -Force; Note "新版试开失败，继续用旧版 [keep]"; exit 0 }

$was = (@(Running).Count -gt 0) -or ((ServiceInstalled "SQRCWindow") -and ((Get-Service -Name "SQRCWindow").Status -eq "Running"))
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$fullBak = "$Home2\window-backup-$stamp"
Copy-Item $app $fullBak -Recurse -Force
Note "已完整备份旧版到 $fullBak"
if (Test-Path "$app.old") { Remove-Item "$app.old" -Recurse -Force }
Copy-Item $app "$app.old" -Recurse -Force
if ($was) { Halt }
Stop-CryptoRecorder
Swap "$app.new"
# Rewrite the installed service XML before the first restart so the new limits apply immediately.
try {
    $svcXml = "$Home2\services\SQRCWindow.xml"
    $template = "$app\windows\winsw\SQRCWindow.xml"
    $wrapper = "$app\windows\winsw-window.ps1"
    if ((Test-Path $svcXml) -and (Test-Path $template)) {
        $text = Get-Content $template -Raw -Encoding UTF8
        $text = $text.Replace("__APP__", $app).Replace("__HOME__", $Home2).Replace("__LOGS__", "$Home2\logs").Replace("__WRAPPER__", $wrapper)
        if ($text -notmatch "APCA_API_SECRET|APCA_API_KEY_ID\s*value=") {
            Set-Content -Path $svcXml -Value $text -Encoding UTF8
            Note "已在重启前更新 SQRCWindow.xml"
        }
    }
} catch {
    Note "服务配置没有在重启前更新，8765 继续尝试打开"
}
$rolled = $false
if ($was -and -not (Open-Quiet)) {
    $rolled = $true
} else {
    $deadline = (Get-Date).AddMinutes([Math]::Max(1, $RollbackMinutes))
    $bad = 0
    while ((Get-Date) -lt $deadline) {
        Start-Sleep 10
        $st = Get-Json 8765 "/api/status"
        $pageAge = $null
        if ($st) { $pageAge = $st.page_age_s }
        $pageOk = $false
        try { $null = Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:8765/" -TimeoutSec 5; $pageOk = $true } catch { $pageOk = $false }
        if (-not $st -or -not $pageOk -or ($pageAge -ne $null -and [double]$pageAge -gt 2)) {
            $bad++
            Note "换上后健康检查未过 page_age=$pageAge bad=$bad"
            if ($bad -ge 3) { $rolled = $true; break }
        } else { $bad = 0 }
        if ($RollbackMinutes -le 0) { break }
        # 测试可把 RollbackMinutes 设得很短；生产默认观察 30 分钟，这里每 10 秒看一次。
        if ($env:SQRC_UPDATE_ROLLBACK_ONCE -eq "1") { break }
    }
}
if ($rolled) {
    Halt
    Stop-CryptoRecorder
    Swap "$app.old"
    Open-Quiet | Out-Null
    Note "新版健康检查失败，已退回旧版 [rollback]"
} else { Note "已更新 [updated]" }
# Refresh the installed WinSW XML so an old APCA_REALTIME=1 / 0.05 service config is replaced.
try {
    $svcXml = "$Home2\services\SQRCWindow.xml"
    $template = "$app\windows\winsw\SQRCWindow.xml"
    $wrapper = "$app\windows\winsw-window.ps1"
    if ((Test-Path $svcXml) -and (Test-Path $template)) {
        $text = Get-Content $template -Raw -Encoding UTF8
        $text = $text.Replace("__APP__", $app).Replace("__HOME__", $Home2).Replace("__LOGS__", "$Home2\logs").Replace("__WRAPPER__", $wrapper)
        if ($text -notmatch "APCA_API_SECRET|APCA_API_KEY_ID\s*value=") {
            Set-Content -Path $svcXml -Value $text -Encoding UTF8
            Note "已更新已安装的 SQRCWindow.xml"
        }
    }
} catch {
    Note "服务配置没有更新，8765 继续运行"
}
# 8765 已经按原路径换上或退回。zstandard / cryptofeed 失败不得改退出码，也不得再停窗口。
Install-WindowDeps
Install-CryptoDeps
Start-CryptoRecorder
# Register the post-close cleanup task if missing. Dry-run until David re-runs setup with -Delete.
# Failure must not stop 8765 or SQRC BOT.
try {
    $recon = "$app\windows\reconcile-setup.ps1"
    if (Test-Path $recon) {
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $recon -Home2 $Home2 | Out-Null
    }
} catch {
    Note "收盘对账计划任务没有登记，8765 继续运行"
}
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
try {
    $watch = "$app\windows\window-watchdog-setup.ps1"
    if (Test-Path $watch) {
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $watch -Home2 $Home2 | Out-Null
    }
} catch {
    Note "看门狗计划任务没有登记，8765 继续运行"
}
Remove-Item "$app.new" -Recurse -Force -ErrorAction SilentlyContinue
exit 0
