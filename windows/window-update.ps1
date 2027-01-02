# 自动更新实时大单窗口：先下载新版试跑，没问题才换上；换上后打不开就退回旧版。盘中（9:20-16:20）不更新。不问钥匙。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [string]$Ref = "main", [switch]$Force, [string]$Break = "")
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
function KanpanProcs {
    @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object {
        $c = [string]$_.CommandLine
        $c -like "*live_window.py*" -or $c -like "*kanpan-role*" -or $c -like "*kanpan_launcher.py*" -or $c -like "*kanpan_open_peak.py*"
    })
}
function Running { @(KanpanProcs | Where-Object { $_.CommandLine -like "*live_window.py*" -or $_.CommandLine -like "*kanpan-role*" -or $_.CommandLine -like "*kanpan_launcher.py*" }) }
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
    $stop = "$app\data\live_window\health\stop"
    New-Item -ItemType Directory -Force (Split-Path $stop) | Out-Null
    Set-Content -Path $stop -Value "stop" -Encoding UTF8
    $deadline = (Get-Date).AddSeconds(4)
    while ((Get-Date) -lt $deadline -and @(Running).Count -gt 0) { Start-Sleep -Milliseconds 200 }
    Running | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    KanpanProcs | Where-Object { $_.CommandLine -like "*kanpan-role*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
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

$et = [TimeZoneInfo]::ConvertTimeFromUtc([datetime]::UtcNow, [TimeZoneInfo]::FindSystemTimeZoneById("Eastern Standard Time"))
$t = $et.ToString("HH:mm")
if (-not $Force -and $et.DayOfWeek -notin "Saturday", "Sunday" -and $t -ge "09:20" -and $t -le "16:20") { Note "盘中不更新"; exit 0 }
Set-Content "$Home2\logs\window-update.lock" "1" -Encoding UTF8
try { Get-App $Ref "$app.new" } catch { Remove-Item "$Home2\logs\window-update.lock" -Force -ErrorAction SilentlyContinue; Note "没有下载成功，继续用旧版"; exit 1 }
if ($Break) { Set-Content "$app.new\scripts\live_window.py" $Break }     # 只给自动测试用：故意弄坏新版
$changed = Get-ChildItem "$app.new" -Recurse -File | Where-Object {
    $old = "$app$($_.FullName.Substring("$app.new".Length))"
    -not (Test-Path $old) -or (Get-FileHash $old).Hash -ne (Get-FileHash $_.FullName).Hash }
function Invoke-Migrate {
    # Even when files are already current, finish XML, tasks, and crypto shutdown.
    Stop-CryptoRecorder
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
    } catch { Note "服务配置没有更新" }
    try {
        $recon = "$app\windows\reconcile-setup.ps1"
        if (Test-Path $recon) { & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $recon -Home2 $Home2 | Out-Null }
    } catch { Note "收盘对账计划任务没有登记" }
    try {
        $watch = "$app\windows\window-watchdog-setup.ps1"
        if (Test-Path $watch) { & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $watch -Home2 $Home2 | Out-Null }
    } catch { Note "看门狗计划任务没有登记" }
}
if (-not $changed) {
    Remove-Item "$app.new" -Recurse -Force
    Invoke-Migrate
    Note "已经是最新 [same]"
    Remove-Item "$Home2\logs\window-update.lock" -Force -ErrorAction SilentlyContinue
    exit 0
}

# 先用拆分进程在另一个端口试开新版，并跑开盘 5 倍回放
$env:PYTHONUTF8 = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$peakOut = "$Home2\logs\kanpan-open-peak-trial.json"
$peakLog = "$Home2\logs\kanpan-open-peak-trial.log"
Remove-Item $peakOut -Force -ErrorAction SilentlyContinue
Remove-Item $peakLog -Force -ErrorAction SilentlyContinue
$p = Start-Process $py -ArgumentList "`"$app.new\scripts\kanpan_open_peak.py`"", "--port", "8766", "--volume", "5", "--seconds", "12", "--out", $peakOut -WorkingDirectory "$app.new" -WindowStyle Hidden -RedirectStandardOutput $peakLog -PassThru
$null = $p.Handle
$p.WaitForExit(120000) | Out-Null
$good = $false
try {
    $peak = Get-Content $peakOut -Raw -Encoding UTF8 | ConvertFrom-Json
    $good = ($p.ExitCode -eq 0) -and ([int]$peak.stalls_over_2s -eq 0) -and ([int]$peak.dropped_trades -eq 0) -and [bool]$peak.health_ok -and [bool]$peak.ready -and ([double]$peak.startup_wait_s -le 8) -and ([double]$peak.burst_max_ms -le 2000) -and [bool]$peak.history_burst_ok -and ([double]$peak.history_burst_max_ms -le 2000)
    Note ("试开计时 startup_wait_s=" + $peak.startup_wait_s + " startup_gaps=" + ($peak.startup_gaps_over_2s -join ",") + " post_ready=" + ($peak.post_ready_stalls_s -join ",") + " stalls=" + $peak.stalls_over_2s + " ready=" + $peak.ready + " health=" + $peak.health_ok)
    if (-not $good) { Note ("试开结果 exit=" + $p.ExitCode + " stalls=" + $peak.stalls_over_2s + " dropped=" + $peak.dropped_trades + " health=" + $peak.health_ok) }
} catch { Note ("试开结果读不到 " + $peakOut) }
# Only the trial copy. A bare kanpan-role match would kill the live 8765 children.
Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*$app.new*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep 1
if (-not $good) {
    Remove-Item "$Home2\logs\window-update.lock" -Force -ErrorAction SilentlyContinue
    Remove-Item "$app.new" -Recurse -Force -ErrorAction SilentlyContinue
    if (-not (Up 8765)) {
        Note "旧窗口已停，正在重新打开"
        Open-Quiet | Out-Null
    }
    Note "新版试开失败，继续用旧版 [keep]"
    exit 1
}

$was = (@(Running).Count -gt 0) -or ((ServiceInstalled "SQRCWindow") -and ((Get-Service -Name "SQRCWindow").Status -eq "Running"))
if (Test-Path "$app.old") { Remove-Item "$app.old" -Recurse -Force }
Copy-Item $app "$app.old" -Recurse -Force
$xmlBackup = "$Home2\services\SQRCWindow.xml.bak"
if (Test-Path "$Home2\services\SQRCWindow.xml") { Copy-Item "$Home2\services\SQRCWindow.xml" $xmlBackup -Force }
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
if ($was -and -not (Open-Quiet)) {
    Halt
    Stop-CryptoRecorder
    Swap "$app.old"
    if (Test-Path $xmlBackup) { Copy-Item $xmlBackup "$Home2\services\SQRCWindow.xml" -Force }
    Open-Quiet | Out-Null
    Note "新版打不开，已退回旧版 [rollback]"
    Remove-Item "$Home2\logs\window-update.lock" -Force -ErrorAction SilentlyContinue
    exit 1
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
Remove-Item "$Home2\logs\window-update.lock" -Force -ErrorAction SilentlyContinue
exit 0
