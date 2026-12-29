# 自动更新实时大单窗口：先下载新版试跑，没问题才换上；换上后打不开就退回旧版。盘中（9:20-16:20）不更新。不问钥匙。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [string]$Ref = "main", [switch]$Force, [string]$Break = "")
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$app = "$Home2\window"
$py = "$Home2\window-venv\Scripts\python.exe"
New-Item -ItemType Directory -Force "$Home2\logs" | Out-Null
function Note($t) { $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm') $t"; Write-Host $line; Add-Content "$Home2\logs\window-update.log" $line -Encoding UTF8 }
$sqrcFetch = Join-Path $PSScriptRoot "github-fetch.ps1"
if (-not (Test-Path $sqrcFetch)) { throw "缺少 windows/github-fetch.ps1" }
. $sqrcFetch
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
        return
    }
    $base = "https://raw.githubusercontent.com/uscrecycling-bit/git"
    try { $Ref = (Invoke-SqrcGitHubRestMethod "https://api.github.com/repos/uscrecycling-bit/git/commits/$Ref").sha } catch { }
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
    Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*window_alerts.py*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Milliseconds 400
}
function Stop-WindowAlerts {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*window_alerts.py*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    } catch { }
    finally { $ErrorActionPreference = $prev }
}
function Start-WindowAlerts {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $up = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*window_alerts.py*" }).Count -gt 0
        if ($up) { return }
        $alertPy = "$Home2\window-venv\Scripts\python.exe"
        $alertScript = "$app\scripts\window_alerts.py"
        if ((Test-Path $alertPy) -and (Test-Path $alertScript)) {
            if (-not $env:DISCORD_WEBHOOK_URL -and (Test-Path "$Home2\keys.xml")) {
                try {
                    $hookKeys = Import-Clixml "$Home2\keys.xml"
                    if ($hookKeys -and $hookKeys["DISCORD_WEBHOOK_URL"]) {
                        Set-Item "env:DISCORD_WEBHOOK_URL" ([Net.NetworkCredential]::new("", $hookKeys["DISCORD_WEBHOOK_URL"]).Password.Trim())
                    }
                } catch { }
            }
            Start-Process $alertPy -ArgumentList "`"$alertScript`"", "--base", "http://127.0.0.1:8765" -WindowStyle Hidden -WorkingDirectory $app
        }
    } catch {
        Note "报警进程没有启动，8765 继续运行"
    } finally {
        $ErrorActionPreference = $prev
    }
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

$et = [TimeZoneInfo]::ConvertTimeFromUtc([datetime]::UtcNow, [TimeZoneInfo]::FindSystemTimeZoneById("Eastern Standard Time"))
$t = $et.ToString("HH:mm")
if (-not $Force -and $et.DayOfWeek -notin "Saturday", "Sunday" -and $t -ge "09:20" -and $t -le "16:20") { Note "盘中不更新"; exit 0 }
try { Get-App $Ref "$app.new" } catch { Note "没有下载成功，继续用旧版"; exit 0 }
if ($Break) { Set-Content "$app.new\scripts\live_window.py" $Break }     # 只给自动测试用：故意弄坏新版
$changed = Get-ChildItem "$app.new" -Recurse -File | Where-Object {
    $old = "$app$($_.FullName.Substring("$app.new".Length))"
    -not (Test-Path $old) -or (Get-FileHash $old).Hash -ne (Get-FileHash $_.FullName).Hash }
if (-not $changed) { Remove-Item "$app.new" -Recurse -Force; Note "已经是最新 [same]"; exit 0 }

# 先用假数据在另一个端口试开新版
$env:PYTHONUTF8 = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$p = Start-Process $py -ArgumentList "`"$app.new\scripts\live_window.py`"", "--demo", "--port", "8766" -WorkingDirectory "$app.new" -WindowStyle Hidden -PassThru
$good = $false
foreach ($i in 1..30) { Start-Sleep 1; if (Up 8766) { $good = $true; break }; if ($p.HasExited) { break } }
Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*$app.new\scripts\live_window.py*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep 1
if (-not $good) { Remove-Item "$app.new" -Recurse -Force; Note "新版试开失败，继续用旧版 [keep]"; exit 0 }

$was = (@(Running).Count -gt 0) -or ((ServiceInstalled "SQRCWindow") -and ((Get-Service -Name "SQRCWindow").Status -eq "Running"))
if (Test-Path "$app.old") { Remove-Item "$app.old" -Recurse -Force }
Copy-Item $app "$app.old" -Recurse -Force
if ($was) { Halt }
Stop-CryptoRecorder
Stop-WindowAlerts
Swap "$app.new"
if ($was -and -not (Open-Quiet)) {
    Halt
    Stop-CryptoRecorder
    Stop-WindowAlerts
    Swap "$app.old"
    Open-Quiet | Out-Null
    Start-WindowAlerts
    Note "新版打不开，已退回旧版 [rollback]"
} else { Note "已更新 [updated]" }
# 8765 已经按原路径换上或退回。zstandard / cryptofeed 失败不得改退出码，也不得再停窗口。
Install-WindowDeps
Install-CryptoDeps
Start-CryptoRecorder
Start-WindowAlerts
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
