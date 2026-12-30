# Install WinSW service for SQRC看盘. Crypto recording is disabled and is never installed.
# Run in an elevated PowerShell. Does not write API keys. Does not touch tailscaled.
param(
    [string]$Home2 = "$env:USERPROFILE\sqrc",
    [string]$WinSWUrl = "https://github.com/winsw/winsw/releases/download/v2.12.0/WinSW-x64.exe"
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Test-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $p = New-Object Security.Principal.WindowsPrincipal($id)
    return $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}
if (-not (Test-Admin)) { throw "请用管理员 PowerShell 运行 windows\winsw-install.ps1。" }

$app = "$Home2\window"
$svcDir = "$Home2\services"
$logs = "$Home2\logs"
New-Item -ItemType Directory -Force $svcDir, $logs | Out-Null
if (-not (Test-Path "$app\scripts\live_window.py")) { throw "请先安装窗口：$app" }

$exe = "$svcDir\WinSW-x64.exe"
if (-not (Test-Path $exe)) {
    Invoke-WebRequest -UseBasicParsing $WinSWUrl -OutFile $exe
}

function Write-ServiceXml($template, $wrapper, $outXml) {
    $text = Get-Content $template -Raw -Encoding UTF8
    $text = $text.Replace("__APP__", $app).Replace("__HOME__", $Home2).Replace("__LOGS__", $logs).Replace("__WRAPPER__", $wrapper)
    if ($text -match "APCA_API_SECRET|APCA_API_KEY_ID\s*value=") { throw "服务配置不能写入钥匙。" }
    Set-Content -Path $outXml -Value $text -Encoding UTF8
}

function Install-One($id, $templateName, $wrapperName) {
    $wrapper = "$app\windows\$wrapperName"
    if (-not (Test-Path $wrapper)) { $wrapper = "$Home2\window\windows\$wrapperName" }
    $xml = "$svcDir\$id.xml"
    $svcExe = "$svcDir\$id.exe"
    Copy-Item $exe $svcExe -Force
    Write-ServiceXml "$app\windows\winsw\$templateName" $wrapper $xml
    $existing = Get-Service -Name $id -ErrorAction SilentlyContinue
    if ($existing) {
        if ($existing.Status -eq "Running") { & $svcExe stop | Out-Null }
        & $svcExe uninstall | Out-Null
        Start-Sleep 1
    }
    & $svcExe install
    if ($LASTEXITCODE -ne 0) { throw "$id 安装失败" }
    # Run as the logged-on user so DPAPI window-keys.xml can be opened. Password is not stored in the repo.
    $user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    $cred = Get-Credential -UserName $user -Message "输入这个 Windows 账户的密码，服务才能在开机后读取本机钥匙。密码不会写进仓库。"
    if ($cred) {
        $plain = $cred.GetNetworkCredential().Password
        $acct = $cred.UserName
        if ($acct -notmatch "\\") { $acct = ".\$acct" }
        & sc.exe config $id obj= "$acct" password= "$plain" | Out-Null
        $plain = $null
    }
    & sc.exe config $id start= delayed-auto | Out-Null
    & $svcExe start
}

# Stop a leftover interactive python window process only. Never stop tailscaled.
Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*$app\scripts\live_window.py*" } | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}

Install-One "SQRCWindow" "SQRCWindow.xml" "winsw-window.ps1"

# 加密记录已停用：若旧 SQRCCrypto 还在，只停止，不重装、不启动。不删已有加密数据。
$cryptoSvc = Get-Service -Name "SQRCCrypto" -ErrorAction SilentlyContinue
if ($cryptoSvc) {
    if ($cryptoSvc.Status -eq "Running") { Stop-Service -Name "SQRCCrypto" -Force -ErrorAction SilentlyContinue }
    Write-Host "加密记录已停用，已停止旧的 SQRCCrypto 服务。"
}

Write-Host "已安装。SQRC看盘 开机延迟自启，崩溃后按 5/15/30/60 秒重试。日志在 $logs ，单文件 10 MB，保留 8 个。"
