# 旧版更新脚本不会自己换成新脚本。先下载目标版本的 window-update.ps1，再执行它。
# 不写钥匙。盘中规则由新脚本自己判断。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [string]$Ref = "main", [switch]$Force)
$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$base = "https://raw.githubusercontent.com/uscrecycling-bit/git"
try { $Ref = (Invoke-RestMethod -UseBasicParsing "https://api.github.com/repos/uscrecycling-bit/git/commits/$Ref").sha } catch { }
$dir = Join-Path $env:TEMP "sqrc-window-update"
New-Item -ItemType Directory -Force $dir | Out-Null
$script = Join-Path $dir "window-update.ps1"
Invoke-WebRequest -UseBasicParsing "$base/$Ref/windows/window-update.ps1" -OutFile $script
$args = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $script, "-Home2", $Home2, "-Ref", $Ref)
if ($Force) { $args += "-Force" }
& powershell.exe @args
exit $LASTEXITCODE
