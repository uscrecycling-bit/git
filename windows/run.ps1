# 由计划任务调用：解开钥匙，运行一个监控，写日志。钥匙只放进这个进程的环境变量。
param([Parameter(Mandatory)][ValidateSet("price_watch", "news_monitor")][string]$Name, [string]$Home2 = "$env:USERPROFILE\sqrc", [switch]$Check)
$ErrorActionPreference = "Stop"
$logs = "$Home2\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$log = "$logs\$Name-$(Get-Date -Format yyyy-MM-dd).log"
Get-ChildItem $logs -Filter *.log | Where-Object LastWriteTime -lt (Get-Date).AddDays(-30) | Remove-Item
$keys = Import-Clixml "$Home2\keys.xml"
foreach ($k in $keys.Keys) { Set-Item "env:$k" ([Net.NetworkCredential]::new("", $keys[$k]).Password) }
$env:PYTHONUTF8 = "1"; $env:PYTHONUNBUFFERED = "1"
Set-Location "$Home2\git"
$minutes = @{ price_watch = 420; news_monitor = 860 }[$Name]
$cmd = if ($Check) { "scripts\$Name.py --help" } else { "scripts\$Name.py --send --minutes $minutes" }
# 经 cmd 重定向，日志保持 UTF-8，错误输出也不会让 PowerShell 中断
cmd /c "`"$Home2\venv\Scripts\python.exe`" $cmd >> `"$log`" 2>&1"
exit $LASTEXITCODE
