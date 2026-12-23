# 停掉并删除两个计划任务和本机钥匙；程序和日志保留在 %USERPROFILE%\sqrc，可自行删除。
param([string]$Home2 = "$env:USERPROFILE\sqrc")
foreach ($n in "SQRC 价格监控", "SQRC 新闻监控") {
    if (Get-ScheduledTask -TaskName $n -ErrorAction SilentlyContinue) {
        Stop-ScheduledTask -TaskName $n
        Unregister-ScheduledTask -TaskName $n -Confirm:$false
        Write-Host "已删除 $n"
    }
}
if (Test-Path "$Home2\keys.xml") { Remove-Item "$Home2\keys.xml"; Write-Host "已删除本机钥匙" }
