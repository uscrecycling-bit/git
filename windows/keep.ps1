# 家里电脑当“闹钟”：检查 GitHub 上的监控有没有在跑，没跑就启动。由计划任务每 10 分钟调用一次。
# 只会启动下面列出的五个工作流；不改代码、不碰 Alpaca 或 Discord 钥匙。
param([string]$Home2 = "$env:USERPROFILE\sqrc", [string]$At = "", [switch]$DryRun)
$ErrorActionPreference = "Stop"
$repo = "uscrecycling-bit/git"
$gh = (Get-Command gh -ErrorAction SilentlyContinue).Source
if (-not $gh) { $gh = "$env:ProgramFiles\GitHub CLI\gh.exe" }
New-Item -ItemType Directory -Force "$Home2\logs" | Out-Null
$tz = [TimeZoneInfo]::FindSystemTimeZoneById("Eastern Standard Time")      # 含夏令时；不管电脑设成哪个时区都按美东算
$now = if ($At) { [datetime]::ParseExact($At, "yyyy-MM-dd HH:mm", [Globalization.CultureInfo]::InvariantCulture) } else { [TimeZoneInfo]::ConvertTimeFromUtc([datetime]::UtcNow, $tz) }
$log = "$Home2\logs\alarm-$($now.ToString('yyyy-MM-dd')).log"
function Note($t) { $line = "$($now.ToString('HH:mm')) $t"; Write-Host $line; if (-not $DryRun) { Add-Content $log $line -Encoding UTF8 } }
Get-ChildItem "$Home2\logs" -Filter "alarm-*.log" | Where-Object LastWriteTime -lt (Get-Date).AddDays(-30) | Remove-Item

# 启动次数上限：休市日监控会立刻结束，不能每 10 分钟反复启动
$jobs = @(
    @{ File = "news-monitor.yml"; Name = "新闻监控"; From = "06:00"; To = "19:40"; Max = 5; Mode = "running" },
    @{ File = "price-watch.yml";  Name = "价格监控"; From = "09:15"; To = "15:50"; Max = 4; Mode = "running" },
    @{ File = "option-sides.yml"; Name = "期权录制"; From = "08:30"; To = "15:50"; Max = 3; Mode = "running" },
    @{ File = "alpaca-live-auto.yml"; Name = "大单报告"; From = "08:30"; To = "15:50"; Max = 3; Mode = "running" },
    @{ File = "price-data.yml";   Name = "收盘数据"; From = "17:55"; To = "22:30"; Max = 2; Mode = "once" }      # 跑完会自动接着出日报
)
if ($now.DayOfWeek -in "Saturday", "Sunday") { Note "周末，不检查"; exit 0 }
$bad = 0
foreach ($j in $jobs) {
    $t = $now.ToString("HH:mm")
    if ($t -lt $j.From -or $t -gt $j.To) { continue }
    $api = "repos/$repo/actions/workflows/$($j.File)"
    $json = & $gh api "$api/runs?per_page=15&branch=main"
    if ($LASTEXITCODE -ne 0) { Note "$($j.Name)：查不到状态（没网，或 GitHub 登录过期）"; $bad = 1; continue }
    $runs = @(($json | Out-String | ConvertFrom-Json).workflow_runs)
    $active = @($runs | Where-Object { $_.status -ne "completed" })
    $today = @($runs | Where-Object { $_.created_at } | Where-Object {
        $c = [TimeZoneInfo]::ConvertTimeFromUtc(([datetime]$_.created_at).ToUniversalTime(), $tz)
        $c.Date -eq $now.Date -and $c.ToString("HH:mm") -ge $(if ($j.Mode -eq "once") { "16:05" } else { "00:00" }) })
    $mine = @($today | Where-Object { $_.event -eq "workflow_dispatch" }).Count
    if ($active.Count -gt 0) { Note "$($j.Name)：在跑"; continue }
    if ($j.Mode -eq "once" -and @($today | Where-Object { $_.conclusion -eq "success" }).Count -gt 0) { Note "$($j.Name)：今天已完成"; continue }
    if ($mine -ge $j.Max) { Note "$($j.Name)：今天已启动 $mine 次，不再重试"; continue }
    if ($DryRun) { Note "$($j.Name)：没在跑，会启动（演练，没有真的启动）"; continue }
    & $gh api -X POST "$api/dispatches" -f ref=main | Out-Null
    if ($LASTEXITCODE -eq 0) { Note "$($j.Name)：没在跑，已启动" } else { Note "$($j.Name)：启动失败"; $bad = 1 }
}
exit $bad
