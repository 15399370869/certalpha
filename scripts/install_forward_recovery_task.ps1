$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$taskName = 'CertAlpha-Forward-Recovery-1545'
$script = Join-Path $PSScriptRoot 'forward_recovery_daily.py'
$python = Join-Path $root '.venv\Scripts\python.exe'
if ((Get-TimeZone).BaseUtcOffset.TotalHours -ne 8) { throw 'Forward task requires UTC+08:00 host' }
if (-not (Test-Path -LiteralPath $script) -or -not (Test-Path -LiteralPath $python)) { throw 'Forward program or Python missing' }
if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) { throw 'Recovery task already exists; inspect before changing it' }
$action = New-ScheduledTaskAction -Execute $python -Argument ('-X utf8 "' + $script + '"') -WorkingDirectory $root
$now = Get-Date
$afterCloseAt = $now.Date.AddHours(15).AddMinutes(45)
while ($afterCloseAt -le $now -or $afterCloseAt.DayOfWeek -in @([DayOfWeek]::Saturday,[DayOfWeek]::Sunday)) { $afterCloseAt = $afterCloseAt.AddDays(1) }
$preOpenAt = $now.Date.AddHours(8).AddMinutes(45)
while ($preOpenAt -le $now -or $preOpenAt.DayOfWeek -in @([DayOfWeek]::Saturday,[DayOfWeek]::Sunday)) { $preOpenAt = $preOpenAt.AddDays(1) }
$afterClose = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At '15:45'
$afterClose.StartBoundary = $afterCloseAt.ToString('yyyy-MM-ddTHH:mm:ss')
$preOpen = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At '08:45'
$preOpen.StartBoundary = $preOpenAt.ToString('yyyy-MM-ddTHH:mm:ss')
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 4) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -Hidden
$principal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger @($afterClose,$preOpen) -Settings $settings -Principal $principal -Description 'CertAlpha: one source-bound factor signal attempt after close and one retry before the next session auction; no historical backfill.' | Out-Null
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName,State,Actions,Triggers | ConvertTo-Json -Depth 5
