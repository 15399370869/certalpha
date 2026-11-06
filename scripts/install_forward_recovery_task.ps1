$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$taskName = 'CertAlpha-Forward-Recovery-1545'
$script = Join-Path $PSScriptRoot 'forward_recovery_daily.py'
$python = Join-Path $root '.venv\Scripts\pythonw.exe'
if ((Get-TimeZone).BaseUtcOffset.TotalHours -ne 8) { throw 'Forward task requires UTC+08:00 host' }
if (-not (Test-Path -LiteralPath $script) -or -not (Test-Path -LiteralPath $python)) { throw 'Forward program or Python missing' }
if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) { throw 'Recovery task already exists; inspect before changing it' }
$action = New-ScheduledTaskAction -Execute $python -Argument ('-X utf8 "' + $script + '"') -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At '15:45'
$trigger.StartBoundary = '2026-11-09T15:45:00+08:00'
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 4) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal | Out-Null
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName,State,Actions,Triggers | ConvertTo-Json -Depth 5
