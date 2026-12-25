$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$evidence = Join-Path $projectRoot 'certalpha_runs/engineering_local_v5'
New-Item -ItemType Directory -Path $evidence -Force | Out-Null
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
$scriptPath = Join-Path $PSScriptRoot 'candidate_watchdog.py'
$monitorOut = Join-Path $evidence 'monitor'
$taskName = 'CertAlpha-LocalCandidate-Watchdog'
$action = New-ScheduledTaskAction -Execute $pythonPath -Argument ('"{0}" --out "{1}"' -f $scriptPath,$monitorOut) -WorkingDirectory $projectRoot
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5)
$identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $identity -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 2) -StartWhenAvailable
if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) { throw 'Task already exists; inspect it before replacing' }
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Description 'Local shadow health checks; local alerts only; no order execution.' | Out-Null
Start-ScheduledTask -TaskName $taskName
Get-ScheduledTask -TaskName $taskName | Export-ScheduledTask | Set-Content -LiteralPath (Join-Path $evidence 'watchdog_task.xml') -Encoding utf8
Get-ScheduledTaskInfo -TaskName $taskName | Select-Object TaskName,LastRunTime,LastTaskResult,NextRunTime | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $evidence 'watchdog_task_info.json') -Encoding utf8
