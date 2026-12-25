$ErrorActionPreference='Stop'
$projectRoot=Split-Path $PSScriptRoot -Parent
$evidence=Join-Path $projectRoot 'certalpha_runs/local_remaining_acceptance_20261031'
New-Item -ItemType Directory -Path $evidence -Force | Out-Null
$taskName='CertAlpha-ThreeSource-Daily'
if(Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue){throw 'Task exists; inspect before replacing'}
$action=New-ScheduledTaskAction -Execute (Join-Path $projectRoot '.venv/Scripts/python.exe') -Argument ('"{0}"' -f (Join-Path $PSScriptRoot 'three_source_daily_update.py')) -WorkingDirectory $projectRoot
$trigger=New-ScheduledTaskTrigger -Daily -At '18:10'
$principal=New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
$settings=New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 45) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 10) -StartWhenAvailable
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Description 'Frozen 10-stock three-source collection, validation, version registration and inference; no trading.' | Out-Null
Get-ScheduledTask -TaskName $taskName | Export-ScheduledTask | Set-Content -LiteralPath (Join-Path $evidence 'daily_task.xml') -Encoding utf8
Start-ScheduledTask -TaskName $taskName
