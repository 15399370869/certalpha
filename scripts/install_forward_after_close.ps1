$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskName = 'CertAlpha-Factor-Forward-1530'
$taskScript = Join-Path $PSScriptRoot 'forward_after_close.py'
$taskPython = Join-Path $taskRoot '.venv\Scripts\pythonw.exe'
if (-not (Test-Path -LiteralPath $taskScript) -or -not (Test-Path -LiteralPath $taskPython)) { throw 'Daily entry or Python missing' }
if ((Get-TimeZone).BaseUtcOffset.TotalHours -ne 8) { throw 'This installer requires host UTC+08:00; configure timezone explicitly' }
$taskReceipt = Join-Path $taskRoot ('certalpha_runs\forward_after_close_v2\scheduler\' + (Get-Date -Format 'yyyyMMddTHHmmssfff'))
New-Item -ItemType Directory -Path $taskReceipt -Force | Out-Null
$taskExisting = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($taskExisting) {
    if ($taskExisting.State -eq 'Running') { throw 'Existing daily service is running' }
    $taskExisting | Export-ScheduledTask | Set-Content -LiteralPath (Join-Path $taskReceipt 'before.xml') -Encoding UTF8
}
$taskAction = New-ScheduledTaskAction -Execute $taskPython -Argument ('"' + $taskScript + '"') -WorkingDirectory $taskRoot
$taskTrigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At '15:30'
$taskSettings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 8) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$taskPrincipal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $taskName -Action $taskAction -Trigger $taskTrigger -Settings $taskSettings -Principal $taskPrincipal -Force | Out-Null
Get-ScheduledTask -TaskName $taskName | Export-ScheduledTask | Set-Content -LiteralPath (Join-Path $taskReceipt 'after.xml') -Encoding UTF8
Get-ScheduledTaskInfo -TaskName $taskName | Select-Object TaskName,NextRunTime,LastRunTime,LastTaskResult | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskReceipt 'info.json') -Encoding UTF8
Write-Output $taskReceipt
