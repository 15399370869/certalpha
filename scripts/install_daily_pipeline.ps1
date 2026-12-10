param([Parameter(Mandatory=$true)][string]$Root, [switch]$Disable)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path -LiteralPath $Root).Path
$taskName = 'CertAlpha-Daily-Pipeline'
$python = Join-Path $Root '.venv\Scripts\pythonw.exe'
if (!(Test-Path -LiteralPath $python) -or !(Test-Path -LiteralPath (Join-Path $Root 'certalpha\daily_pipeline_actions.py'))) { throw 'Pipeline deployment is incomplete' }
$folder = Join-Path $Root 'certalpha_runs\daily_pipeline'
[void](New-Item -ItemType Directory -Path $folder -Force)
$backup = Join-Path $folder ('registration_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
[void](New-Item -ItemType Directory -Path $backup)
$prior = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($prior) { Export-ScheduledTask -TaskName $taskName | Set-Content -LiteralPath (Join-Path $backup 'previous_task.xml') -Encoding UTF8 }
$config = Join-Path $folder 'config.json'
if (Test-Path -LiteralPath $config) { Copy-Item -LiteralPath $config -Destination (Join-Path $backup 'previous_config.json') }
if ($Disable) {
    if ($prior) { Disable-ScheduledTask -TaskName $taskName | Out-Null }
} else {
    $action = New-ScheduledTaskAction -Execute $python -Argument '-B -m certalpha.daily_pipeline' -WorkingDirectory $Root
    $triggers = @((New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5)), (New-ScheduledTaskTrigger -AtLogOn -User ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name)))
    # Task Scheduler may retain child processes in its job. A short task limit
    # would kill collectors; Parallel permits later ticks while lane locks keep
    # collectors single-instance. Each collector has its own bounded timeout.
    $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances Parallel -ExecutionTimeLimit (New-TimeSpan -Hours 4) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    $principal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $triggers -Settings $settings -Principal $principal -Description 'CertAlpha: calendar-gated ingestion, checkpoint recovery, admission, HMM, D2 and frozen forward recovery. Every 5 minutes while logged on.' -Force | Out-Null
}
$value = @{enabled=(!$Disable); retry_minutes=20; scheduler='Windows Task Scheduler'; task_name=$taskName; installed_at=(Get-Date).ToString('o'); requires_logged_on_user=$true}
$temp = $config + '.' + [guid]::NewGuid().ToString('N') + '.tmp'
[System.IO.File]::WriteAllText($temp, ($value | ConvertTo-Json), (New-Object System.Text.UTF8Encoding $false))
Move-Item -LiteralPath $temp -Destination $config -Force
Export-ScheduledTask -TaskName $taskName | Set-Content -LiteralPath (Join-Path $backup 'installed_task.xml') -Encoding UTF8
if (!$Disable) { Start-ScheduledTask -TaskName $taskName }
$value | ConvertTo-Json
