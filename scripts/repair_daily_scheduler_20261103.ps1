$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskEvidence = Join-Path $taskRoot 'certalpha_runs\engineering_remaining_20261103_v1\scheduler'
if (Test-Path -LiteralPath $taskEvidence) { throw 'Existing scheduler receipt: inspect before repeating' }
New-Item -ItemType Directory -Path $taskEvidence | Out-Null
$taskPython = Join-Path $taskRoot '.venv\Scripts\pythonw.exe'
if (-not (Test-Path -LiteralPath $taskPython)) { throw 'pythonw missing' }
foreach ($taskName in @('CertAlpha-ThreeSource-Daily','CertAlpha-LocalCandidate-Watchdog')) {
    $taskOriginal = Get-ScheduledTask -TaskName $taskName
    if ($taskOriginal.State -eq 'Running') { throw ('Task is running: ' + $taskName) }
    if (@($taskOriginal.Actions).Count -ne 1) { throw 'Unexpected multiple task actions' }
    $taskOriginal | Export-ScheduledTask | Set-Content -LiteralPath (Join-Path $taskEvidence ($taskName + '.before.xml')) -Encoding UTF8
    $taskAction = New-ScheduledTaskAction -Execute $taskPython -Argument $taskOriginal.Actions[0].Arguments -WorkingDirectory $taskRoot
    Set-ScheduledTask -TaskName $taskName -Action $taskAction | Out-Null
    Enable-ScheduledTask -TaskName $taskName | Out-Null
    Get-ScheduledTask -TaskName $taskName | Export-ScheduledTask | Set-Content -LiteralPath (Join-Path $taskEvidence ($taskName + '.after.xml')) -Encoding UTF8
    Start-ScheduledTask -TaskName $taskName
}
# Preserve triggers, credentials and interactive principal. This is not a service-account migration.
