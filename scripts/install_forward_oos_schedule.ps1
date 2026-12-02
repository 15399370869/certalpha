# Register the daily forward-OOS refresh (label maturity + cumulative returns).
#
# Two modes:
#   Separate (default): new task "CertAlpha-Factor-Forward-OOS-Refresh" at 15:45,
#                        independent of the after-close collection task.
#   Merge             : append one extra action to the existing
#                        "CertAlpha-Factor-Forward-1530" task, reusing its
#                        trigger/principal; existing actions are preserved.
#
# The refresh only reads sealed signals and captured panels, appends an
# immutable snapshot and never places orders.  It is idempotent, so running it
# twice a day is harmless.
#
# Examples:
#   powershell -ExecutionPolicy Bypass -File scripts/install_forward_oos_schedule.ps1 `
#       -Campaign "D:\...\certalpha_runs\factor_forward_accounts_20261103_v1\campaign_90d_automated_from_20261201" -DryRun
#   ... -Mode Merge
#   ... -Uninstall
param(
    [Parameter(Mandatory = $false)]
    [string]$Campaign,

    [ValidateSet('Separate', 'Merge')]
    [string]$Mode = 'Separate',

    [string]$TaskName = 'CertAlpha-Factor-Forward-OOS-Refresh',

    [string]$MergeTaskName = 'CertAlpha-Factor-Forward-1530',

    [string]$Time = '15:45',

    [string]$Python,

    [switch]$Uninstall,

    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$entry = Join-Path $PSScriptRoot 'forward_oos_daily.py'
if (-not (Test-Path -LiteralPath $entry)) { throw "Daily entry missing: $entry" }

if (-not $Python) {
    $candidate = Join-Path $repo '.venv\Scripts\pythonw.exe'
    if (-not (Test-Path -LiteralPath $candidate)) { $candidate = Join-Path $repo '.venv\Scripts\python.exe' }
    if (-not (Test-Path -LiteralPath $candidate)) {
        $command = Get-Command pythonw.exe -ErrorAction SilentlyContinue
        if (-not $command) { $command = Get-Command python.exe -ErrorAction SilentlyContinue }
        if ($command) { $candidate = $command.Source }
    }
    if (-not (Test-Path -LiteralPath $candidate)) { throw 'Python interpreter missing; pass -Python explicitly' }
    $Python = $candidate
}
if (-not (Test-Path -LiteralPath $Python)) { throw "Python interpreter missing: $Python" }
# The refresh needs pandas + sqlite3 at run time; fail at install time, not at 15:45.
& $Python -c "import pandas, sqlite3" 2>$null
if ($LASTEXITCODE -ne 0) { throw "Interpreter cannot import pandas/sqlite3: $Python; pass -Python" }

if (-not $Uninstall) {
    if (-not $Campaign) { throw '-Campaign is required unless -Uninstall is used' }
    $Campaign = (Resolve-Path -LiteralPath $Campaign).Path
    if (-not (Test-Path -LiteralPath (Join-Path $Campaign 'contract.json'))) {
        throw "Campaign has no contract.json: $Campaign"
    }
}
if ((Get-TimeZone).BaseUtcOffset.TotalHours -ne 8) {
    throw 'This installer requires host UTC+08:00; configure timezone explicitly'
}

$arguments = '"' + $entry + '" "' + $Campaign + '" --json'
$result = [ordered]@{
    mode      = $Mode
    task      = $(if ($Mode -eq 'Merge') { $MergeTaskName } else { $TaskName })
    entry     = $entry
    python    = $Python
    campaign  = $Campaign
    dry_run   = [bool]$DryRun
    action    = 'none'
    receipt   = $null
}

function Get-ExistingTask([string]$name) {
    Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
}

function Test-OwnAction($task) {
    @($task.Actions | Where-Object {
        $_.Execute -eq $Python -and $_.Arguments -like '*forward_oos_daily.py*'
    }).Count -gt 0
}

function Write-Receipt($name, $before, $after, $info) {
    $stamp = Get-Date -Format 'yyyyMMddTHHmmssfff'
    $folder = Join-Path $repo ('certalpha_runs\forward_oos_scheduler\' + $stamp)
    New-Item -ItemType Directory -Path $folder -Force | Out-Null
    if ($before) { $before | Set-Content -LiteralPath (Join-Path $folder 'before.xml') -Encoding UTF8 }
    if ($after) { $after | Set-Content -LiteralPath (Join-Path $folder 'after.xml') -Encoding UTF8 }
    if ($info) { $info | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $folder 'info.json') -Encoding UTF8 }
    return $folder
}

if ($Uninstall) {
    if ($Mode -eq 'Separate') {
        $task = Get-ExistingTask $TaskName
        if (-not $task) { $result.action = 'absent'; $result | ConvertTo-Json; exit 0 }
        if ($DryRun) { $result.action = 'would-unregister'; $result | ConvertTo-Json; exit 0 }
        $before = $task | Export-ScheduledTask
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        $result.action = 'unregistered'
        $result.receipt = Write-Receipt $TaskName $before $null $null
        $result | ConvertTo-Json
        exit 0
    }
    $task = Get-ExistingTask $MergeTaskName
    if (-not $task) { $result.action = 'absent'; $result | ConvertTo-Json; exit 0 }
    if (-not (Test-OwnAction $task)) { $result.action = 'no-own-action'; $result | ConvertTo-Json; exit 0 }
    $kept = @($task.Actions | Where-Object {
        -not ($_.Execute -eq $Python -and $_.Arguments -like '*forward_oos_daily.py*')
    })
    if ($kept.Count -eq 0) { throw 'Refusing to remove the only action of the merged task' }
    if ($DryRun) { $result.action = 'would-remove-action'; $result | ConvertTo-Json; exit 0 }
    $before = $task | Export-ScheduledTask
    Set-ScheduledTask -TaskName $MergeTaskName -Action $kept | Out-Null
    $after = Get-ExistingTask $MergeTaskName | Export-ScheduledTask
    $info = Get-ScheduledTaskInfo -TaskName $MergeTaskName | Select-Object TaskName, NextRunTime, LastRunTime, LastTaskResult
    $result.action = 'action-removed'
    $result.receipt = Write-Receipt $MergeTaskName $before $after $info
    $result | ConvertTo-Json
    exit 0
}

if ($Mode -eq 'Separate') {
    $existing = Get-ExistingTask $TaskName
    if ($existing -and $existing.State -eq 'Running') { throw 'Refresh task is currently running' }
    $action = New-ScheduledTaskAction -Execute $Python -Argument $arguments -WorkingDirectory $repo
    $trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At $Time
    $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
        -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    $principal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) `
        -LogonType Interactive -RunLevel Limited
    if ($DryRun) {
        $result.action = $(if ($existing) { 'would-replace' } else { 'would-register' })
        $result | ConvertTo-Json
        exit 0
    }
    $before = if ($existing) { $existing | Export-ScheduledTask } else { $null }
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
        -Principal $principal -Force | Out-Null
    $after = Get-ExistingTask $TaskName | Export-ScheduledTask
    $info = Get-ScheduledTaskInfo -TaskName $TaskName | Select-Object TaskName, NextRunTime, LastRunTime, LastTaskResult
    $result.action = 'registered'
    $result.receipt = Write-Receipt $TaskName $before $after $info
    $result | ConvertTo-Json
    exit 0
}

$task = Get-ExistingTask $MergeTaskName
if (-not $task) {
    throw "Merge target '$MergeTaskName' not found; run scripts/install_forward_after_close.ps1 first or use -Mode Separate"
}
if ($task.State -eq 'Running') { throw 'Merge target task is currently running' }
if (Test-OwnAction $task) {
    $result.action = 'already-merged'
    $result | ConvertTo-Json
    exit 0
}
$newAction = New-ScheduledTaskAction -Execute $Python -Argument $arguments -WorkingDirectory $repo
$actions = @($task.Actions) + $newAction
if ($DryRun) {
    $result.action = 'would-append-action'
    $result | ConvertTo-Json
    exit 0
}
$before = $task | Export-ScheduledTask
Set-ScheduledTask -TaskName $MergeTaskName -Action $actions | Out-Null
$after = Get-ExistingTask $MergeTaskName | Export-ScheduledTask
$info = Get-ScheduledTaskInfo -TaskName $MergeTaskName | Select-Object TaskName, NextRunTime, LastRunTime, LastTaskResult
$result.action = 'action-appended'
$result.receipt = Write-Receipt $MergeTaskName $before $after $info
$result | ConvertTo-Json
exit 0
