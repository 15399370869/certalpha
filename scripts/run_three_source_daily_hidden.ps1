$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskLogs = Join-Path $taskRoot 'certalpha_runs\three_source_daily\scheduler_logs'
New-Item -ItemType Directory -Path $taskLogs -Force | Out-Null
$taskStamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ')
$taskPython = Join-Path $taskRoot '.venv\Scripts\python.exe'
$taskScript = Join-Path $PSScriptRoot 'three_source_daily_update.py'
$env:PYTHONIOENCODING = 'utf-8'
$taskProc = Start-Process -FilePath $taskPython -ArgumentList @('-u', ('"' + $taskScript + '"')) -WorkingDirectory $taskRoot -WindowStyle Hidden -Wait -PassThru -RedirectStandardOutput (Join-Path $taskLogs ($taskStamp + '.stdout.log')) -RedirectStandardError (Join-Path $taskLogs ($taskStamp + '.stderr.log'))
@{finished_at=[DateTime]::UtcNow.ToString('o');exit_code=$taskProc.ExitCode;pid=$taskProc.Id;log_prefix=$taskStamp} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskLogs ($taskStamp + '.receipt.json')) -Encoding UTF8
exit $taskProc.ExitCode
