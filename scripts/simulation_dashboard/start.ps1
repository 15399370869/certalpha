$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
$appPath = Join-Path $PSScriptRoot 'app.py'
$logRoot = Join-Path $projectRoot 'certalpha_runs/simulation_dashboard'
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
$pidFile = Join-Path $logRoot 'service.pid'
 $listener = Get-NetTCPConnection -LocalPort 8610 -State Listen -ErrorAction SilentlyContinue |
    Select-Object -First 1
if ($listener) {
    if (Test-Path -LiteralPath $pidFile) {
        $dashboardPid = [int](Get-Content -LiteralPath $pidFile -Raw).Trim()
        $processInfo = Get-CimInstance Win32_Process -Filter "ProcessId=$dashboardPid" -ErrorAction SilentlyContinue
        $commandLine = ([string]$processInfo.CommandLine).Replace('/', '\')
        $expectedApp = [IO.Path]::GetFullPath($appPath).Replace('/', '\')
        $isDashboard = ($listener.OwningProcess -eq $dashboardPid) -or $commandLine.Contains($expectedApp)
        if ($isDashboard -and (Get-Process -Id $dashboardPid -ErrorAction SilentlyContinue)) {
            Write-Output 'Full-market account dashboard is already available at http://127.0.0.1:8610'
            return
        }
    }
    throw 'Port 8610 is already occupied by another service.'
}
$arguments = @('-m','streamlit','run',('"' + $appPath + '"'),'--server.port=8610',
    '--server.address=127.0.0.1','--server.headless=true','--browser.gatherUsageStats=false',
    '--theme.base=light','--theme.light.primaryColor=#216653','--theme.light.backgroundColor=#FFFFFF',
    '--theme.light.secondaryBackgroundColor=#EBF0EA','--theme.light.textColor=#20352C',
    '--theme.dark.primaryColor=#B5A9FA','--theme.dark.backgroundColor=#12151D',
    '--theme.dark.secondaryBackgroundColor=#171B26','--theme.dark.textColor=#E6E8EF')
$process = Start-Process -FilePath $pythonPath -ArgumentList $arguments -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $logRoot 'service.stdout.log') -RedirectStandardError (Join-Path $logRoot 'service.stderr.log')
$process.Id | Set-Content -Path $pidFile
Write-Output ('Started Streamlit dashboard process ' + $process.Id)
