$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
$appPath = Join-Path $PSScriptRoot 'app.py'
$logRoot = Join-Path $projectRoot 'certalpha_runs/simulation_dashboard'
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
$health = 'http://127.0.0.1:8610/_stcore/health'
try {
    $response = Invoke-WebRequest -Uri $health -TimeoutSec 2
    if ($response.Content.Trim() -eq 'ok') {
        Write-Output 'Streamlit dashboard is already available at http://127.0.0.1:8610'
        return
    }
} catch { }
if (Get-NetTCPConnection -LocalPort 8610 -State Listen -ErrorAction SilentlyContinue) {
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
$process.Id | Set-Content -Path (Join-Path $logRoot 'service.pid')
Write-Output ('Started Streamlit dashboard process ' + $process.Id)
