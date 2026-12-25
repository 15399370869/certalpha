<#
  启动 CertAlpha workspace（默认 8600），并尽量先拉起 Clash Verge 代理。
  用法:
    powershell -ExecutionPolicy Bypass -File scripts\start_8600.ps1
    powershell -ExecutionPolicy Bypass -File scripts\start_8600.ps1 -ClashExe "D:\Apps\Clash Verge\Clash Verge.exe"
  说明:
    - 代理端口 7890 已监听时，8600 带 --proxy 启动；
    - 未监听时先尝试启动 Clash Verge，等待最多 45 秒；
    - 仍不可用则直连启动，并给出警告（不阻塞本地使用）。
#>
param(
    [int]$Port = 8600,
    [string]$ClashExe = "",
    [int]$ProxyPort = 7890,
    [int]$WaitSeconds = 45
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Test-LocalPort([int]$p) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $client.Connect("127.0.0.1", $p)
        return $true
    } catch {
        return $false
    } finally {
        $client.Dispose()
    }
}

if (-not (Test-LocalPort $ProxyPort)) {
    $candidates = @()
    if ($ClashExe) { $candidates += $ClashExe }
    $candidates += @(
        (Join-Path $env:LOCALAPPDATA "Programs\clash-verge\Clash Verge.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Clash Verge\Clash Verge.exe"),
        (Join-Path $env:ProgramFiles "Clash Verge\Clash Verge.exe"),
        (Join-Path ${env:ProgramFiles(x86)} "Clash Verge\Clash Verge.exe")
    )
    $exe = $candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if ($exe) {
        Write-Host "启动 Clash Verge: $exe"
        Start-Process -FilePath $exe -WindowStyle Minimized
        $deadline = (Get-Date).AddSeconds($WaitSeconds)
        while ((Get-Date) -lt $deadline -and -not (Test-LocalPort $ProxyPort)) {
            Start-Sleep -Milliseconds 500
        }
    } else {
        Write-Warning "未找到 Clash Verge 可执行文件；请用 -ClashExe 指定路径。"
    }
}

$proxyArgs = @()
if (Test-LocalPort $ProxyPort) {
    $proxyArgs = @("--proxy", "http://127.0.0.1:$ProxyPort")
    Write-Host "代理已就绪: 127.0.0.1:$ProxyPort"
} else {
    Write-Warning "代理 127.0.0.1:$ProxyPort 未监听，$Port 将以直连模式启动。"
}

if (Test-LocalPort $Port) {
    throw "端口 $Port 已被占用，请先停止旧进程。"
}

$logDir = Join-Path $root "certalpha_runs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stdout = Join-Path $logDir "workspace_$Port.log"
$stderr = Join-Path $logDir "workspace_$Port.err.log"
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "未找到虚拟环境解释器: $python" }

$serverArgs = @("scripts/workspace_server.py", "--port", "$Port") + $proxyArgs
$proc = Start-Process -FilePath $python -ArgumentList $serverArgs -WorkingDirectory $root `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru

Write-Host "workspace $Port 已启动 PID=$($proc.Id)"
Write-Host "日志: $stdout"
Write-Host "错误日志: $stderr"
