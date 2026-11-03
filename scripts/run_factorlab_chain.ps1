$ErrorActionPreference = "Continue"
$env:PYTHONPATH = $null
$env:PYTHONHOME = $null
$repo = "D:\Quantity Finance\ai挖掘因子\certalpha"
Set-Location $repo
$status = Join-Path $repo "scripts\lab_chain.status"
Add-Content -Path $status -Value ((Get-Date -Format "yyyy-MM-dd HH:mm:ss") + " CHAIN_START") -Encoding UTF8

$oldlog = "certalpha_runs\pku_ml\pku_oof_v1\alpha_audit\audit.log"
if (Test-Path $oldlog) {
  Move-Item -Force $oldlog ("certalpha_runs\pku_ml\pku_oof_v1\alpha_audit\audit_attempt1.log")
}

& ".\.venv\Scripts\python.exe" -u "scripts\pku_alpha_audit.py" --exp pku_oof_v1
$rc1 = $LASTEXITCODE
Add-Content -Path $status -Value ("AUDIT_EXIT=" + $rc1) -Encoding UTF8

& ".\.venv\Scripts\python.exe" -u "scripts\pku_factor_lab.py" --exp pku_oof_v1 --campaign fl_v1
$rc2 = $LASTEXITCODE
Add-Content -Path $status -Value ("LAB_EXIT=" + $rc2) -Encoding UTF8

if ($rc2 -eq 0) {
  & ".\.venv\Scripts\python.exe" -u "scripts\pku_factor_promote.py" --campaign fl_v1
  Add-Content -Path $status -Value ("PROMOTE_EXIT=" + $LASTEXITCODE) -Encoding UTF8
}
Add-Content -Path $status -Value "CHAIN_DONE" -Encoding UTF8
schtasks /Delete /TN "pku_factorlab_chain" /F | Out-Null
