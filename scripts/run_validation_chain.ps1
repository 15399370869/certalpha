$ErrorActionPreference = "Continue"
$env:PYTHONPATH = $null
$env:PYTHONHOME = $null
$repo = "D:\Quantity Finance\ai挖掘因子\certalpha"
Set-Location $repo
$status = "$repo\scripts\validation_chain.status"
$base = "$repo\certalpha_runs\pku_factor_lab_validation_v1"
$logs = "$base\logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$py = ".\.venv\Scripts\python.exe"
function W($m) { Add-Content -Path $status -Value ((Get-Date -Format "yyyy-MM-dd HH:mm:ss") + " " + $m) -Encoding UTF8 }
function FAIL($m) { W ("CHAIN_FAIL " + $m); schtasks /Delete /TN "pku_val_chain" /F | Out-Null; exit 1 }

# ============================================================================
# 2026-10-10 审计 P0-2 修复: fail-closed 化
# 原实现三处漏洞 (审计原文):
#   (a) 只 foreach @("A","B","C","D") 等 success_report, 完全不等待/判定
#       neg_label / neg_input —— 负对照失败时链条照常推进;
#   (b) $ErrorActionPreference="Continue" + 各步只 W 记录 $LASTEXITCODE 而不 gate
#       —— 任何步骤失败仍写 CHAIN_DONE, "流程完成" 被误读成 "验证通过";
#   (c) 不检查审计完整性 / 冻结哈希。
# 现在: 负对照为硬门 (§0), 任一子步 rc != 0 即 CHAIN_FAIL, 绝不写 CHAIN_DONE。
# ============================================================================
W "CHAIN_START (fail-closed v2, 2026-10-10 审计 P0-2 修复)"

# ── §0 负对照硬门 (审计 P0-1; 协议判据原文) ─────────────────────────────────
# "标签置换负对照: y5 按 20 日块置换 (seed=4242), D 策略 fold1 x120
#  -> 合格判据: mine_passed <= 6/120 且 <= 0.5 x 真实D折1过闸数"
$deadline0 = (Get-Date).AddHours(4)
while ($true) {
  $missing = @()
  foreach ($s in @("neg_label", "neg_input")) {
    if (-not (Test-Path "$base\strategy_$s\success_report.json")) { $missing += $s }
  }
  if ($missing.Count -eq 0) { break }
  if ((Get-Date) -gt $deadline0) { FAIL ("NEG_WAIT_TIMEOUT missing=" + ($missing -join ",")) }
  Start-Sleep -Seconds 60
}
$d1 = 0
$dled = "$base\strategy_D\candidate_ledger.jsonl"
if (Test-Path $dled) {
  $d1 = @(Get-Content $dled -Encoding UTF8 | Where-Object { $_ -match '"fold":\s*1' -and $_ -match '"status":\s*"mine_passed"' }).Count
}
$frac_lim = [Math]::Floor(0.5 * $d1)
foreach ($s in @("neg_label", "neg_input")) {
  $sr = Get-Content "$base\strategy_$s\success_report.json" -Raw -Encoding UTF8 | ConvertFrom-Json
  $n = [int]$sr.n_mine_passed
  W ("NEG_CONTROL $s n_mine_passed=$n abs_limit=6 frac_limit=0.5*$d1=$frac_lim")
  if ($n -gt 6) { FAIL ("NEGATIVE_CONTROL_FAIL $s n=$n > 6/120") }
  if ($n -gt $frac_lim) { FAIL ("NEGATIVE_CONTROL_FAIL $s n=$n > 0.5*D_fold1=$frac_lim") }
}
$csp = "$base\CAMPAIGN_STATUS.json"
if (Test-Path $csp) {
  $cv = (Get-Content $csp -Raw -Encoding UTF8 | ConvertFrom-Json).verdict
  W ("CAMPAIGN_STATUS verdict=" + $cv)
  if ($cv -ne "PASS") { FAIL ("CAMPAIGN_VERDICT_NOT_PASS verdict=$cv") }
}
W "NEG_CONTROLS_PASS"

# ── §1 等 mine 四路 (A/B/C/D) ───────────────────────────────────────────────
$deadline = (Get-Date).AddHours(8)
while ($true) {
  $done = @()
  foreach ($s in @("A", "B", "C", "D")) { if (Test-Path "$base\strategy_$s\success_report.json") { $done += $s } }
  if ($done.Count -eq 4) { break }
  if ((Get-Date) -gt $deadline) { FAIL ("WAIT_TIMEOUT done=" + ($done -join ",")) }
  Start-Sleep -Seconds 60
}
W "MINE_ALL_DONE"

# ── §2 下游各步: 逐一 gate rc ──────────────────────────────────────────────
$script:stepfail = @()
function STEP($label, $stepArgs) {
  & $py -u @stepArgs *> "$logs\$label.log"
  $rc = $LASTEXITCODE
  W ("EXIT_$label=" + $rc)
  if ($rc -ne 0) { $script:stepfail += ("$label=" + $rc) }
}
$sel_ok = @()
foreach ($s in @("A", "B", "C", "D")) {
  & $py -u "scripts\pku_val_select.py" --strategy $s *> "$logs\select_$s.log"
  $rc = $LASTEXITCODE
  W ("SELECT_EXIT_$s=" + $rc)
  if ($rc -eq 0) { $sel_ok += $s } else { $script:stepfail += ("select_$s=" + $rc) }
}
foreach ($s in $sel_ok) {
  & $py -u "scripts\pku_val_outer.py" --strategy $s *> "$logs\outer_$s.log"
  $rc = $LASTEXITCODE
  W ("OUTER_EXIT_$s=" + $rc)
  if ($rc -ne 0) { $script:stepfail += ("outer_$s=" + $rc) }
}
STEP "selector" @("scripts\pku_val_selector.py")
STEP "stats" @("scripts\pku_val_stats.py")
STEP "portfolio" @("scripts\pku_val_portfolio.py", "--b0", "certalpha_runs\pku_portfolio\inputs\b0_formula_oof.parquet", "--b1", "certalpha_runs\pku_portfolio\inputs\b1_catrRA_oof.parquet")

# ── §3 收口: 任一步失败 → CHAIN_FAIL, 绝不写 CHAIN_DONE ────────────────────
if ($script:stepfail.Count -gt 0) { FAIL ("STEP_FAILED " + ($script:stepfail -join "; ")) }
schtasks /Delete /TN "pku_val_chain" /F | Out-Null
W "CHAIN_DONE"
