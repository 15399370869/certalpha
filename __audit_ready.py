# -*- coding: utf-8 -*-
"""Why 4144 stocks with full bars, no issues are still not ready."""
import json
from pathlib import Path
from collections import Counter

base = Path(r'D:\Quantity Finance\ai挖掘因子\certalpha\certalpha_runs\factor_forward_accounts_20261103_v1\campaign_455_forward_from_20261120')
day = '2026-11-20'
gap_dir = base / 'mcp_assembled' / day / 'attempt_1795164637046028100'

with open(gap_dir / 'stocks.json', encoding='utf-8') as f:
    stocks = json.load(f)

# Ready = bool(combined) and action_complete and not issues and not conflicts and not any(j['code']==code for j in jobs.values())
# Line 538 of forward_mixed_inputs.py

# Check: how many have action_complete (mcp_events > 0 or verified_empty)?
# And how many have complement jobs?
code_jobs = {}
with open(gap_dir / 'gap_plan.json', encoding='utf-8') as f:
    gap = json.load(f)
for j in gap['jobs']:
    code_jobs.setdefault(j['code'], []).append(j)

print(f"=== READY CONDITION BREAKDOWN ===")
# Group stocks by exactly what conditions they fail
buckets = Counter()
for s in stocks:
    code = s['code']
    has_bars = bool(s.get('combined_rows', 0))
    has_issues = bool(s.get('issues', []))
    has_jobs = code in code_jobs
    mcp_ev = s.get('mcp_events', 0)
    sett_ev = s.get('settlement_events', 0)
    has_action_complete = (mcp_ev > 0) or (mcp_ev == 0 and sett_ev == 0)  # simplified
    
    # classify
    if not has_bars:
        buckets['no_bars'] += 1
    elif has_issues:
        buckets['has_issues'] += 1
    elif has_jobs:
        buckets['has_jobs_but_ok'] += 1
    elif not has_action_complete:
        buckets['action_incomplete'] += 1
    else:
        buckets['should_be_ready_but_unknown'] += 1

for k in sorted(buckets):
    print(f"  {k}: {buckets[k]}")

# Check: the 4144 with 270 bars, no issues — does the combined rows include day 2026-11-20?
code_sample = '000001'
stock_dir = gap_dir / code_sample
if stock_dir.exists():
    # Read all files in the per-code dir
    for f_path in sorted(stock_dir.iterdir()):
        sz = f_path.stat().st_size
        print(f"\n  {f_path.name} ({sz} bytes)")
        if f_path.name == 'field_provenance.json':
            with open(f_path, encoding='utf-8') as f:
                fp = json.load(f)
            print(f"    code={fp.get('code')}, rows={fp.get('rows')}, conflicts={fp.get('conflicts')}")
            print(f"    issues={fp.get('issues')}")
            print(f"    volume_tolerance_acceptances={fp.get('volume_tolerance_acceptances')}")

# Check field_provenance for the complement field on a sample
with open(stock_dir / 'field_provenance.json', encoding='utf-8') as f:
    fp = json.load(f)

print(f"\n=== FIELD PROVENANCE (000001) detail ===")
print(f"  issues: {fp.get('issues')}")
print(f"  conflicts: {fp.get('conflicts')}")
print(f"  reference_complements: {fp.get('reference_complements')}")
print(f"  volume_adjudications: {fp.get('volume_adjudications')}")
print(f"  volume_tolerance_acceptances: {fp.get('volume_tolerance_acceptances')}")
print(f"  verified_historical_halts: {fp.get('verified_historical_halts')}")

# The missing piece: 'not any(j['code']==code for j in jobs.values())'
# Check if 000001 has a job
print(f"\n  Has jobs in gap_plan: {code_sample in code_jobs}")
if code_sample in code_jobs:
    for j in code_jobs[code_sample]:
        print(f"    job: key={j['key']}, kind={j['kind']}, reasons={j['reasons']}")

# Check if the issue is conflicts or missing preclose
print(f"\n  conflicts: {fp.get('conflicts')}")
if fp.get('conflicts'):
    print(f"  conflicts type: {type(fp.get('conflicts'))}")

# Look at the gap plan for 'P only' stock
print(f"\n=== Gap plan reasons for 000001 (a P-only stock) ===")
for j in code_jobs.get(code_sample, []):
    print(f"  {j['key']}: {j['reasons']}")

# Count how many stocks have NO jobs (should be 0 since all 5224 have preclose gap)
no_job_codes = [s['code'] for s in stocks if s['code'] not in code_jobs]
print(f"\nStocks with NO gap plan jobs: {len(no_job_codes)}")
if no_job_codes:
    print(f"  Sample: {no_job_codes[:5]}")

# The 4144 with 270 bars, no issues MUST have a job (preclose missing)
# because they can't be ready = True
for s in stocks:
    if s.get('combined_rows', 0) >= 270 and not s.get('issues') and s.get('code') in code_jobs:
        j = code_jobs[s['code']]
        first_job = j[0]
        # Show what blocks these
        break

print(f"\n=== Sample job for a healthy stock ===")
# Just take a 'P only' stock from our Venn analysis
# These have exactly 1 category: Missing_DATED_PRECLOSE
samples = [s for s in stocks if s.get('combined_rows', 0) >= 270 and not s.get('issues')]
if samples:
    first = samples[0]
    print(f"  Stock {first['code']}: combined_rows={first['combined_rows']}, issues={first['issues']}")
    for j in code_jobs.get(first['code'], []):
        print(f"  Job: {j['key']} → {j['reasons']}")