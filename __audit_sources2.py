# -*- coding: utf-8 -*-
"""Audit existing sources — part 2: data coverage and settlement evidence."""
import json
from pathlib import Path

base = Path(r'D:\Quantity Finance\ai挖掘因子\certalpha\certalpha_runs\factor_forward_accounts_20261103_v1\campaign_455_forward_from_20261120')
day = '2026-11-20'
gap_dir = base / 'mcp_assembled' / day / 'attempt_1795164637046028100'

# 1) Check what non-campaign dirs exist at account level
account_dir = base.parent
print("=== ACCOUNT LEVEL DIRECTORIES ===")
for d in sorted(account_dir.iterdir()):
    sz = d.stat().st_size
    desc = '(dir)' if d.is_dir() else f'({sz} bytes)'
    print(f"  {d.name} {desc}")

# 2) Check CAMPAIGN dir structure
print(f"\n=== CAMPAIGN DIR STRUCTURE ===")
for d in sorted(base.iterdir()):
    if d.is_dir():
        subs = list(d.iterdir())[:8]
        print(f"  {d.name}/: {len(list(d.iterdir()))} entries")
        for s in subs[:5]:
            if s.is_dir():
                print(f"    {s.name}/: {len(list(s.iterdir()))} sub-entries")
            else:
                print(f"    {s.name} ({s.stat().st_size} bytes)")

# 3) Check mcp_assembled attempt for settlement evidence
print(f"\n=== MCP ASSEMBLED ATTEMPT FULL LIST ===")
for f_path in sorted(gap_dir.iterdir()):
    if f_path.is_dir():
        subs = list(f_path.iterdir())
        print(f"  {f_path.name}/: {len(subs)} entries")
        for sf in sorted(subs)[:8]:
            if sf.is_dir():
                print(f"    {sf.name}/: {len(list(sf.iterdir()))} entries")
            else:
                print(f"    {sf.name} ({sf.stat().st_size} bytes)")
    else:
        print(f"  {f_path.name} ({f_path.stat().st_size} bytes)")

# 4) Find CSMAR parquet files (settlement evidence primary source)
print(f"\n=== CSMAR DATA SEARCH ===")
csmar_files = list(base.rglob('*csmar*'))
csmar_files += list(base.rglob('*CSMAR*'))
csmar_files += list(base.rglob('*dividend*'))
csmar_files += list(base.rglob('*parquet*'))
csmar_files += list(base.rglob('*cd_*'))
for f in sorted(set(str(x) for x in csmar_files)):
    print(f"  {f} ({Path(f).stat().st_size} bytes)")

# 5) Check the actual per-stock folders in campaign for any settlement action files
action_folders = sorted((base / 'after_close_service' / day).iterdir())
print(f"\n=== AFTER_CLOSE_SERVICE (day) ===")
for a in action_folders:
    sz = a.stat().st_size if a.is_file() else len(list(a.iterdir()))
    print(f"  {a.name} ({sz})")

# 6) Check after_close_service attempt directory
acs_attempt_path = base / 'after_close_service' / day / 'attempt_1795160702981992500'
if acs_attempt_path.exists():
    print(f"\n=== AFTER_CLOSE_ATTEMPT ===")
    for f in sorted(acs_attempt_path.iterdir()):
        print(f"  {f.name} ({f.stat().st_size} bytes)")

# 7) Read seed.log
seed_log = acs_attempt_path / 'seed.log'
if seed_log.exists():
    with open(seed_log, encoding='utf-8') as f:
        text = f.read()
    print(f"\n=== SEED LOG ===")
    print(text[:2000])

# 8) Read primary_gaps.log
pg_log = acs_attempt_path / 'primary_gaps.log'
if pg_log.exists():
    with open(pg_log, encoding='utf-8') as f:
        text = f.read()
    print(f"\n=== PRIMARY GAPS LOG ===")
    print(text[:2000])

# Skip the glob error — just search manually
print(f"\n=== Search for settlement evidence in assembled attempt ===")
# Read what the assembled attempt contains
for f_path in sorted(gap_dir.iterdir()):
    if f_path.name == 'historical_evidence_applied.json':
        with open(f_path, encoding='utf-8') as f:
            ev = json.load(f)
        print(f"\n  historical_evidence_applied.json keys: {list(ev.keys())}")
        for k, v in ev.items():
            print(f"    {k}: {len(v) if isinstance(v, (list, dict)) else v} entries")
        break

# 9) Check what kinds of complement jobs are created (beyond the 5 collapsed categories)
with open(gap_dir / 'gap_plan.json', encoding='utf-8') as f:
    gap = json.load(f)

reason_patterns = Counter()
for job in gap['jobs']:
    for r in job.get('reasons', []):
        reason_patterns[r] += 1

print(f"\n=== ALL REASON VARIATIONS (deduped by text) ===")
for r, c in reason_patterns.most_common(30):
    print(f"  [{c:>4}] {r}")
print(f"  Total unique reason texts: {len(reason_patterns)}")

# 10) Check if daily_sources has CSMAR dividend info
ds_path = base / 'daily_sources' / day
if ds_path.exists():
    print(f"\n=== DAILY SOURCES {day} ===")
    for f in sorted(ds_path.iterdir()):
        if f.name.endswith('.json'):
            with open(f, encoding='utf-8') as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                print(f"  {f.name}: {json.dumps({k: (len(v) if isinstance(v, (list,dict)) else v) for k,v in list(data.items())[:10]}, ensure_ascii=False)[:300]}")
            else:
                print(f"  {f.name}: type=list, len={len(data)}")

# 11) Check if any code-specific history directories have CSMAR dividend parquets
print(f"\n=== History evidence: sample stock check ===")
# 000028 has settlement issues
stock_code = '000028'
s = gap_dir / stock_code
if s.exists():
    print(f"  {stock_code}/:")
    for f in sorted(s.iterdir()):
        print(f"    {f.name} ({f.stat().st_size} bytes)")
        if f.name in ('field_provenance.json', 'success.json'):
            with open(f, encoding='utf-8') as fh:
                print(f"      content: {json.dumps(json.load(fh), ensure_ascii=False)[:600]}")

# 12) Check if there is any primary adjust data for this stock
# Look for adjust in mcp_primary
print(f"\n=== Looking for primary adjust/adjustment data ===")
for adjust_path in sorted(base.rglob('*adjust*')):
    print(f"  {adjust_path.relative_to(base)} ({adjust_path.stat().st_size} bytes)")
    if adjust_path.name == 'adjust.json':
        with open(adjust_path, encoding='utf-8') as fh:
            print(f"    content: {json.dumps(json.load(fh), ensure_ascii=False)[:300]}")

# 13) Check mcp_primary directory if it exists
mcp_primary = base / 'mcp_primary'
if mcp_primary.exists():
    print(f"\n=== MCP PRIMARY STRUCTURE ===")
    for p in sorted(mcp_primary.iterdir()):
        if p.is_dir():
            print(f"  {p.name}/: {len(list(p.iterdir()))} entries")
            for sp in sorted(p.iterdir())[:5]:
                if sp.is_dir():
                    print(f"    {sp.name}/: {len(list(sp.iterdir()))} entries")
                else:
                    print(f"    {sp.name} ({sp.stat().st_size} bytes)")

# 14) Check the existing complement_jobs reason texts more carefully
# to understand what data sources are referenced
settlement_jobs = [j for j in gap['jobs'] if 'settlement' in str(j.get('reasons', ''))]
if settlement_jobs:
    # show one full settlement job
    print(f"\n=== SAMPLE SETTLEMENT JOB ===")
    print(json.dumps(settlement_jobs[0], indent=2, ensure_ascii=False)[:800])