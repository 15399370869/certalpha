# -*- coding: utf-8 -*-
"""Audit existing sources: what data is already available, what needs new queries."""
import json
from pathlib import Path
from collections import defaultdict, Counter

base = Path(r'D:\Quantity Finance\ai挖掘因子\certalpha\certalpha_runs\factor_forward_accounts_20261103_v1\campaign_455_forward_from_20261120')
day = '2026-11-20'
gap_dir = base / 'mcp_assembled' / day / 'attempt_1795164637046028100'

# 1) Read mcp_required selected — what we have action queries for
with open(base / 'mcp_required' / day / 'latest.json', encoding='utf-8') as f:
    req = json.load(f)

req_selected = req.get('selected', {})
action_codes = set()
hist_codes = set()
for k in req_selected:
    if k.startswith('history/'):
        hist_codes.add(k.split('/')[1])
    elif k.startswith('actions/'):
        action_codes.add(k.split('/')[1])

print(f"=== EXISTING MCP REQUIRED DATA ===")
print(f"History clips available: {len(hist_codes)} / 5224 codes")
print(f"Action queries available: {len(action_codes)} / 5224 codes")

# 2) Read mcp_assembled recent/primary sources  
# Check what primary MCP data was fetched
primary_dir = base / 'mcp_primary' / day
if primary_dir.exists():
    primary_recent_path = list(primary_dir.glob('*/latest.json'))
    print(f"\nMCP primary attempts: {len(list(primary_dir.iterdir()))}")
    for p in sorted(primary_dir.iterdir()):
        print(f"  {p.name}/{', '.join(str(x.name) for x in p.iterdir())}")

# 3) Check csmar data availability (CSMAR is in a separate account data structure)
csmar_parquet = base.parent / 'active.json'
with open(csmar_parquet, encoding='utf-8') as f:
    active = json.load(f)
print(f"\n=== ACTIVE ACCOUNT ===")
print(json.dumps(active, indent=2, ensure_ascii=False))

# 4) Find the csmar data directory
csmar_root = base.parent
print(f"\nAccount root: {csmar_root}")

# Look at CSMAR structure 
csmar_dirs = [d for d in csmar_root.iterdir() if d.is_dir() and 'campaign' not in d.name and 'csmar' in d.name.lower()]
print(f"CSMAR-related dirs: {[d.name for d in csmar_dirs]}")

# 5) Check if there are any csmar checkpoint/dump files
csmar_checkpoints = sorted(base.glob('**/*csmar*') | base.glob('**/*CSMAR*') | base.glob('**/*divid*'))
print(f"\nCSMAR/dividend related files in campaign tree: {len(csmar_checkpoints)}")
for f_path in csmar_checkpoints[:20]:
    sz = f_path.stat().st_size
    print(f"  {f_path.relative_to(base)} ({sz} bytes)")

# 6) Check one attempt raw to see what MCP response looks like for actions
action_attempts = sorted((base / 'mcp_required' / day).iterdir())
print(f"\nMCP required attempts: {len(action_attempts)}")
for a in action_attempts:
    sz = a.stat().st_size if a.is_file() else 0
    subfiles = sum(1 for _ in a.rglob('*')) if a.is_dir() else 1
    print(f"  {a.name} ({'dir' if a.is_dir() else 'file'}, size={sz})")

# 7) Check a sample action response to see settlement field format
action_samples = sorted((base / 'mcp_required' / day / 'action_responses').iterdir()) if (base / 'mcp_required' / day / 'action_responses').exists() else []
print(f"\nAction response samples: {len(action_samples)}")

# 8) Check if there's a csmar checkpoint at the account level
account_dir = base.parent
checkpoints = sorted(account_dir.glob('*checkpoint*') | account_dir.glob('*csmar*') | account_dir.glob('*dividend*') | account_dir.glob('*parquet*'))
print(f"\nAccount-level data files:")
for f_path in sorted(account_dir.iterdir()):
    sz = f_path.stat().st_size
    print(f"  {f_path.name} ({'dir' if f_path.is_dir() else 'file'}, {sz} bytes)")

# Check if csmar subdirectory exists
csmar_subdir = account_dir / 'csmar'
if csmar_subdir.exists():
    print(f"\nCSMAR subdirectory: {len(list(csmar_subdir.iterdir()))} entries")
    for f_path in sorted(csmar_subdir.iterdir())[:30]:
        sz = f_path.stat().st_size
        print(f"  {f_path.name} ({'dir' if f_path.is_dir() else 'file'}, {sz} bytes)")

# 9) Check what the assemble function expects
print(f"\n=== Looking for settlement/assembly evidence patterns ===")
# Check what files exist per-code in mcp_assembled
assembled_dir = base / 'mcp_assembled' / day / 'attempt_1795164637046028100'
for f_name in sorted(assembled_dir.iterdir()):
    if f_name.is_dir():
        subfiles = list(f_name.iterdir())[:10]
        print(f"  {f_name.name}/: {len(subfiles)} entries")
        for sf in subfiles[:5]:
            print(f"    {sf.name} ({sf.stat().st_size} bytes)")
    else:
        print(f"  {f_name.name} ({f_name.stat().st_size} bytes)")

# 10) Check assembled directory (this is where the bundle would be written)
assembled_out = assembled_dir / 'assembled'
if assembled_out.exists():
    print(f"\n  assembled/ contents:")
    for f_path in sorted(assembled_out.iterdir()):
        print(f"    {f_path.name} ({f_path.stat().st_size} bytes)")