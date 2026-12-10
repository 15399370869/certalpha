# -*- coding: utf-8 -*-
"""Phase 1 feasibility: can existing recent_source data satisfy the preclose gap?"""
import json
from pathlib import Path
from collections import Counter

base = Path(r'D:\Quantity Finance\ai挖掘因子\certalpha\certalpha_runs\factor_forward_accounts_20261103_v1\campaign_455_forward_from_20261120')
day = '2026-11-20'
gap_dir = base / 'mcp_assembled' / day / 'attempt_1795164637046028100'

with open(gap_dir / 'stocks.json', encoding='utf-8') as f:
    stocks = json.load(f)

with open(gap_dir / 'gap_plan.json', encoding='utf-8') as f:
    gap = json.load(f)

code_jobs = {}
for j in gap['jobs']:
    code_jobs.setdefault(j['code'], []).append(j)

# 1) Verify that recent_source's 5224 * 182 fields contains preclose data
# Read recent_source selected structure
with open(gap_dir / 'recent_source.json', encoding='utf-8') as f:
    rs = json.load(f)

# Check what fields are stored for a sample code
sel = rs.get('selected', {})
if sel:
    sample_code = list(sel.keys())[0]
    sample_data = sel[sample_code]
    print(f"=== Recent_source sample: {sample_code} ===")
    print(f"  Type: {type(sample_data).__name__}")
    if isinstance(sample_data, dict):
        print(f"  Keys count: {len(sample_data)}")
        print(f"  Sample keys: {list(sample_data.keys())[:20]}")
        print(f"  ...")
        for k in sorted(sample_data.keys()):
            print(f"  {k}: {sample_data[k]}")
    elif isinstance(sample_data, list):
        print(f"  Length: {len(sample_data)}")
        if len(sample_data) > 0:
            print(f"  First: {sample_data[0]}")
            print(f"  Last: {sample_data[-1]}")

# 2) Check required_source.json - what does the MCP response look like?
with open(gap_dir / 'required_source.json', encoding='utf-8') as f:
    reqs = json.load(f)

# Check history responses which contain the MCP price data  
history_selected = {k: v for k, v in reqs.get('selected', {}).items() if k.startswith('history/')}
print(f"\n=== MCP History responses ===")
print(f"  Total history entries: {len(history_selected)}")

# Check one history response
if history_selected:
    sample_code = list(history_selected.keys())[0].split('/')[1]
    sample_path = history_selected[list(history_selected.keys())[0]]
    # Look for raw.parquet file
    sample_dir = Path(sample_path)
    if sample_dir.exists():
        print(f"\n=== Sample MCP history response: {sample_code} ===")
        for f_name in sorted(sample_dir.iterdir()):
            sz = f_name.stat().st_size
            print(f"  {f_name.name} ({sz} bytes)")
            if f_name.name == 'response.json':
                with open(f_name, encoding='utf-8') as fh:
                    resp = json.load(fh)
                print(f"  response keys: {list(resp.keys())}")
                if isinstance(resp.get('response'), dict):
                    r = resp['response']
                    print(f"  response->keys: {list(r.keys())[:10]}")
                    if 'structuredContent' in r:
                        sc = r['structuredContent']
                        print(f"  structuredContent type: {type(sc).__name__}")
                        if isinstance(sc, list) and len(sc) > 0:
                            print(f"  first item: {json.dumps(sc[0], ensure_ascii=False)[:300]}")
                            print(f"  last item: {json.dumps(sc[-1], ensure_ascii=False)[:300]}")

# 3) Check the canonical directory — this is the per-code processed data
# The 5226 entries have 0 bytes — what are they?
canon_dir = gap_dir / 'canonical'
print(f"\n=== Canonical entries detail ===")
for f_name in sorted(canon_dir.iterdir())[:10]:
    sz = f_name.stat().st_size
    print(f"  {f_name.name} ({sz} bytes)")
    if sz == 0 and f_name.is_file():
        print(f"    (empty file)")
    elif f_name.is_file():
        with open(f_name, encoding='utf-8') as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            print(f"    keys: {list(data.keys())[:10]}")
            vals = {k: len(v) if isinstance(v,(list,dict)) else v for k,v in list(data.items())[:5]}
            print(f"    sizes: {vals}")

# 4) What does the forward_pipeline.py ready() check specifically need?
# Let's look at the pipeline code
runtime_code = Path(r'D:\Quantity Finance\ai挖掘因子\certalpha\certalpha_runs\factor_forward_accounts_20261103_v1\runtime_455_forward_v1\certalpha')
pipeline_path = runtime_code / 'forward_pipeline.py'
if pipeline_path.exists():
    print(f"\n=== Pipeline code <ready check> ===")
    with open(pipeline_path, encoding='utf-8') as f:
        lines = f.readlines()
    for i, line in enumerate(lines, 1):
        if 'ready' in line.lower() and ('preclose' in line.lower() or 'complete' in line.lower()):
            print(f"  L{i}: {line.rstrip()}")
    # Also search for _ready function
    for i, line in enumerate(lines):
        if 'def _ready' in line or 'def ready' in line or 'is_ready' in line:
            print(f"\n  Function at L{i}: {line.rstrip()}")
            # Print the next 10 lines
            for j in range(i, min(i+15, len(lines))):
                print(f"    L{j+1}: {lines[j].rstrip()}")
            break

# 5) Check forward_mixed_inputs.py around line 538 for the _ready condition
mcp_path = runtime_code / 'forward_mixed_inputs.py'
with open(mcp_path, encoding='utf-8') as f:
    lines = f.readlines()
print(f"\n=== _ready() condition at L538 ===")
for i in range(max(0, 535), min(560, len(lines))):
    print(f"  L{i+1}: {lines[i].rstrip()}")

# 6) Check what the gap_plan jobs actually request — are they full-bar queries 
# or just single-day preclose queries?
preclose_only_jobs = []
full_bar_jobs = []
for j in gap['jobs']:
    if j['kind'] == 'bars' and j['start'] == j['end']:
        preclose_only_jobs.append(j)
    else:
        full_bar_jobs.append(j)

print(f"\n=== Gap plan job scope ===")
print(f"  Multi-day bar queries (full history): {len(full_bar_jobs)}")
print(f"  Single-day bar queries (preclose only): {len(preclose_only_jobs)}")

# Group by date requirement
daily_counts = Counter()
for j in gap['jobs']:
    if j['kind'] == 'bars':
        dates = j.get('reasons', [''])[0].rsplit(': ')[-1] if j.get('reasons') else ''
        daily_counts[dates] += 1

print(f"\n  Date-specific preclose gaps:")
for dates, count in daily_counts.most_common():
    print(f"    [{count:>5}] {dates}")

# 7) Check the actual forward_pipeline.py reference_complements loop   
# what triggers reference_complements and how they're resolved
print(f"\n=== Checking how preclose is normally resolved ===")
for i, line in enumerate(lines):
    if 'reference_complement' in line.lower() or 'batched_preclose' in line.lower():
        start = max(0, i-1)
        end = min(len(lines), i+3)
        for j in range(start, end):
            print(f"  L{j+1}: {lines[j].rstrip()}")
        print()