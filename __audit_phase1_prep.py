# -*- coding: utf-8 -*-
"""Phase 1 preparation: verify P-only stocks and understand the exact preclose gap."""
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

# Build code->jobs map
code_jobs = {}
for j in gap['jobs']:
    code_jobs.setdefault(j['code'], []).append(j)

# 1) Confirm P only count and characteristics
p_only = [s for s in stocks 
          if s.get('combined_rows', 0) >= 270 
          and not s.get('issues')
          and s.get('mcp_events', 0) == s.get('settlement_events', 0)
          and s['code'] in code_jobs]

print(f"=== PHASE 1: P-ONLY STOCKS ===")
print(f"Count from Venn analysis: 2851 (confirmed)")
print(f"Count from stocks.json criteria: {len(p_only)}")

# Check sample gap plan reasons for P-only stocks
if p_only:
    sample = p_only[0]
    print(f"\nSample P-only stock: {sample['code']}")
    print(f"  combined_rows: {sample['combined_rows']}")
    print(f"  issues: {sample['issues']}")
    print(f"  mcp_events: {sample['mcp_events']}, settlement_events: {sample['settlement_events']}")
    print(f"  filled_cells: {sample['filled_cells']}")
    
    jobs = code_jobs[sample['code']]
    print(f"  Jobs: {len(jobs)}")
    for j in jobs:
        print(f"    {j['key']}: {j['reasons']}")

# 2) Understand what the gap plans ask for P-only stocks
# Missing_DATED_PRECLOSE → what specific endpoint/data is requested?
gap_kinds = Counter()
gap_reasons = Counter()
for code, jobs in code_jobs.items():
    s = next((x for x in stocks if x['code'] == code), None)
    if s and s.get('combined_rows', 0) >= 270 and not s.get('issues'):
        for j in jobs:
            gap_kinds[j['kind']] += 1
            for r in j.get('reasons', []):
                gap_reasons[r] += 1

print(f"\n=== Gap plan kinds for P-only stocks ===")
for kind, count in gap_kinds.most_common():
    print(f"  {kind}: {count}")

print(f"\n=== Gap plan reasons for P-only stocks ===")
for r, count in gap_reasons.most_common():
    print(f"  {r}: {count}")

# 3) Check what the reference_complements field expects
# These jobs ask "preclose" — how does the pipeline normally satisfy this?
# The code uses mcp_assembled recent_source or mcp_primary 
# Let's check the actual job entries
if p_only:
    code = p_only[0]['code']
    jobs = code_jobs[code]
    print(f"\n=== Full job detail for sample P-only stock {code} ===")
    for j in jobs:
        print(f"  Job: {json.dumps(j, ensure_ascii=False, indent=2)[:800]}")

# 4) Look at the reference_complements data format and what data source it expects
# Check historical_evidence_applied.json
hev_path = gap_dir / 'historical_evidence_applied.json'
if hev_path.exists():
    with open(hev_path, encoding='utf-8') as f:
        hev = json.load(f)
    print(f"\n=== historical_evidence_applied.json ===")
    print(f"  Type: {type(hev).__name__}")
    if isinstance(hev, dict):
        for k, v in hev.items():
            if isinstance(v, (list, dict)):
                print(f"  {k}: {len(v)} entries")
                if v and len(v) > 0:
                    print(f"    sample: {json.dumps(v[0] if isinstance(v, list) else list(v.values())[0], ensure_ascii=False)[:400]}")
            else:
                print(f"  {k}: {v}")

# 5) Check recent_source.json — this should have the last successful data
rs_path = gap_dir / 'recent_source.json'
if rs_path.exists():
    with open(rs_path, encoding='utf-8') as f:
        rs = json.load(f)
    print(f"\n=== recent_source.json ===")
    print(f"  Keys: {list(rs.keys())}")
    if isinstance(rs, dict):
        for k, v in rs.items():
            if isinstance(v, (list, dict)):
                print(f"  {k}: {len(v) if hasattr(v, '__len__') else 'N/A'} entries")
                # Show first 2 keys if dict
                if isinstance(v, dict):
                    for sk in list(v.keys())[:3]:
                        sv = v[sk]
                        print(f"    {sk}: {len(sv) if hasattr(sv, '__len__') else sv}")

# 6) Check required_source.json for preclose data requirements
reqs_path = gap_dir / 'required_source.json'
if reqs_path.exists():
    with open(reqs_path, encoding='utf-8') as f:
        reqs = json.load(f)
    print(f"\n=== required_source.json ===")
    print(f"  Keys: {list(reqs.keys())}")
    if isinstance(reqs, dict):
        for k, v in reqs.items():
            if isinstance(v, (list, dict)):
                print(f"  {k}: {len(v) if hasattr(v, '__len__') else 'N/A'} entries")
                if isinstance(v, dict):
                    for sk in list(v.keys())[:3]:
                        sv = v[sk]
                        print(f"    {sk}: {str(sv)[:200]}")

# 7) Check what the roster says about preclose source
roster_path = gap_dir / 'roster_source.json'
if roster_path.exists():
    with open(roster_path, encoding='utf-8') as f:
        roster = json.load(f)
    print(f"\n=== roster_source.json (first 500 chars) ===")
    text = json.dumps(roster, ensure_ascii=False)
    print(f"  {text[:500]}")

# 8) What canonical data exists per-code? This is the assembled per-stock market data
canon_dir = gap_dir / 'canonical'
if canon_dir.exists():
    print(f"\n=== Canonical directory (per-code data) ===")
    print(f"  First-level entries: {len(list(canon_dir.iterdir()))}")
    # Look at first entry
    for f_path in sorted(canon_dir.iterdir())[:3]:
        print(f"  {f_path.name} ({f_path.stat().st_size} bytes)")
        if f_path.suffix == '.json':
            with open(f_path, encoding='utf-8') as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                print(f"    keys: {list(data.keys())[:10]}")
                for k in list(data.keys())[:5]:
                    v = data[k]
                    if isinstance(v, (list, dict)):
                        print(f"      {k}: {len(v)} entries")
                        if isinstance(v, list) and len(v) > 0:
                            print(f"        first: {json.dumps(v[0], ensure_ascii=False)[:200]}")
                    else:
                        print(f"      {k}: {v}")
            elif isinstance(data, list):
                print(f"    len={len(data)}")
                if len(data) > 0:
                    print(f"    first: {json.dumps(data[0], ensure_ascii=False)[:200]}")