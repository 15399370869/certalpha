# -*- coding: utf-8 -*-
"""MCP action coverage: does MCP have the settlement fields CSMAR is missing?"""
import json
from pathlib import Path
from collections import Counter

base = Path(r'D:\Quantity Finance\ai挖掘因子\certalpha\certalpha_runs\factor_forward_accounts_20261103_v1\campaign_455_forward_from_20261120')
day = '2026-11-20'

# Check MCP action responses - what settlement fields they provide
action_dir = base / 'mcp_required' / day / 'action_responses'
if not action_dir.exists():
    print(f"action_responses dir not found")
    # Look for action responses differently
    # They may be inside the individual attempt dirs under actions/
    actions_attempt = base / 'mcp_required' / day
    print(f"mcp_required dirs: {[d.name for d in sorted(actions_attempt.iterdir()) if d.is_dir()][:20]}")

# Check the actual MCP action response for one stock
# Look for any action response files
sample_action_path = base / 'mcp_required' / day / 'action_responses'
action_files = list(base.rglob('*action*response*'))
action_files += list(base.rglob('*adjust*response*'))
print(f"Action response files found: {len(action_files)}")
for f in action_files[:3]:
    print(f"  {f.relative_to(base)} ({f.stat().st_size} bytes)")

# Check the mcp_required directory contents more carefully
req_dir = base / 'mcp_required' / day
print(f"\nreq dir contents:")
for p in sorted(req_dir.iterdir()):
    sz = p.stat().st_size if p.is_file() else len(list(p.iterdir()))
    print(f"  {p.name} ({sz})")

# Check if there's a specific attempt directory for actions
for p in sorted(req_dir.iterdir()):
    if p.is_dir() and 'action' in p.name.lower():
        print(f"\n  Action dir {p.name}/:")
        for sp in sorted(p.iterdir()):
            print(f"    {sp.name} ({sp.stat().st_size} bytes)")
            if sp.is_dir():
                for fp in sorted(sp.iterdir()):
                    print(f"      {fp.name} ({fp.stat().st_size} bytes)")
                    if fp.name == 'response.json':
                        with open(fp, encoding='utf-8') as f:
                            body = json.load(f)
                        # Check top-level keys
                        if 'response' in body:
                            resp = body['response']
                            if isinstance(resp, dict):
                                print(f"      response keys: {list(resp.keys())[:10]}")
                                if 'structuredContent' in resp:
                                    sc = resp['structuredContent']
                                    if isinstance(sc, dict):
                                        print(f"      structuredContent keys: {list(sc.keys())[:10]}")
                                    else:
                                        print(f"      structuredContent type: {type(sc).__name__}")
                            break

# Also check if action data is already in the daily_sources
ds_path = base / 'daily_sources' / day
print(f"\ndaily_sources/{day}/:")
for p in sorted(ds_path.iterdir()):
    print(f"  {p.name} ({p.stat().st_size} bytes)")

# Check for the action query code to understand what fields MCP returns
runtime_path = Path(r'D:\Quantity Finance\ai挖掘因子\certalpha\certalpha_runs\factor_forward_accounts_20261103_v1\runtime_455_forward_v1\certalpha')
# No need to read code, we already have the settle_action logic

# Now: what's the CSMAR parquet file for 2026?
import pyarrow.parquet as pq
csmar_file = Path(r'D:\Quantity Finance\ai挖掘因子\certalpha\data_csmar\CD_Dividend\2026_p000.parquet')
if csmar_file.exists():
    pf = pq.ParquetFile(csmar_file)
    print(f"\n=== CSMAR 2026 CD_Dividend parquet ===")
    print(f"Schema: {pf.schema}")
    print(f"Row groups: {pf.metadata.num_row_groups}")
    print(f"Total rows: {pf.metadata.num_rows}")
    
    # Check column stats
    md = pf.metadata
    for rg_idx in range(min(md.num_row_groups, 2)):
        rg = md.row_group(rg_idx)
        print(f"\nRow group {rg_idx}: {rg.num_rows} rows")
        for col_idx in [0, 1, 2]:  # First few columns
            if col_idx < rg.num_columns:
                col = rg.column(col_idx)
                print(f"  Col {col_idx} ({pf.schema.column(col_idx).name}): "
                      f"has_stats={col.is_stats_set}, "
                      f"null_count={col.statistics.null_count if col.is_stats_set else 'N/A'}")
    
    # Check null counts for critical fields
    table = pf.read()
    print(f"\nColumn null counts:")
    for col_name in table.column_names:
        nulls = table.column(col_name).null_count
        total = len(table)
        print(f"  {col_name}: {nulls}/{total} null ({nulls/total*100:.1f}%)")