# -*- coding: utf-8 -*-
"""Analyze CSMAR settlement structure and coverage."""
import json
from pathlib import Path
from collections import Counter

p = r'D:\Quantity Finance\ai挖掘因子\certalpha\certalpha_runs\factor_forward_accounts_20261103_v1\campaign_455_forward_from_20261120\state_admissions\2026-11-20\attempt_1795161997493314000\fallback_readiness\csmar_settlement.json'

with open(p, encoding='utf-8') as f:
    data = json.load(f)

print(f"Type: {type(data).__name__}")
if isinstance(data, dict):
    print(f"Keys ({len(data)}): {list(data.keys())[:20]}")
    for k, v in list(data.items())[:10]:
        if isinstance(v, (list, dict)):
            print(f"  {k}: {type(v).__name__}, len={len(v)}")
            if isinstance(v, list) and len(v) > 0:
                print(f"    first item: {json.dumps(v[0], ensure_ascii=False)[:300]}")
        else:
            print(f"  {k}: {v}")
elif isinstance(data, list):
    print(f"Length: {len(data)}")
    if len(data) > 0:
        print(f"First item keys: {list(data[0].keys())[:20] if isinstance(data[0], dict) else 'list element'}")
        # Count unique codes
        if isinstance(data[0], dict) and 'code' in data[0]:
            codes = set(d['code'] for d in data)
            print(f"Unique codes: {len(codes)}")

# Check what the summary.json says
summary_path = Path(p).parent / 'summary.json'
if summary_path.exists():
    with open(summary_path, encoding='utf-8') as f:
        summary = json.load(f)
    print(f"\n=== FALLBACK READINESS SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:2000])

# Check states.json
states_path = Path(p).parent.parent / 'states.json'
if states_path.exists():
    with open(states_path, encoding='utf-8') as f:
        states = json.load(f)
    if isinstance(states, dict):
        print(f"\n=== STATES ===")
        print(f"Keys: {list(states.keys())[:20]}")
        for k, v in list(states.items())[:5]:
            print(f"  {k}: {str(type(v))}, ", end='')
            if isinstance(v, list):
                print(f"len={len(v)}")
            elif isinstance(v, dict):
                print(f"keys={list(v.keys())[:10]}")
            else:
                print(f"value={v}")
    elif isinstance(states, list):
        print(f"\n=== STATES (list, {len(states)} items) ===")
        if len(states) > 0:
            print(f"Sample: {json.dumps(states[0], ensure_ascii=False)[:500]}")