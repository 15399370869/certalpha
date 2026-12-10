# -*- coding: utf-8 -*-
"""Final audit: verify MCP action response contents and what CSMAR data exists."""
import json
from pathlib import Path
from collections import Counter, defaultdict

base = Path(r'D:\Quantity Finance\ai挖掘因子\certalpha\certalpha_runs\factor_forward_accounts_20261103_v1\campaign_455_forward_from_20261120')
day = '2026-11-20'

# 1) Check the csmar action evidence — was it actually loaded?
csmar_evidence_dir = base / 'state_admissions' / day / 'attempt_1795161997493314000' / 'csmar_evidence'
if csmar_evidence_dir.exists():
    print(f"=== CSMAR EVIDENCE DIR ===")
    for f in sorted(csmar_evidence_dir.iterdir()):
        print(f"  {f.name} ({f.stat().st_size} bytes)")

# 2) Check csmar block result files
admissions_dir = base / 'state_admissions' / day / 'attempt_1795161997493314000'
print(f"\n=== ADMISSIONS ATTEMPT DIR ===")
for f in sorted(admissions_dir.iterdir()):
    print(f"  {f.name} ({'dir' if f.is_dir() else 'file'})")

# 3) Check mcp_assembled per-code file for samples with settlement issues
gap_dir = base / 'mcp_assembled' / day / 'attempt_1795164637046028100'

# Check field_provenance.json for a sample settlement-conflicted stock
stock_with_settle = '000028'  # Has ACTION_ENTITLEMENT_MISSING
stock_dir = gap_dir / stock_with_settle
if stock_dir.exists():
    prov_path = stock_dir / 'field_provenance.json'
    if prov_path.exists():
        with open(prov_path, encoding='utf-8') as f:
            prov = json.load(f)
        print(f"\n=== FIELD PROVENANCE for {stock_with_settle} ===")
        print(f"  code: {prov.get('code')}")
        print(f"  rows: {prov.get('rows')}")
        print(f"  mcp_events: {prov.get('mcp_events')}")
        print(f"  settlement_events: {prov.get('settlement_events')}")
        print(f"  issues: {prov.get('issues')}")
        print(f"  reference_complements: {prov.get('reference_complements')}")
        
        # Check adjust.json for MCP settlement data
        adj_path = stock_dir / 'adjust.json'
        if adj_path.exists():
            with open(adj_path, encoding='utf-8') as f:
                adj = json.load(f)
            print(f"\n  adjust.json:")
            print(f"    error_code: {adj.get('error_code')}")
            print(f"    endpoint: {adj.get('endpoint')}")
            print(f"    rows (first 3): {json.dumps(adj.get('rows', [])[:3], ensure_ascii=False)}")
        
        # Check dividend files
        for yr in ('2025', '2026'):
            div_path = stock_dir / f'dividends_{yr}.json'
            if div_path.exists():
                with open(div_path, encoding='utf-8') as f:
                    div = json.load(f)
                print(f"\n  dividends_{yr}.json: endpoint={div.get('endpoint')}, {len(div.get('rows', []))} rows, fields={div.get('fields')}")
                if div.get('rows'):
                    print(f"    first row: {div['rows'][0]}")
                
        # Check success.json
        succ_path = stock_dir / 'success.json'
        if succ_path.exists():
            print(f"\n  success.json EXISTS (stock is ready!)")
        else:
            print(f"\n  success.json NOT FOUND (stock not ready)")

# 4) Check a stock that HAS combined_rows=270 but has settlement issues
print(f"\n=== Checking stocks with full bars but settlement issues ===")
with open(gap_dir / 'stocks.json', encoding='utf-8') as f:
    stocks = json.load(f)

full_bars_with_settle = [s for s in stocks if s.get('combined_rows', 0) >= 270 
                          and any(i.startswith('ACTION_ENTITLEMENT_MISSING') or i.startswith('ACTION_CASH_INVALID') for i in s.get('issues', []))]
print(f"Stocks with 270+ combined rows AND settlement issues: {len(full_bars_with_settle)}")

full_bars_no_settle = [s for s in stocks if s.get('combined_rows', 0) >= 270
                        and not any(i.startswith('ACTION_ENTITLEMENT_MISSING') or i.startswith('ACTION_CASH_INVALID') for i in s.get('issues', []))]
print(f"Stocks with 270+ combined rows NO settlement issues: {len(full_bars_no_settle)}")

# These are the 2851 'P only' — they need preclose but have no settlement issues
# Let's verify
p_only_stocks = [s for s in stocks if s.get('combined_rows', 0) >= 270
                  and not s.get('issues') and s.get('mcp_events', 0) == s.get('settlement_events', 0)]
print(f"Stocks with full bars, no issues, mcp_events==settlement_events: {len(p_only_stocks)}")
if p_only_stocks:
    sample = p_only_stocks[0]
    print(f"  Sample: code={sample['code']}, combined_rows={sample['combined_rows']}, "
          f"mcp_events={sample['mcp_events']}, settlement_events={sample['settlement_events']}")
    # Check this stock for completeness
    print(f"\n  all fields: {json.dumps(sample, ensure_ascii=False)}")

# 5) For cash_invalid stocks, check what the specific dates are
cash_invalid = [s for s in stocks if any(i.startswith('ACTION_CASH_INVALID') for i in s.get('issues', []))]
print(f"\n=== ACTION_CASH_INVALID stocks ===")
for s in cash_invalid:
    print(f"  {s['code']}: combined_rows={s['combined_rows']}, issues={s['issues']}")

# 6) Check the actual csmar event rows loaded for a settlement stock
# showing the difference between what's in csmar versus what settle_action expects
set_stock_dir = gap_dir / stock_with_settle
dividends_path = set_stock_dir / 'dividends_2026.json'
if dividends_path.exists():
    with open(dividends_path, encoding='utf-8') as f:
        div = json.load(f)
    print(f"\n=== ALL dividend rows for {stock_with_settle} (2026) ===")
    fields = div.get('fields', [])
    for row in div.get('rows', []):
        row_dict = dict(zip(fields, row))
        print(f"  {row_dict}")

# Check if csmar rows exist for this code in the settlement package
csmar_path = base / 'state_admissions' / day / 'attempt_1795161997493314000' / 'fallback_readiness' / 'csmar_settlement.json'
with open(csmar_path, encoding='utf-8') as f:
    csmar_settle = json.load(f)

print(f"\n=== CSMAR settlement rows for {stock_with_settle} ===")
# Find in rejected
for r in csmar_settle.get('rejected', []):
    if r['event_key'][0] == '000028':
        print(f"  REJECTED: key={r['event_key']}, reasons={r.get('reasons')}")
        print(f"    fields: Btperdiv={r['source_fields'].get('Btperdiv')}, Perspt={r['source_fields'].get('Perspt')}, Pertran={r['source_fields'].get('Pertran')}")
        print(f"    Exdistdt={r['source_fields'].get('Exdistdt')}, Divdt={r['source_fields'].get('Divdt')}")
        
# Find in accepted
for r in csmar_settle.get('rows', []):
    if '000028' in str(r.get('event_key', [])):
        print(f"  ACCEPTED: key={r['event_key']}")