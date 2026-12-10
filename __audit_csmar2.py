# -*- coding: utf-8 -*-
"""Deep CSMAR settlement analysis: why 4765 rejected rows, only 1 accepted."""
import json
from pathlib import Path
from collections import Counter, defaultdict

p = r'D:\Quantity Finance\ai挖掘因子\certalpha\certalpha_runs\factor_forward_accounts_20261103_v1\campaign_455_forward_from_20261120\state_admissions\2026-11-20\attempt_1795161997493314000\fallback_readiness\csmar_settlement.json'

with open(p, encoding='utf-8') as f:
    csmar = json.load(f)

# Check rejection reasons
rejected = csmar.get('rejected', [])
reasons = Counter()
reason_by_type = defaultdict(int)
codes_in_rejected = set()
codes_by_date = defaultdict(set)

for r in rejected:
    ek = r.get('event_key', [])
    if len(ek) >= 2:
        codes_in_rejected.add(ek[0])
        if len(ek) >= 4:
            codes_by_date[ek[1]+'-'+ek[2]].add(ek[0])
    # Check for reason field
    if 'reason' in r:
        reasons[r['reason']] += 1
    elif 'status' in r:
        reasons[r['status']] += 1

print(f"Rejected rows: {len(rejected)}")
print(f"Unique codes in rejected: {len(codes_in_rejected)}")
print(f"Rejection reasons (from status/reason field): {dict(reasons)}")

# Look at accepted rows
accepted = csmar.get('rows', [])
print(f"\nAccepted rows: {len(accepted)}")
for a in accepted:
    print(f"  Sample accepted: key={a.get('event_key')}")

# Check reason_counts field
reason_counts = csmar.get('reason_counts', {})
print(f"\nreason_counts: {json.dumps(reason_counts, ensure_ascii=False)[:500]}")

# Check source_files to understand CSMAR parquet coverage
src_files = csmar.get('source_files_sha256', {})
print(f"\nSource files ({len(src_files)}):")
for sf, sha in sorted(src_files.items())[:30]:
    print(f"  {sf} ({sha[:20]}...)")

# Check cash basis field
print(f"\ncash_basis: {csmar.get('cash_basis')}")
print(f"cash_field: {csmar.get('cash_field')}")
print(f"cash_rule: {csmar.get('cash_rule')}")

# Check which codes have settlement data in CSMAR but were still marked as conflict
# by matching against gap_plan settlement codes
gap_dir = Path(p).parent.parent.parent.parent / 'mcp_assembled' / '2026-11-20' / 'attempt_1795164637046028100'
with open(gap_dir / 'gap_plan.json', encoding='utf-8') as f:
    gap = json.load(f)

settlement_gap_codes = set()
for j in gap['jobs']:
    if 'settlement' in str(j.get('reasons', [])):
        settlement_gap_codes.add(j['code'])

print(f"\nCSMAR has data for: {len(codes_in_rejected)} unique codes")
print(f"Gap plan settlement codes: {len(settlement_gap_codes)}")
print(f"CSMAR codes NOT in gap plan: {len(codes_in_rejected - settlement_gap_codes)}")
print(f"Gap plan codes NOT in CSMAR: {len(settlement_gap_codes - codes_in_rejected)}")

# Check the first rejected item for reason details
print(f"\nFirst 3 rejected items with full detail:")
for r in rejected[:3]:
    print(f"  key={r.get('event_key')}, fields={json.dumps(r.get('source_fields',{}), ensure_ascii=False)[:300]}")
    # Check all keys
    print(f"  all keys: {list(r.keys())}")
    # print reason if exists
    for k in r:
        if k not in ('event_key', 'source_ref', 'source_sha256', 'source_fields'):
            print(f"  {k}={r[k]}")

# Check the status field more carefully
print(f"\n=== Status/certification fields ===")
for k in ['status', 'missing_entitlements_filled_with_zero', 'historical_publication_verified', 
          'feed_completeness_certified', 'formal_evaluation_authorized', 'date_mapping_verified',
          'investor_tax_model_certified', 'settlement_accepted_rows', 'settlement_rejected_rows',
          'settlement_source_through', 'settlement_feed_completeness_certified',
          'current_day_actions_coverage_certified', 'adjustment_basis_certified']:
    v = csmar.get(k)
    print(f"  {k}: {v}")

# Find: what does the gap_plan reason text say for settlement?
print(f"\n=== Settlement gap reason (sample) ===")
for j in gap['jobs']:
    if 'settlement' in str(j.get('reasons', [])):
        print(f"  Code {j['code']}:")
        for r in j.get('reasons', []):
            print(f"    - {r}")
        break