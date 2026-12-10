# -*- coding: utf-8 -*-
"""Deduplicated audit: unique stock codes per reason category and intersections."""
import json
from pathlib import Path
from collections import defaultdict, Counter

base = Path(r'D:\Quantity Finance\ai挖掘因子\certalpha\certalpha_runs\factor_forward_accounts_20261103_v1\campaign_455_forward_from_20261120')
day = '2026-11-20'
gap_dir = base / 'mcp_assembled' / day / 'attempt_1795164637046028100'

# 1) Load gap_plan jobs — deduplicate by stock code
with open(gap_dir / 'gap_plan.json', encoding='utf-8') as f:
    gap = json.load(f)

code_reasons = defaultdict(set)
code_jobs = defaultdict(list)
for job in gap['jobs']:
    code = job['code']
    code_jobs[code].append(job)
    for r in job.get('reasons', []):
        code_reasons[code].add(r)

print(f"=== GAP PLAN DEDUP ===")
print(f"Total jobs (raw): {len(gap['jobs'])}")
print(f"Unique stock codes with jobs: {len(code_reasons)}")

# Collapse reason categories per code
code_cats = defaultdict(set)
for code, reasons in code_reasons.items():
    for r in reasons:
        if r.startswith('Missing dated preclose'):
            code_cats[code].add('Missing_DATED_PRECLOSE')
        elif r.startswith('Missing observed historical'):
            code_cats[code].add('Missing_OBSERVED_HISTORICAL')
        elif r.startswith('Missing/conflicting settlement'):
            code_cats[code].add('SETTLEMENT_CONFLICT')
        elif 'MCP empty' in r and 'adjustment' in r:
            code_cats[code].add('MCP_EMPTY_NEEDS_ADJUST')
        elif 'MCP empty' in r:
            code_cats[code].add('MCP_EMPTY_NOT_ZERO')
        else:
            code_cats[code].add(r)

print(f"\n=== Per-category unique stock count (deduped) ===")
cat_counts = Counter()
for code, cats in code_cats.items():
    for c in cats:
        cat_counts[c] += 1
for c, cnt in sorted(cat_counts.items(), key=lambda x: -x[1]):
    print(f"  {c}: {cnt} unique codes")

# Intersection analysis
print(f"\n=== Multi-category intersection ===")
n_cats = Counter(len(v) for v in code_cats.values())
for n in sorted(n_cats):
    print(f"  Codes with {n} reason categories: {n_cats[n]}")

preclose_codes = {c for c, v in code_cats.items() if 'Missing_DATED_PRECLOSE' in v}
settle_codes = {c for c, v in code_cats.items() if 'SETTLEMENT_CONFLICT' in v}
mcp_zero_codes = {c for c, v in code_cats.items() if 'MCP_EMPTY_NOT_ZERO' in v}
mcp_adj_codes = {c for c, v in code_cats.items() if 'MCP_EMPTY_NEEDS_ADJUST' in v}
mcp_empty_all = mcp_zero_codes | mcp_adj_codes
hist_codes = {c for c, v in code_cats.items() if 'Missing_OBSERVED_HISTORICAL' in v}

print(f"\n  SETTLEMENT_CONFLICT codes: {len(settle_codes)}")
print(f"  MCP_EMPTY (any) codes: {len(mcp_empty_all)}")
print(f"  Missing_DATED_PRECLOSE codes: {len(preclose_codes)}")
print(f"  Missing_OBSERVED_HISTORICAL codes: {len(hist_codes)}")

print(f"\n  preclose ∩ settlement: {len(preclose_codes & settle_codes)}")
print(f"  preclose ∩ mcp_empty: {len(preclose_codes & mcp_empty_all)}")
print(f"  settlement ∩ mcp_empty: {len(settle_codes & mcp_empty_all)}")
print(f"  preclose ∩ historical: {len(preclose_codes & hist_codes)}")
print(f"  settlement ∩ historical: {len(settle_codes & hist_codes)}")

# Unique-only sets
only_preclose = preclose_codes - settle_codes - mcp_empty_all - hist_codes
only_settle = settle_codes - preclose_codes - mcp_empty_all - hist_codes
only_mcp = mcp_empty_all - preclose_codes - settle_codes - hist_codes
only_hist = hist_codes - preclose_codes - settle_codes - mcp_empty_all

print(f"\n  preclose only (unique, non-overlapping): {len(only_preclose)}")
print(f"  settlement only (unique, non-overlapping): {len(only_settle)}")
print(f"  mcp_empty only (unique, non-overlapping): {len(only_mcp)}")
print(f"  historical only (unique, non-overlapping): {len(only_hist)}")

# Overlap Venn counts
p_s = preclose_codes & settle_codes - mcp_empty_all - hist_codes
p_m = preclose_codes & mcp_empty_all - settle_codes - hist_codes
s_m = settle_codes & mcp_empty_all - preclose_codes - hist_codes
p_s_m = preclose_codes & settle_codes & mcp_empty_all - hist_codes
p_h = preclose_codes & hist_codes - settle_codes - mcp_empty_all
s_h = settle_codes & hist_codes - preclose_codes - mcp_empty_all
m_h = mcp_empty_all & hist_codes - preclose_codes - settle_codes
p_s_h = preclose_codes & settle_codes & hist_codes - mcp_empty_all
p_m_h = preclose_codes & mcp_empty_all & hist_codes - settle_codes
s_m_h = settle_codes & mcp_empty_all & hist_codes - preclose_codes
all_three = preclose_codes & settle_codes & mcp_empty_all & hist_codes
all_four = preclose_codes & settle_codes & mcp_empty_all & hist_codes

print(f"\n  P only: {len(only_preclose)}")
print(f"  S only: {len(only_settle)}")
print(f"  M only: {len(only_mcp)}")
print(f"  H only: {len(only_hist)}")
print(f"  P∩S: {len(p_s)}")
print(f"  P∩M: {len(p_m)}")
print(f"  S∩M: {len(s_m)}")
print(f"  P∩S∩M: {len(p_s_m)}")
print(f"  P∩H: {len(p_h)}")
print(f"  S∩H: {len(s_h)}")
print(f"  M∩H: {len(m_h)}")

# Verify sum
total_covered = (len(only_preclose) + len(only_settle) + len(only_mcp) + len(only_hist) +
                 len(p_s) + len(p_m) + len(s_m) + len(p_s_m) +
                 len(p_h) + len(s_h) + len(m_h))
print(f"\n  Sum of all disjoint sets: {total_covered}")
print(f"  Total unique codes: {len(all_codes)}")
print(f"  Match: {'YES' if total_covered == len(all_codes) else 'NO - MISMATCH'}")

# 2) Now load stocks.json issues
with open(gap_dir / 'stocks.json', encoding='utf-8') as f:
    stocks = json.load(f)

code_issues = {}
for s in stocks:
    code_issues[s['code']] = s.get('issues', [])

# Count unique settlement-problem codes from stocks.json
settle_stocks = set()
for s in stocks:
    for i in s.get('issues', []):
        if i.startswith('ACTION_ENTITLEMENT_MISSING') or i.startswith('ACTION_CASH_INVALID'):
            settle_stocks.add(s['code'])
            break

print(f"\n=== Cross-validation: stocks.json issues vs gap_plan settlement reasons ===")
print(f"Unique settle codes from stocks.json: {len(settle_stocks)}")
print(f"Unique settle codes from gap_plan: {len(settle_codes)}")
print(f"Match: {settle_stocks == settle_codes}")

if settle_stocks != settle_codes:
    only_in_stocks = settle_stocks - settle_codes
    only_in_gap = settle_codes - settle_stocks
    print(f"  Only in stocks.json: {len(only_in_stocks)} codes (sample: {sorted(only_in_stocks)[:5]})")
    print(f"  Only in gap_plan: {len(only_in_gap)} codes (sample: {sorted(only_in_gap)[:5]})")

# 3) Check issues that aren't settlement-related
other_issues = Counter()
for s in stocks:
    for i in s.get('issues', []):
        if not i.startswith('ACTION_ENTITLEMENT_MISSING') and not i.startswith('ACTION_CASH_INVALID'):
            other_issues[i] += 1
print(f"\nNon-settlement issues in stocks.json:")
for i, c in other_issues.most_common():
    print(f"  [{c:>4}] {i}")

# 4) Show date range for missing settlement
settle_dates = []
for s in stocks:
    for i in s.get('issues', []):
        if i.startswith('ACTION_ENTITLEMENT_MISSING'):
            parts = i.split(':')
            if len(parts) >= 2:
                settle_dates.append((parts[1], s['code']))
        elif i.startswith('ACTION_CASH_INVALID'):
            parts = i.split(':')
            if len(parts) >= 2:
                settle_dates.append((parts[1], s['code']))

from datetime import datetime
dates_only = sorted(set(d for d, _ in settle_dates))
print(f"\nSettlement conflict date range: {dates_only[0]} to {dates_only[-1]} ({len(dates_only)} unique dates)")
print(f"Dates before 2026-11-20 campaign start: {sum(1 for d in dates_only if d < '2026-11-20')}")
print(f"Dates after 2026-11-19 (most recent): {sum(1 for d in dates_only if d > '2026-11-19')}")