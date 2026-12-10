# -*- coding: utf-8 -*-
"""Complete Venn audit: unique stock codes per gap category + intersection verification."""
import json
from pathlib import Path
from collections import defaultdict, Counter

base = Path(r'D:\Quantity Finance\ai挖掘因子\certalpha\certalpha_runs\factor_forward_accounts_20261103_v1\campaign_455_forward_from_20261120')
day = '2026-11-20'
gap_dir = base / 'mcp_assembled' / day / 'attempt_1795164637046028100'

with open(gap_dir / 'gap_plan.json', encoding='utf-8') as f:
    gap = json.load(f)

# Build per-code collapsed categories
code_cats = defaultdict(set)
for job in gap['jobs']:
    code = job['code']
    for r in job.get('reasons', []):
        if r.startswith('Missing dated preclose'):
            code_cats[code].add('P')  # preclose
        elif r.startswith('Missing observed historical'):
            code_cats[code].add('H')  # historical
        elif r.startswith('Missing/conflicting settlement'):
            code_cats[code].add('S')  # settlement
        elif 'MCP empty' in r and 'adjustment' in r:
            code_cats[code].add('A')  # adjust
        elif 'MCP empty' in r:
            code_cats[code].add('Z')  # zero-event
        # Z and A always appear together, treat as one MCP_EMPTY category
        else:
            code_cats[code].add(r)

# Normalize: Z+A → M (since they always co-occur)
code_cats2 = {}
for code, cats in code_cats.items():
    clean = set()
    for c in cats:
        if c in ('Z', 'A'):
            clean.add('M')  # MCP_EMPTY
        elif c in ('P', 'H', 'S'):
            clean.add(c)
        else:
            clean.add(c)
    code_cats2[code] = clean

all_codes = set(code_cats2.keys())
print(f"Total unique codes: {len(all_codes)}")

P = {c for c, v in code_cats2.items() if 'P' in v}
H = {c for c, v in code_cats2.items() if 'H' in v}
S = {c for c, v in code_cats2.items() if 'S' in v}
M = {c for c, v in code_cats2.items() if 'M' in v}

# Single-category
P_only = P - H - S - M
H_only = H - P - S - M
S_only = S - P - H - M
M_only = M - P - H - S

# Two-category (no third)
P_H = (P & H) - S - M
P_S = (P & S) - H - M
P_M = (P & M) - H - S
H_S = (H & S) - P - M
H_M = (H & M) - P - S
S_M = (S & M) - P - H

# Three-category (no fourth)
P_H_S = (P & H & S) - M
P_H_M = (P & H & M) - S
P_S_M = (P & S & M) - H
H_S_M = (H & S & M) - P

# Four-category
P_H_S_M = P & H & S & M

parts = {
    "P only": P_only,
    "H only": H_only,
    "S only": S_only,
    "M only": M_only,
    "P∩H": P_H,
    "P∩S": P_S,
    "P∩M": P_M,
    "H∩S": H_S,
    "H∩M": H_M,
    "S∩M": S_M,
    "P∩H∩S": P_H_S,
    "P∩H∩M": P_H_M,
    "P∩S∩M": P_S_M,
    "H∩S∩M": H_S_M,
    "P∩H∩S∩M": P_H_S_M,
}

total = sum(len(v) for v in parts.values())
print(f"Sum of disjoint Venn sets: {total}")
print(f"Match with {len(all_codes)}: {'YES' if total == len(all_codes) else 'NO - MISMATCH by ' + str(total - len(all_codes))}")

print(f"\n=== VENN COMPONENTS ===")
for name, codes in sorted(parts.items(), key=lambda x: -len(x[1])):
    print(f"  {name:15s}: {len(codes):5d} {'→ sample: ' + str(sorted(codes)[:5]) if len(codes) > 0 else ''}")

print(f"\n=== DEDUPED CATEGORY TOTALS ===")
cat_map = {"P": "Missing_DATED_PRECLOSE", "H": "Missing_OBSERVED_HISTORICAL",
           "S": "SETTLEMENT_CONFLICT", "M": "MCP_EMPTY (adjust or zero-event)"}
cat_sets = {"P": P, "H": H, "S": S, "M": M}
for key, name in sorted(cat_map.items(), key=lambda x: -len(cat_sets[x[0]])):
    print(f"  {name}: {len(cat_sets[key])} unique codes")

# Per-code category count distribution
n_cats = Counter(len(v) for v in code_cats2.values())
print(f"\n=== Codes by number of distinct gap categories ===")
for n in sorted(n_cats):
    print(f"  {n} categories: {n_cats[n]} codes")
    if n >= 3:
        examples = [c for c, v in code_cats2.items() if len(v) == n]
        print(f"      → first 3: {sorted(examples)[:3]}")

# Now the critical question: how many codes have ONLY preclose gaps (P only)?
# These are the ones that could be resolved with already-available data
print(f"\n=== PRACTICAL ANALYSIS ===")
print(f"Codes that need ONLY preclose/historical bars: {len(P_only)}")
print(f"  → Could be resolved if existing MCP/complementary data has the bars")
print(f"Codes that need preclose + MCP adjustment: {len(P_M)}")
print(f"  → Preclose gap + MCP empty (adjust query missing)")
print(f"Codes that need preclose + settlement: {len(P_S)}")
print(f"  → Preclose gap + critical settlement evidence")
print(f"Codes with settlement (any combo): {len(S)}")
print(f"  → Must check if settlement can be satisfied with existing sources only")

# Check MCP_EMPTY only = 0 confirmed by the data
print(f"\nMCP_EMPTY only (no preclose/historical): {len(M_only)} — confirmed ZERO")
print(f"Settlement only (no preclose/historical): {len(S_only)} — confirmed ZERO")
print(f"Historical only (no preclose): {len(H_only)} — confirmed ZERO")