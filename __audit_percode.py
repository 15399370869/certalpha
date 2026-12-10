# -*- coding: utf-8 -*-
"""Per-code directory check: find where code-specific data lives."""
import json
from pathlib import Path

base = Path(r'D:\Quantity Finance\ai挖掘因子\certalpha\certalpha_runs\factor_forward_accounts_20261103_v1\campaign_455_forward_from_20261120')
day = '2026-11-20'
gap_dir = base / 'mcp_assembled' / day / 'attempt_1795164637046028100'

# Find per-code directories — they may use the 6-digit code directly
print("=== First-level entries in gap dir ===")
for p in sorted(gap_dir.iterdir()):
    sz = p.stat().st_size if p.is_file() else len(list(p.iterdir()))
    print(f"  {p.name} ({'dir' if p.is_dir() else 'file'}, {sz})")

# Check the 000001 directory if it exists directly
code_dir = gap_dir / '000001'
if code_dir.exists():
    print(f"\n=== 000001 directory contents ===")
    for f in sorted(code_dir.iterdir()):
        print(f"  {f.name} ({f.stat().st_size} bytes)")
        if f.name == 'field_provenance.json':
            with open(f, encoding='utf-8') as fh:
                fp = json.load(fh)
            print(f"    issues: {fp.get('issues')}")
            print(f"    reference_complements: {fp.get('reference_complements')}")

# Maybe the per-code data is in another location
# Check if history or other dirs exist
hist_dir = base / 'mcp_required' / day / 'history'
if hist_dir.exists():
    print(f"\n=== History dir sample ({len(list(hist_dir.iterdir()))} entries) ===")
    if '000001' in [d.name for d in hist_dir.iterdir()]:
        print(f"  000001 exists in history")
        for f in sorted((hist_dir / '000001').iterdir()):
            print(f"    {f.name} ({f.stat().st_size} bytes)")

# Actually, the per-code processing results are likely stored in the attempt directory
# under code-based filenames or in subdirectories. Check the assembled path.
# What are the files in the assembled dir?
assembled_dir = base / 'state_admissions' / day / 'attempt_1795161997493314000' / 'assembled'
if assembled_dir.exists() and assembled_dir.is_dir():
    print(f"\n=== Assembled dir ===")
    for f in sorted(assembled_dir.iterdir())[:20]:
        print(f"  {f.name} ({f.stat().st_size} bytes)")

# Check state_admissions fallback for per-code details
fb_dir = base / 'state_admissions' / day / 'attempt_1795161997493314000' / 'fallback_readiness'
if fb_dir.exists():
    print(f"\n=== Fallback readiness dir ===")
    for f in sorted(fb_dir.iterdir()):
        print(f"  {f.name} ({f.stat().st_size} bytes)")
        if f.suffix == '.json' and f.stat().st_size < 10000:
            with open(f, encoding='utf-8') as fh:
                print(f"    {json.dumps(json.load(fh), ensure_ascii=False)[:500]}")

# Check the stocks.json first entry for ready condition clues
with open(gap_dir / 'stocks.json', encoding='utf-8') as f:
    stocks = json.load(f)

# Show EVERY field of the first stock  
print(f"\n=== First 2 stocks full record ===")
for s in stocks[:2]:
    print(json.dumps(s, indent=2, ensure_ascii=False))

# Show the last stock (should be code 300xxx or 688xxx)
print(f"\n=== Last 2 stocks full record ===")
for s in stocks[-2:]:
    print(json.dumps(s, indent=2, ensure_ascii=False))

# Show summary of ready status
ready_count = sum(1 for s in stocks if s.get('ready'))
print(f"\nReady count: {ready_count} / {len(stocks)}")

# How many have combined_rows >= 270?
ok_bars = sum(1 for s in stocks if s.get('combined_rows', 0) >= 270)
print(f"Stocks with >=270 combined rows: {ok_bars}")

# How many have combined_rows == 0?
zero_bars = sum(1 for s in stocks if s.get('combined_rows', 0) == 0)
print(f"Stocks with 0 combined rows: {zero_bars}")

# For the 4556 stocks that have jobs but are otherwise OK:
# what's the distribution of combined_rows?
from collections import Counter
row_counts = Counter()
has_issues = set()
for s in stocks:
    row_counts[s.get('combined_rows', 0)] += 1
    if s.get('issues'):
        has_issues.add(s['code'])

print(f"\nCombined rows distribution:")
for r in sorted(row_counts):
    print(f"  {r} rows: {row_counts[r]} stocks")

# Check what combined_rows the issue-free stocks have
issue_free_row_counts = Counter()
for s in stocks:
    if not s.get('issues'):
        issue_free_row_counts[s.get('combined_rows', 0)] += 1

print(f"\nIssue-free stocks row distribution:")
for r in sorted(issue_free_row_counts):
    print(f"  {r} rows: {issue_free_row_counts[r]} stocks")