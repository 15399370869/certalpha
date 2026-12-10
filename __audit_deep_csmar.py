# -*- coding: utf-8 -*-
"""Deep CSMAR 2026 audit: what dates/data exist, and what does MCP action response provide?"""
import json
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq

csmar_2026 = Path(r'D:\Quantity Finance\ai挖掘因子\certalpha\data_csmar\CD_Dividend\2026_p000.parquet')
pf = pq.ParquetFile(csmar_2026)
table = pf.read()

print(f"=== CSMAR 2026 CD_Dividend Overview ===")
print(f"Total rows: {len(table)}")
print(f"Columns: {table.column_names}")

# Check unique years
import pyarrow.compute as pc
years = table.column('Finyear').to_pylist()
unique_years = sorted(set(y for y in years if y is not None))
print(f"Unique Finyear values: {unique_years}")

# Check date range for Exdistdt
exd = table.column('Exdistdt').to_pylist()
valid_exd = [d for d in exd if d is not None]
if valid_exd:
    print(f"Exdistdt range: {min(valid_exd)} to {max(valid_exd)}")
    print(f"Exdistdt count (non-null): {len(valid_exd)}")

# Check how many rows have Finyear 2026
count_2026 = sum(1 for y in years if y is not None and int(y) == 2026)
print(f"\nRows with Finyear=2026: {count_2026}")

# Count null rates by column
nulls = {}
for col in table.column_names:
    n = table.column(col).null_count
    nulls[col] = (n, len(table), n/len(table)*100)
print(f"\nFull column null analysis:")
for col, (n, total, pct) in sorted(nulls.items(), key=lambda x: -x[1][2]):
    print(f"  {col}: {n}/{total} null ({pct:.1f}%)")

# Non-null Paydt count
paydt = table.column('Paydt').to_pylist()
valid_paydt = [d for d in paydt if d is not None]
if valid_paydt:
    print(f"\nPaydt range: {min(valid_paydt)} to {max(valid_paydt)} ({len(valid_paydt)} non-null)")

# Check what Btperdiv values exist
btpd = table.column('Btperdiv').to_pylist()
btpd_nonnull = [b for b in btpd if b is not None]
if btpd_nonnull:
    print(f"\nBtperdiv (cash) non-null: {len(btpd_nonnull)} rows")
    print(f"  Value range: {min(btpd_nonnull):.4f} to {max(btpd_nonnull):.4f}")
    # Count rows where cash > 0
    pos_cash = sum(1 for b in btpd_nonnull if b > 0)
    print(f"  Btperdiv > 0: {pos_cash}")

# Check dividend_announcement_date and other potential cash fields
if 'Annocont' in table.column_names:
    annocont = table.column('Annocont').to_pylist()
    nonnull_annocont = sum(1 for a in annocont if a is not None)
    print(f"\nAnnocont non-null: {nonnull_annocont}")

if 'DistributionBaseShares' in table.column_names:
    dbs = table.column('DistributionBaseShares').to_pylist()
    nonnull_dbs = sum(1 for d in dbs if d is not None)
    print(f"DistributionBaseShares non-null: {nonnull_dbs}")

# Now: what does settle_action check?
# It calls settle_action() which checks:
# 1. cash = get('dividCashPsBeforeTax') - from MCP, or from CSMAR Annocont/Btperdiv
# 2. bonus = get('dividStocksPs') - from MCP or CSMAR Perspt
# 3. reserve = get('dividReserveToStockPs') - from MCP or CSMAR Pertran
# So for settle_action to work, it needs EITHER MCP action response OR all 3 CSMAR fields

# Check if cash_available even when Perspt/Pertran null
# The settlement may have accept rules for partial data
print(f"\n=== Is there a stock where Btperdiv exists but Perspt and Pertran are both null? ===")
count_cash_only = 0
import pyarrow as pa
for i in range(len(table)):
    btpd_val = table.column('Btperdiv')[i].as_py()
    perspt_val = table.column('Perspt')[i].as_py()
    pertran_val = table.column('Pertran')[i].as_py()
    if btpd_val is not None and btpd_val > 0 and (perspt_val is None or perspt_val == 0) and (pertran_val is None or pertran_val == 0):
        count_cash_only += 1
        if count_cash_only <= 3:
            stkcd = table.column('Stkcd')[i].as_py()
            exdd = table.column('Exdistdt')[i].as_py()
            print(f"  Stkcd={stkcd}, Exdistdt={exdd}, Btperdiv={btpd_val}, Perspt={perspt_val}, Pertran={pertran_val}")

print(f"Total cash-only rows (no stock/split): {count_cash_only}")

# Check how many in 2026 have both Btperdiv != None AND Exdistdt != None  
count_complete_cash = 0
for i in range(len(table)):
    btpd_val = table.column('Btperdiv')[i].as_py()
    exdd_val = table.column('Exdistdt')[i].as_py()
    if btpd_val is not None and exdd_val is not None:
        count_complete_cash += 1
print(f"\nRows with Btperdiv + Exdistdt both non-null: {count_complete_cash}")

# Key: what reason_counts does csmar_settlement.json report and does it distinguish cash-only records?
csmar_path = Path(r'D:\Quantity Finance\ai挖掘因子\certalpha\certalpha_runs\factor_forward_accounts_20261103_v1\campaign_455_forward_from_20261120\state_admissions\2026-11-20\attempt_1795161997493314000\fallback_readiness\csmar_settlement.json')
with open(csmar_path, encoding='utf-8') as f:
    csmar_settle = json.load(f)

print(f"\n=== CSMAR Settlement reason_counts ===")
rc = csmar_settle.get('reason_counts', {})
for reason, count in sorted(rc.items(), key=lambda x: -x[1]):
    print(f"  {reason}: {count}")

# Check what fields MCP returns via the action_observation function
# Looking at the runtime code for settle_action
print(f"\n=== Settle action field mapping (deduced from code) ===")
# settle_action() expects:
#   csmar: {'dividStocksPs': ..., 'dividReserveToStockPs': ..., 'dividCashPsBeforeTax': ...} 
#   mcp: {'dividStocksPs': ..., 'dividReserveToStockPs': ..., 'dividCashPsBeforeTax': ...}
# If both exist and cash diff >3% → ACTION_CASH_INVALID
# If any is None → ACTION_ENTITLEMENT_MISSING

# So the question is: does MCP action response contain these 3 fields?
# Let's check the MCP action_response structure

# Read the MCP action handler code to understand response format  
# Instead, let's check if the action_evidence exists
print(f"\n=== Checking action_evidence config ===")
# Look for action_evidence in runtime
runtime_code = Path(r'D:\Quantity Finance\ai挖掘因子\certalpha\certalpha_runs\factor_forward_accounts_20261103_v1\runtime_455_forward_v1\certalpha')
for f in sorted(runtime_code.rglob('action_evidence*')):
    print(f"  {f.relative_to(runtime_code)} ({f.stat().st_size} bytes)")
for f in sorted(runtime_code.rglob('*settle*')):
    print(f"  {f.relative_to(runtime_code)} ({f.stat().st_size} bytes)")
for f in sorted(runtime_code.rglob('*action*'))[:10]:
    print(f"  {f.relative_to(runtime_code)} ({f.stat().st_size} bytes)")