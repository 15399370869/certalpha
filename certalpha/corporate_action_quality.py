"""Duplicate-safe supplier events for the legacy diagnostic adapter."""
import pandas as pd

def prepare_diagnostic_events(frame):
    from .csmar_settlement import _identity
    from .special_action_guard import special_action_reason
    for row in frame.to_dict('records'):
        row.setdefault('Stkcd', row.get('code'))
        reason = special_action_reason(_identity(row), row)
        if reason:
            raise ValueError('nonstandard corporate action requires dedicated settlement: ' + reason)
    fields=['code','ex_date','Finyear','Disye','Rank']
    present=[f for f in fields if f in frame.columns]
    # Exact observations do not represent additional entitlements.
    unique=frame.drop_duplicates().copy()
    if unique.duplicated(present,keep=False).any():
        raise ValueError('conflicting corporate action versions; reconcile source event identity before aggregation')
    if unique.duplicated(['code','ex_date'],keep=False).any():
        raise ValueError('multiple same-day distributions require explicit entitlement-basis reconciliation')
    missing={f:int(unique[f].isna().sum()) for f in ('Perspt','Pertran','Atperdiv','Btperdiv')}
    if (unique['Atperdiv'].isna() & unique['Btperdiv'].isna()).any():
        raise ValueError('unknown cash entitlement; missing is not zero')
    for f in ('Perspt','Pertran','Atperdiv','Btperdiv'):
        v=pd.to_numeric(unique[f],errors='coerce')
        if (v.lt(0) | v.isin([float('inf'),float('-inf')]) | (unique[f].notna() & v.isna())).any():
            raise ValueError('invalid entitlement: '+f)
    return unique,{'exact_duplicate_rows_removed':len(frame)-len(unique),'missing_fields':missing,
        'missing_share_legs_assumed_zero_for_diagnostic_only':missing['Perspt']+missing['Pertran'],
        'strict_settlement_ready':False}
