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
        # 同一除权日可有年度+中期两笔已实施现金分红；送转基准一致时现金相加，
        # 基准不一致或存在未实施/缺现金记录时仍要求人工调和。
        legs=['Perspt','Pertran']
        bad=[]; merged=0
        for (code, ex_date), group in unique.groupby(['code','ex_date'], sort=True):
            if len(group) < 2:
                continue
            keys={tuple(0.0 if pd.isna(r[f]) else float(r[f]) for f in legs)
                  for _, r in group.iterrows()}
            has_cash=(group['Atperdiv'].notna() | group['Btperdiv'].notna()).all()
            # A different Rank alone does not establish a second cash entitlement
            # for the same fiscal period and distribution type.
            same_period = (not {'Finyear','Disye'} <= set(group.columns)
                           or group[['Finyear','Disye']].isna().any().any()
                           or group.duplicated(['Finyear','Disye']).any())
            if len(keys) != 1 or not has_cash or same_period:
                bad.append(f'{code}@{pd.Timestamp(ex_date).date()}')
            else:
                merged += 1
        if bad:
            raise ValueError('multiple same-day distributions require explicit entitlement-basis reconciliation: '
                             + ', '.join(bad[:5]))
    else:
        merged = 0
    missing={f:int(unique[f].isna().sum()) for f in ('Perspt','Pertran','Atperdiv','Btperdiv')}
    cash_missing = unique['Atperdiv'].isna() & unique['Btperdiv'].isna()
    share_legs = ((pd.to_numeric(unique['Perspt'],errors='coerce').fillna(0)>0)
                  | (pd.to_numeric(unique['Pertran'],errors='coerce').fillna(0)>0))
    share_only = cash_missing & share_legs
    if (cash_missing & ~share_legs).any():
        raise ValueError('unknown cash entitlement; missing is not zero')
    if share_only.any():
        # 纯送转事件没有现金腿，缺失即零；其余缺失仍拒绝。
        unique.loc[share_only,'Atperdiv']=0.0
        unique.loc[share_only,'Btperdiv']=0.0
    for f in ('Perspt','Pertran','Atperdiv','Btperdiv'):
        v=pd.to_numeric(unique[f],errors='coerce')
        if (v.lt(0) | v.isin([float('inf'),float('-inf')]) | (unique[f].notna() & v.isna())).any():
            raise ValueError('invalid entitlement: '+f)
    return unique,{'exact_duplicate_rows_removed':len(frame)-len(unique),'missing_fields':missing,
        'missing_share_legs_assumed_zero_for_diagnostic_only':missing['Perspt']+missing['Pertran'],
        'missing_cash_assumed_zero_share_only':int(share_only.sum()),
        'same_day_cash_groups_merged':merged,'strict_settlement_ready':False}
