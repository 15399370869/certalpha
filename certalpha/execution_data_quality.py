"""Recompute scoped panel checks; caller-provided PASS flags are never trusted."""
import hashlib
import numpy as np
import pandas as pd
from .production_anomalies import audit_rows

STATUS_FIELDS = ('universe_member', 'is_listed', 'is_delisted', 'is_suspended', 'is_st')

def inspect_execution_panel(panel):
    problems=[]
    if not isinstance(panel.columns,pd.MultiIndex) or panel.columns.nlevels!=2:
        raise ValueError('execution panel needs field/code axes')
    if panel.empty or panel.index.has_duplicates or panel.columns.has_duplicates or not panel.index.is_monotonic_increasing:
        raise ValueError('empty, duplicate or unordered execution axes')
    if not isinstance(panel.index,pd.DatetimeIndex) or panel.index.hasnans or not panel.index.equals(panel.index.normalize()):
        raise ValueError('execution dates must be valid timestamps')
    # Validate the supplied cells. Repeated field selection otherwise deep-copies
    # unrelated PIT metadata thousands of times for the same history replay.
    panel=panel.copy(deep=False)
    panel.attrs.clear()
    fields=set(panel.columns.get_level_values(0))
    if set(STATUS_FIELDS)-fields:raise ValueError('missing execution status fields')
    codes=panel['universe_member'].columns
    membership=panel['universe_member']
    def add(reason,mask):
        count=int(mask.to_numpy().sum())
        if count:
            locations=np.argwhere(mask.to_numpy())[:10]
            problems.append({'reason':reason,'count':count,'examples':[{'date':str(panel.index[i].date()),'code':str(codes[j])} for i,j in locations]})
    # Every requested cell needs known membership; nonmembers need no trading fields.
    known=membership.isin([True,False,0,1]) & membership.notna()
    add('unknown_membership',~known)
    eligible=membership.eq(True) & known
    for name in STATUS_FIELDS[1:]:
        frame=panel[name]
        if not frame.columns.equals(codes):raise ValueError('status code axes mismatch')
        add('unknown_'+name,eligible & ~(frame.isin([True,False,0,1]) & frame.notna()))
    add('contradictory_listing',eligible & panel['is_listed'].eq(True) & panel['is_delisted'].eq(True))
    active=eligible & panel['is_listed'].eq(True) & panel['is_delisted'].eq(False) & panel['is_suspended'].eq(False)
    checked=[];numeric={}
    for name in ('open','high','low','close','adjustment_factor'):
        if name not in fields:raise ValueError('missing execution field: '+name)
        frame=panel[name]
        if not frame.columns.equals(codes):raise ValueError('price code axes mismatch')
        values=frame.apply(pd.to_numeric,errors='coerce')
        numeric[name]=values
        add('invalid_'+name,active & (~np.isfinite(values) | values.le(0)))
        checked.append(name)
    scale=np.maximum.reduce([numeric[k].abs().to_numpy() for k in ('open','high','low','close')])
    tolerance=8*np.finfo(np.float64).eps*scale
    add('invalid_ohlc_range',active & (
        (numeric['open']-numeric['high']).gt(tolerance) | (numeric['close']-numeric['high']).gt(tolerance) |
        (numeric['low']-numeric['open']).gt(tolerance) | (numeric['low']-numeric['close']).gt(tolerance) |
        (numeric['low']-numeric['high']).gt(tolerance)))
    for name in ('volume','amount'):
        if name not in fields:raise ValueError('missing execution field: '+name)
        values=panel[name].reindex(columns=codes).apply(pd.to_numeric,errors='coerce')
        add('invalid_'+name,active & (~np.isfinite(values) | values.lt(0)))
        checked.append(name)
    h=hashlib.sha256()
    h.update(repr(panel.columns.tolist()).encode())
    h.update(pd.util.hash_pandas_object(panel,index=True).values.tobytes())
    rows=[]
    flags={field:panel[field].to_numpy(copy=False) for field in
           ('limit_status_known','is_limit_up','is_limit_down','is_one_price_limit_up','is_one_price_limit_down')
           if field in fields}
    for i,j in np.argwhere(active.to_numpy()):
        row={'date':str(panel.index[i].date()),'instrument':str(codes[j])}
        for field,values in flags.items():
            value=values[i,j]
            row[field]=bool(value) if isinstance(value,(bool,np.bool_)) else value
        # One-price flags plus explicit known status preserve the existing panel contract.
        if 'is_limit_up' not in row:row['is_limit_up']=row.get('is_one_price_limit_up')
        if 'is_limit_down' not in row:row['is_limit_down']=row.get('is_one_price_limit_down')
        rows.append(row)
    if rows:
        anomalies=audit_rows(rows,kind='market_state',source='execution_panel/content',source_sha256=h.hexdigest(),
            start=str(panel.index[0].date()),end=str(panel.index[-1].date()))
    else:
        # Known non-members are handled by the existing membership checks above.
        anomalies=audit_rows([dict(date=str(panel.index[0].date()),instrument='SCOPE',coverage_complete=True)],
            kind='coverage',source='execution_panel/content',source_sha256=h.hexdigest(),start=str(panel.index[0].date()),end=str(panel.index[-1].date()))
    if anomalies['anomalies']:
        problems.append({'reason':'production_anomalies','count':len(anomalies['anomalies']),'examples':anomalies['anomalies'][:10]})
    return {'schema':'execution-data-quality/v1','status':'BLOCKED' if problems else 'OBSERVED_CELLS_PASS',
        'rows':len(panel),'stocks':len(codes),'expected_member_cells':int(eligible.to_numpy().sum()),
        'panel_sha256':h.hexdigest(),'problems':problems,'checked_numeric_fields':checked,'production_anomalies':anomalies,
        'ohlc_roundoff_tolerance':'8 * float64 epsilon * max absolute OHLC; no economic price tolerance',
        'full_market_coverage_proven':False,'historical_publication_proven':False,
        'boundary':'Checks supplied cells only; independent universe/calendar coverage and source availability remain required.'}

def require_execution_panel(panel):
    report=inspect_execution_panel(panel)
    if report['problems']:raise ValueError('execution data quality blocked: '+', '.join(p['reason'] for p in report['problems']))
    return report
