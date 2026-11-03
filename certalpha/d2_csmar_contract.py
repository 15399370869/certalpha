"""Reproduce the D2 training fields directly, without calibrating another vendor.

Lifecycle evidence explains missing rows; it does not create market observations
or certify historic publication times. Unknowns remain nullable.
"""
import numpy as np
import pandas as pd

A_MARKETS={1,4,16,32,64}

def training_fields(rows, dates, stocks):
    rows=rows.copy()
    rows['date']=pd.to_datetime(rows['Trddt'])
    rows['instrument']=rows['Stkcd'].astype(str).str.zfill(6)
    if rows.duplicated(['date','instrument']).any():raise ValueError('duplicate CSMAR day/security')
    def wide(name):
        return rows.pivot(index='date',columns='instrument',values=name).reindex(index=dates,columns=stocks).apply(pd.to_numeric,errors='coerce')
    close=wide('Adjprcwd');raw_close=wide('Clsprc')
    market=wide('Markettype');market_ok=market.isin(A_MARKETS)
    factor=close/raw_close.where(raw_close>0)
    raw={'close':close,'open':wide('Opnprc')*factor,'high':wide('Hiprc')*factor,
         'low':wide('Loprc')*factor,'volume':wide('Dnshrtrd'),'amount':wide('Dnvaltrd')}
    raw={k:v.where(market_ok) for k,v in raw.items()}
    eligible=market_ok & np.isfinite(raw['close']) & raw['close'].gt(0)
    return raw,eligible,market,factor

def lifecycle_rows(dates, stocks, basic, daily_state, observed, csmar_eligible, csmar_end):
    if basic.duplicated('code').any():raise ValueError('duplicate security master')
    basic=basic.set_index('code');state={}
    for r in daily_state.to_dict('records'):
        key=(str(r['date']),str(r['security_id'])[:6])
        if key in state:raise ValueError('duplicate daily state')
        state[key]=r
    result=[]
    for date in dates:
        day=str(pd.Timestamp(date).date())
        for code in stocks:
            key=('sh.' if code.startswith('6') else 'bj.' if code.startswith(('4','8','9')) else 'sz.')+code
            row=basic.loc[key] if key in basic.index else None
            ipo=pd.to_datetime(row.get('ipoDate'),errors='coerce') if row is not None else pd.NaT
            end=pd.to_datetime(row.get('outDate'),errors='coerce') if row is not None else pd.NaT
            eligible=None;reason='UNKNOWN_LIFECYCLE';source='NONE'
            if date<=csmar_end:
                eligible=bool(csmar_eligible.at[date,code]);reason='CSMAR_DAILY_MARKETTYPE_AND_PRICE';source='CSMAR/TRD_Dalyr'
            elif row is not None and pd.notna(ipo):
                source='Baostock stock_basic + daily state + captured quote; current vintage'
                if date<ipo:eligible=False;reason='BEFORE_IPO'
                elif pd.notna(end) and date>=end:eligible=False;reason='DELISTED'
                elif str(row.get('status'))=='0' and pd.isna(end):reason='INACTIVE_WITHOUT_EFFECTIVE_DATE'
                elif str(row.get('type'))!='1':reason='UNKNOWN_SECURITY_TYPE'
                elif state.get((day,code),{}).get('is_suspended') is True:
                    eligible=False;reason='REPORTED_FULL_DAY_SUSPENSION'
                elif state.get((day,code),{}).get('is_suspended') is False and bool(observed.at[date,code]):
                    eligible=True;reason='LISTED_TRADING_QUOTE_PRESENT'
                else:reason='UNEXPLAINED_MISSING_QUOTE_OR_STATE'
            result.append(dict(date=day,instrument=code,eligible=eligible,reason=reason,source=source,
                               ipo_date=None if pd.isna(ipo) else str(ipo.date()),
                               delist_date=None if pd.isna(end) else str(end.date()),
                               historical_publication_authenticated=False))
    return pd.DataFrame(result)

def compare_adjustment(overlap, events):
    """Test an external multiplier against official CSMAR values, never approve by fitting one point."""
    if events.empty:return {'status':'MISSING_ADJUSTMENT_EVENTS'}
    events=events.copy();events['dividOperateDate']=pd.to_datetime(events['dividOperateDate'])
    if events.dividOperateDate.duplicated().any():raise ValueError('duplicate adjustment event')
    right=events.sort_values('dividOperateDate')
    joined=pd.merge_asof(overlap.sort_values('date'),right,left_on='date',right_on='dividOperateDate',direction='backward')
    results={}
    for field in ('backAdjustFactor','foreAdjustFactor'):
        f=pd.to_numeric(joined[field],errors='coerce')
        official=pd.to_numeric(joined.Adjprcwd,errors='coerce')
        candidate=pd.to_numeric(joined.Clsprc,errors='coerce')*f
        valid=np.isfinite(official)&np.isfinite(candidate)&candidate.gt(0)&official.gt(0)
        if not valid.any():results[field]={'status':'NO_OVERLAP'};continue
        anchor=float((official/candidate)[valid].iloc[0]);pred=candidate*anchor
        errors=(pred-official).abs()[valid]
        results[field]=dict(status='DIAGNOSTIC_ONLY',rows=int(valid.sum()),scalar=anchor,
            mismatches_at_1e_8=int((errors>1e-8).sum()),max_abs_error=float(errors.max()),
            max_relative_error=float((errors/official[valid]).max()))
    return results
