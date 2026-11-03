"""Registered raw-price inference admission. No trading or effect certification."""
import hashlib
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .production_anomalies import market_scope_report, audit_rows, action_rows, combine_reports, require_report

FIELDS=('open','high','low','close')

def evaluate(rows, stocks, sessions):
    frame=pd.DataFrame(rows)
    keys=['source','instrument','date']
    if frame.duplicated(keys).any():raise ValueError('DUPLICATE_SOURCE_KEY')
    indexed=frame.set_index(keys)
    failures=[];compared=0;diagnostics=[]
    for day in sessions:
        for code in stocks:
            sources=['SINA','BAOSTOCK']+(['TENCENT'] if day==sessions[-1] else [])
            values=[]
            for source in sources:
                key=(source,code,day)
                if key not in indexed.index:
                    failures.append({'date':day,'instrument':code,'source':source,'reason':'MISSING'});continue
                row=indexed.loc[key]
                prices=row[list(FIELDS)].to_numpy(dtype=float)
                if not np.isfinite(prices).all() or (prices<=0).any():
                    failures.append({'date':day,'instrument':code,'source':source,'reason':'INVALID_PRICE'});continue
                if not prices[2]<=min(prices[0],prices[3])<=max(prices[0],prices[3])<=prices[1]:
                    failures.append({'date':day,'instrument':code,'source':source,'reason':'INVALID_OHLC'});continue
                values.append(prices)
            if len(values)==len(sources):
                spreads=np.ptp(values,axis=0);compared+=len(FIELDS)
                for field,spread in zip(FIELDS,spreads):
                    if spread>.011:failures.append({'date':day,'instrument':code,'field':field,'spread':float(spread),'reason':'PRICE_CONFLICT'})
            # Volume/amount are not model inputs; never average conflicting observations.
            for field in ('volume','amount'):
                present=[float(indexed.loc[(s,code,day),field]) for s in sources if (s,code,day) in indexed.index]
                if len(present)==len(sources) and np.isfinite(present).all():
                    diagnostics.append({'date':day,'instrument':code,'field':field,'spread':max(present)-min(present)})
    return {'status':'PASS' if not failures else 'BLOCKED','price_tolerance_cny':.011,
            'compared_price_cells':compared,'failures':failures,'volume_amount_diagnostics':diagnostics,
            'history_upstreams':['SINA','BAOSTOCK'],'latest_upstreams':['SINA','BAOSTOCK','TENCENT'],
            'admitted_model_fields':['raw_close'],'trading_authorized':False}

def validate_job(job, service):
    from .online_shadow import digest,stamp,now
    contract=service.get('source_admission',job['source_admission_id'])
    if contract['gate_code_sha256']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():raise ValueError('GATE_CODE_DRIFT')
    if digest(job)!=contract['job_sha256']:raise ValueError('ADMISSION_JOB_DRIFT')
    captured={}
    for path,expected in contract['file_sha256'].items():
        raw=Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('SOURCE_BYTES_CHANGED: '+path)
        captured[path]=raw
    observations=json.loads(captured[job['observations']])
    report=evaluate(observations['rows'],contract['stocks'],contract['sessions'])
    if report['status']!='PASS':raise ValueError('CROSS_SOURCE_BLOCKED')
    current=stamp(now());age=(current-stamp(contract['collected_at'])).total_seconds()
    if age<0 or age>contract['max_age_seconds']:raise ValueError('SOURCE_CAPTURE_EXPIRED')
    calendar=json.loads(captured[contract['calendar_path']])['sessions']
    local=current.tz_convert('Asia/Shanghai')
    eligible=[d for d in calendar if d<str(local.date()) or (d==str(local.date()) and local.strftime('%H:%M')>='15:30')]
    if not eligible or max(eligible)!=contract['sessions'][-1]:raise ValueError('LATEST_SESSION_MISSING')
    panel=pd.read_parquet(io.BytesIO(captured[job['close_parquet']]))
    if list(panel.columns)!=contract['stocks'] or list(panel.index.strftime('%Y-%m-%d'))!=contract['sessions']:raise ValueError('PANEL_SCOPE_DRIFT')
    observed=pd.DataFrame(observations['rows']);sina=observed[observed.source=='SINA'].pivot(index='date',columns='instrument',values='close')
    expected=sina.reindex(index=contract['sessions'],columns=contract['stocks']).to_numpy(dtype=float)
    if not np.array_equal(panel.to_numpy(),expected):raise ValueError('PANEL_OBSERVATION_MISMATCH')
    day=contract['sessions'][-1];grid=[(day,c) for c in contract['stocks']]
    source=job['observations'];source_sha=hashlib.sha256(captured[source]).hexdigest()
    checks=[market_scope_report(observations.get('state_observations',[]),grid,source=source,source_sha256=source_sha)]
    events=observations.get('corporate_actions',[])
    if events:checks.append(audit_rows(action_rows(events),kind='corporate_action',source=source,source_sha256=source_sha,start=day,end=day))
    # This registered raw-close feed has no accepted all-event coverage contract.
    # A caller-provided PASS/coverage flag cannot upgrade it to production.
    checks.append(audit_rows([dict(date=day,instrument=c,coverage_complete=False) for c in contract['stocks']],
        kind='coverage',source=source,source_sha256=source_sha,start=day,end=day))
    report['production_anomalies']=combine_reports(checks)
    require_report(report['production_anomalies'])
    return panel,report
