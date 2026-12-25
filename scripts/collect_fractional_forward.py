"""Append-only observation collector outside the frozen research code inventory."""
import argparse,json,hashlib,math
from datetime import datetime,timezone,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import requests
from certalpha.daily_sim_campaign import verified,save_new,sha,capture_now
from certalpha.csmar_loader import CSMAR_DIR
from certalpha.evaluation_protocol import content_hash

ROOT=Path(__file__).resolve().parents[1]
CAMPAIGN=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030/fractional_simulation_v1'
FORWARD=CAMPAIGN/'forward'
OPS=FORWARD/'collection'
METHOD='method_v2.json'
CAL_URLS={
 'sse':'https://www.sse.com.cn/disclosure/announcement/general/c/c_20251222_10802507.shtml',
 'szse':'https://investor.szse.cn/disclosure/notice/general/t20251222_618087.html'}

def eligibility(now,latest,first,sessions):
    day=now.astimezone(ZoneInfo('Asia/Shanghai')).date().isoformat()
    if day<first:return 'BEFORE_REGISTERED_START'
    if day not in sessions:return 'CLOSED_OR_UNVERIFIED_SESSION'
    if now.astimezone(ZoneInfo('Asia/Shanghai')).strftime('%H:%M')<'15:30':return 'WAITING_FOR_AFTER_CLOSE'
    if latest!=day:return 'STALE_MARKET_DATA'
    return 'ELIGIBLE_FOR_INPUT_VALIDATION'

def snapshot(path):
    path=Path(path);data=path.read_bytes();digest=hashlib.sha256(data).hexdigest()
    finished=datetime.now(timezone.utc).isoformat()
    target=OPS/'sources'/(digest+path.suffix);target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        with target.open('xb') as f:f.write(data)
    elif sha(target)!=digest:raise ValueError('snapshot changed')
    receipt=OPS/'arrivals'/(digest+'.json')
    if not receipt.exists():save_new(receipt,{'schema':'certalpha.actual-source-arrival/v1',
        'observed_at_utc':finished,'source_sha256':digest,'snapshot':str(target.resolve()),
        'original_path':str(path.resolve()),'source_mtime_used_as_arrival':False,'backdated':False})
    return {'path':str(path.resolve()),'sha256':digest,'snapshot':str(target.resolve()),
            'first_observed_at_utc':verified(receipt)['observed_at_utc'],'checked_at_utc':finished}

def labels_after_window(panel,target,c,calendar):
    observed=snapshot(target);count=0
    sessions=calendar['sessions'];index=pd.DatetimeIndex(panel.index)
    for signal_path in sorted((FORWARD/'signals').glob('*.json')):
        signal=verified(signal_path)
        if signal['contract_sha256']!=c['sha256']:raise ValueError('mixed signal contracts')
        pos=sessions.index(signal['signal_date']);endpos=pos+c['forward']['label_horizon_sessions']
        if endpos>=len(sessions):continue
        end=sessions[endpos];entry=sessions[pos+1]
        if pd.Timestamp(end) not in index or pd.Timestamp(entry) not in index:continue
        oldsource=Path(signal['source_snapshot'])
        if sha(oldsource)!=signal['source_sha256']:raise ValueError('original input snapshot changed')
        for ident,values in signal['scores'].items():
            for code in values:
                sample=f'{ident}|{signal["signal_date"]}|{code}'
                dest=FORWARD/'label_receipts'/(hashlib.sha256(sample.encode()).hexdigest()+'.json')
                if dest.exists():continue
                first=panel.at[pd.Timestamp(entry),('open',code)];last=panel.at[pd.Timestamp(end),('close',code)]
                value=float(last/first-1) if pd.notna(first) and first>0 and pd.notna(last) and math.isfinite(float(first)) and math.isfinite(float(last)) else None
                finished=datetime.now(timezone.utc).isoformat()
                save_new(dest,{'sample_id':sample,'contract_sha256':c['sha256'],'signal_sha256':signal['sha256'],
                    'interval_end_at':end+'T15:00:00+08:00','computed_at':finished,'available_at':finished,
                    'dependency_available_at':[signal['recorded_at_utc'],observed['first_observed_at_utc']],
                    'source_files_sha256':{str(oldsource):signal['source_sha256'],observed['snapshot']:observed['sha256']},
                    'label':value,'value_status':'valid' if value is not None else 'missing',
                    'calendar_basis':'archived exchange session calendar','backdated':False})
                count+=1
    return count

def initialize():
    if (OPS/METHOD).exists():return verified(OPS/METHOD)
    OPS.mkdir(parents=True,exist_ok=True);evidence={}
    existing=verified(OPS/'calendar_2026.json') if (OPS/'calendar_2026.json').exists() else None
    for market,url in CAL_URLS.items():
        if existing:
            evidence[market]=existing['sources'][market]
            continue
        response=requests.get(url,timeout=25);response.raise_for_status()
        p=OPS/(market+'_2026_calendar.html');p.write_bytes(response.content)
        if b'2026' not in response.content:raise ValueError('calendar year absent')
        evidence[market]={'url':url,'file':str(p.resolve()),'sha256':sha(p),
                          'observed_at_utc':datetime.now(timezone.utc).isoformat()}
    closed=set()
    for start,end in [('2026-01-01','2026-01-03'),('2026-02-15','2026-02-23'),
        ('2026-04-04','2026-04-06'),('2026-05-01','2026-05-05'),('2026-06-19','2026-06-21'),
        ('2026-09-25','2026-09-27'),('2026-10-01','2026-10-07')]:
        closed.update(pd.date_range(start,end).strftime('%Y-%m-%d'))
    sessions=[str(d.date()) for d in pd.date_range('2026-01-01','2026-12-31') if d.weekday()<5 and str(d.date()) not in closed]
    calendar=existing or save_new(OPS/'calendar_2026.json',{'schema':'certalpha.exchange-calendar/v1',
        'sessions':sessions,'coverage_start':'2026-01-01','coverage_end':'2026-12-31',
        'sources':evidence,'basis':'weekday sessions excluding published closures; emergency closures need separate updates',
        'no_2027_dates_inferred':True})
    return save_new(OPS/METHOD,{'schema':'certalpha.forward-collection-method/v2',
        'registered_at_utc':datetime.now(timezone.utc).isoformat(),'research_contract_sha256':sha(FORWARD/'contract.json'),
        'collector_sha256':sha(__file__),'calendar_sha256':sha(OPS/'calendar_2026.json'),
        'calendar_2027':'NOT_YET_ADDED','code_inventory_policy':'frozen certalpha files must match contract; collector is separately versioned',
        'same_day_signal':'verified market session, source dated today, after 15:30, complete PIT membership/market coverage and >=80% valid candidate coverage',
        'source_arrival':'first observed bytes now; past arrival timestamps never inferred',
        'equity_events':'raw implemented/proposal rows retained separately; unknown legs remain unknown; no automatic zero or settlement certification',
        'late_revisions':'archive revisions; retain first signal; never overwrite or backfill a signal',
        'stop':'126 verified sessions fixed by calendar, then 5-session labels and actual receipts; no interim performance evaluation'})

def run(panel_path=None,equity_source=None):
    OPS.mkdir(parents=True,exist_ok=True)
    method=verified(OPS/METHOD);c=verified(FORWARD/'contract.json')
    if method['collector_sha256']!=sha(__file__) or method['research_contract_sha256']!=sha(FORWARD/'contract.json'):
        raise ValueError('registered collector or research contract changed')
    current={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'certalpha').rglob('*.py'))}
    if current!=c['code_files_sha256']:raise ValueError('frozen research code changed')
    calendar=verified(OPS/'calendar_2026.json')
    if sha(OPS/'calendar_2026.json')!=method['calendar_sha256']:raise ValueError('calendar changed')
    for source in calendar['sources'].values():
        if sha(source['file'])!=source['sha256']:raise ValueError('calendar source changed')
    started=datetime.now(timezone.utc);today=started.astimezone(ZoneInfo('Asia/Shanghai')).date().isoformat()
    observations=[];latest=None
    for p in sorted((Path(CSMAR_DIR)/'TRD_Dalyr').glob(today[:4]+'*.parquet')):
        s=snapshot(p);f=pd.read_parquet(s['snapshot'],columns=['Trddt'])
        dates=pd.to_datetime(f.Trddt,errors='coerce');maxdate=str(dates.max().date())
        latest=max(latest or maxdate,maxdate);observations.append({**s,'table':'TRD_Dalyr','market_date_max':maxdate})
    event_sources=[Path(equity_source)] if equity_source else [
        ROOT/'certalpha_runs/csmar_dividend_refresh_20261030/v2/raw_table.parquet',
        *sorted((Path(CSMAR_DIR)/'CD_Dividend').glob(today[:4]+'*.parquet'))]
    events=[]
    for p in event_sources:
        if not p.exists():continue
        s=snapshot(p);f=pd.read_parquet(s['snapshot']);observations.append({**s,'table':'CD_Dividend',
            'max_proposal_date':str(f.Ppdadt.dropna().max()) if 'Ppdadt' in f else None,
            'max_implementation_announcement_date':str(f.Ddadt.dropna().max())})
        cols=[x for x in ('Ppdadt','Ddadt','Regdt','Exdistdt','Divdt','Paydt') if x in f]
        mask=pd.Series(False,index=f.index)
        for col in cols:
            dates=pd.to_datetime(f[col],errors='coerce')
            if col in ('Ppdadt','Ddadt'):mask|=(dates>=pd.Timestamp(c['registered_at_utc']).tz_convert('Asia/Shanghai').tz_localize(None).normalize())&(dates<=pd.Timestamp(today))
            else:mask|=dates>=pd.Timestamp(c['first_signal_date'])
        for idx,r in f.loc[mask].iterrows():
            fields={str(k):(None if pd.isna(v) else v.item() if hasattr(v,'item') else str(v) if isinstance(v,pd.Timestamp) else v) for k,v in r.items()}
            events.append({'source_sha256':s['sha256'],'source_row':int(idx),'first_observed_at_utc':s['first_observed_at_utc'],
                'fields':fields,'settlement_ready':False,'supplier_announcement_date_is_not_arrival_timestamp':True})
    event_blob={'schema':'certalpha.equity-event-observations/v1','observed_at_utc':datetime.now(timezone.utc).isoformat(),
        'contract_sha256':c['sha256'],'rows':events,'rows_from_different_versions_not_summed':True,
        'feed_completeness_certified':False,'zero_rows_is_not_proof_of_no_actions':True}
    tag=started.strftime('%Y%m%dT%H%M%S%fZ');save_new(OPS/'equity_events'/(tag+'.json'),event_blob)
    state=eligibility(started,latest,c['first_signal_date'],calendar['sessions']);signal_result=None
    signal_path=FORWARD/'signals'/(today+'.json')
    if state=='ELIGIBLE_FOR_INPUT_VALIDATION' and signal_path.exists():state='FIRST_SIGNAL_RETAINED_NO_REWRITE'
    if state=='ELIGIBLE_FOR_INPUT_VALIDATION':
        if panel_path is None:
            from certalpha.pit_data import get_panel
            from certalpha.portfolio_execution import REQUIRED_FIELDS
            panel=get_panel(sorted(REQUIRED_FIELDS|{'limit_status_known'}),'hs300',
                str((started.astimezone(ZoneInfo('Asia/Shanghai')).date()-timedelta(days=220))),today,asof_rule='after_close').data
            target=OPS/'input_panels'/(tag+'.parquet');target.parent.mkdir(parents=True,exist_ok=True);panel.to_parquet(target)
        else:target=Path(panel_path);panel=pd.read_parquet(target)
        if str(panel.index.max().date())!=today:raise ValueError('panel not current day')
        index_days=set(pd.DatetimeIndex(panel.index).strftime('%Y-%m-%d'))
        expected=[d for d in calendar['sessions'] if c['first_signal_date']<=d<=today]
        if set(expected)-index_days:raise ValueError('source skips verified forward sessions; label horizon cannot be inferred from sparse rows')
        window=expected[:c['forward']['signal_sessions']]
        membership=panel['universe_member'].iloc[-1]
        if membership.isna().any() or int(membership.eq(True).sum())!=300:raise ValueError('PIT membership missing/incomplete')
        active=membership[membership.eq(True)].index
        if not panel['has_market_row'].iloc[-1].reindex(active).eq(True).all():raise ValueError('market coverage incomplete')
        from certalpha.daily_sim_campaign import scores
        for spec in [c['baseline'],*c['candidates']]:
            if scores(panel,spec).iloc[-1].reindex(active).notna().mean()<.8:raise ValueError('insufficient finite signal coverage')
        if today in window:
            signal_result=capture_now(FORWARD,target,contract_path=FORWARD/'contract.json');state=signal_result['signal_status']
        else:
            signal_result={'new_label_receipts':labels_after_window(panel,target,c,calendar)}
            state='SIGNAL_WINDOW_CLOSED_LABEL_COLLECTION_ONLY'
    sessions=[d for d in calendar['sessions'] if c['first_signal_date']<=d<=today and (d<today or started.astimezone(ZoneInfo('Asia/Shanghai')).hour>=16)][:c['forward']['signal_sessions']]
    missing=[d for d in sessions if not (FORWARD/'signals'/(d+'.json')).exists()]
    count=len(list((FORWARD/'signals').glob('*.json')))
    body={'schema':'certalpha.forward-collection-run/v1','observed_at_utc':started.isoformat(),
        'completed_at_utc':datetime.now(timezone.utc).isoformat(),'contract_sha256':c['sha256'],'status':state,
        'calendar_next_session':next((d for d in calendar['sessions'] if d>=c['first_signal_date'] and d>=today),None),
        'latest_market_date':latest,'sources':observations,'equity_observation_rows':len(events),
        'equity_event_receipt':str((OPS/'equity_events'/(tag+'.json')).resolve()),
        'signals_saved':count,'expected_elapsed_sessions':len(sessions),'missing_session_signals':missing,
        'label_receipts_saved':len(list((FORWARD/'label_receipts').glob('*.json'))),
        'capture_result':signal_result,'formal_delta_u':None,'interim_returns_computed':False,
        'blocking_inputs':['market data dated current verified session','post-freeze same-day signals','mature actual-time labels','complete forward action settlement evidence']}
    save_new(OPS/'runs'/(tag+'.json'),body)
    # A pointer is operational state; underlying receipts are immutable.
    (OPS/'latest_run.json').write_text(json.dumps(body,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:body[k] for k in ('status','calendar_next_session','latest_market_date','equity_observation_rows','signals_saved','expected_elapsed_sessions','label_receipts_saved')},ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--initialize',action='store_true');p.add_argument('--panel');p.add_argument('--equity-source');a=p.parse_args()
    try:
        if a.initialize:initialize()
        run(a.panel,a.equity_source)
    except Exception as exc:
        save_new(OPS/'failures'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json'),
            {'observed_at_utc':datetime.now(timezone.utc).isoformat(),'status':'COLLECTION_FAILED',
             'error':str(exc),'historical_receipts_rewritten':False,'formal_delta_u':None})
        raise
