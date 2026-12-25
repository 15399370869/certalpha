"""Independent operational guard for the unchanged AKShare research contract.

CLI has no historical-clock override. Tests call pure functions in isolated dirs.
No returns or interim candidate performance are evaluated here.
"""
import argparse,json,hashlib,uuid,os
from datetime import datetime,timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from certalpha.daily_sim_campaign import verified,save_new,sha,scores

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'certalpha_runs/akshare_market_bridge'
FORWARD=BASE/'forward'
OUT=ROOT/'certalpha_runs/parallel_abcd_20261030/D'
CALENDAR=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030/fractional_simulation_v1/forward/collection/calendar_2026.json'
METHOD=OUT/'operational_method_v3.json'

def schedule(contract,calendar):
    days=calendar['sessions']
    if days!=sorted(set(days)) or any(str(pd.Timestamp(d).date())!=d for d in days):raise ValueError('invalid verified calendar')
    if calendar['coverage_start']>contract['first_signal_date']:raise ValueError('calendar starts after registration')
    return [d for d in days if d>=contract['first_signal_date']][:contract['forward']['signal_sessions']]

def validate_panel(panel,codes,calendar,first,today):
    ix=pd.DatetimeIndex(panel.index)
    if ix.empty or ix.has_duplicates or not ix.is_monotonic_increasing or ix.tz is not None:raise ValueError('invalid source date axis')
    if ix.max().date().isoformat()>today:raise ValueError('future source market date')
    if not isinstance(panel.columns,pd.MultiIndex) or panel.columns.has_duplicates:raise ValueError('duplicate or invalid field axis')
    if len(codes)!=len(set(codes)):raise ValueError('duplicate membership codes')
    for field in ('open','high','low','close','volume','amount','adjustment_factor'):
        if field not in panel.columns.get_level_values(0) or set(panel[field].columns)!=set(codes):raise ValueError('source security/field set mismatch')
    last=str(ix.max().date())
    expected={d for d in calendar['sessions'] if first<=d<=last}
    if expected-set(ix.strftime('%Y-%m-%d')):raise ValueError('source skips verified forward sessions')
    if set(ix.strftime('%Y-%m-%d'))-set(calendar['sessions']):raise ValueError('source includes closed or unverified sessions')

def adjusted(panel,codes):
    out=panel.copy();out.attrs.clear()
    for field in ('open','high','low','close'):
        for code in codes:out[field,code]=panel[field,code]*panel['adjustment_factor',code]
    for code in codes:
        out['universe_member',code]=pd.Series(pd.NA,index=out.index,dtype='boolean')
        out.loc[out.index[-1],('universe_member',code)]=True
    return out

def observe(panel,codes,contract,calendar,directory,now,*,expected_members=300,retained=None,retained_source_refs=None):
    """Deterministic state transitions; now is injected only by isolated tests."""
    if now.tzinfo is None:raise ValueError('timezone required')
    directory=Path(directory);local=now.astimezone(ZoneInfo('Asia/Shanghai'));today=str(local.date())
    if len(codes)!=expected_members:raise ValueError('membership cardinality mismatch')
    window=schedule(contract,calendar)
    if today>calendar['coverage_end']:raise ValueError('calendar coverage exhausted; append verified next-year evidence via new operational method')
    validate_panel(panel,codes,calendar,contract['first_signal_date'],today)
    values=adjusted(panel,codes)
    retained_lookup={}
    if retained is not None and not retained.empty:
        required={'instrument','date','open','close','adjustment_factor'}
        if required-set(retained):raise ValueError('retained quote schema incomplete')
        retained=retained.copy();retained['date']=pd.to_datetime(retained.date)
        if retained.duplicated(['instrument','date']).any():raise ValueError('duplicate retained quote identity')
        if str(retained.date.max().date())>today:raise ValueError('future retained quote')
        retained_lookup={(str(r['instrument']),str(r['date'].date())):r for r in retained.to_dict('records')}
    # Archive exactly these bytes and their first observation, never file mtime.
    stage=directory/('guard_staging_'+uuid.uuid4().hex+'.parquet');stage.parent.mkdir(parents=True,exist_ok=True);values.to_parquet(stage)
    digest=sha(stage);target=directory/'sources'/(digest+'.parquet');target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if sha(target)!=digest:raise ValueError('snapshot changed')
    else:
        with target.open('xb') as f:f.write(stage.read_bytes())
    stage.unlink()
    receipt=directory/'source_receipts'/(digest+'.json')
    if not receipt.exists():save_new(receipt,{'schema':'certalpha.actual-time-panel-receipt/v1',
        'observed_at_utc':now.isoformat(),'source_sha256':digest,'source_snapshot':str(target.resolve()),
        'historical_arrival_time_inferred':False,'backdated':False,'contract_sha256':contract['sha256']})
    arrival=verified(receipt)
    if sha(target)!=digest:raise ValueError('snapshot changed')
    latest=str(values.index.max().date());state='ARCHIVE_ONLY';new_signals=0;new_labels=0
    signalpath=directory/'signals'/(today+'.json')
    if today<contract['first_signal_date']:state='BEFORE_REGISTERED_START'
    elif today not in calendar['sessions']:state='CLOSED_SESSION'
    elif local.strftime('%H:%M')<'15:30':state='WAITING_AFTER_CLOSE'
    elif latest!=today:state='STALE_INPUT'
    elif today not in window:state='SIGNAL_WINDOW_CLOSED_LABELS_ONLY'
    elif signalpath.exists():
        old=verified(signalpath)
        if old['contract_sha256']!=contract['sha256']:raise ValueError('mixed signal contract')
        state='FIRST_SIGNAL_RETAINED'
        if old['source_sha256']!=digest:
            dest=directory/'input_revisions'/(today+'_'+digest+'.json')
            if not dest.exists():save_new(dest,{'signal_date':today,'observed_at_utc':now.isoformat(),
                'original_signal_sha256':old['sha256'],'original_source_sha256':old['source_sha256'],
                'new_source_sha256':digest,'status':'REVISION_REQUIRES_RECONCILIATION','first_signal_rewritten':False})
            state='INPUT_REVISION_ARCHIVED_FIRST_SIGNAL_RETAINED'
    else:
        result={}
        for spec in [contract['baseline'],*contract['candidates']]:
            row=scores(values,spec).iloc[-1].reindex(codes)
            finite=np.isfinite(row.to_numpy(dtype=float));coverage=float(finite.mean())
            if coverage<.8:raise ValueError('finite candidate feature coverage below 80%')
            result[spec['id']]={str(k):float(v) for k,v in row.items() if np.isfinite(v)}
        save_new(signalpath,{'contract_sha256':contract['sha256'],'recorded_at_utc':now.isoformat(),
            'signal_date':today,'source_sha256':digest,'source_snapshot':str(target.resolve()),'scores':result})
        new_signals=1;state='SAVED_CURRENT_DAY'
    # This deliberately runs on repeated sources, revisions, holidays, and after
    # signal-window end. A panel receipt is not a processing-completion cache.
    sessions=calendar['sessions'];days=set(values.index.strftime('%Y-%m-%d'));pending=set()
    for path in sorted((directory/'signals').glob('*.json')):
        signal=verified(path)
        if signal['contract_sha256']!=contract['sha256'] or signal['signal_date'] not in window:raise ValueError('signal outside fixed contract window')
        oldpath=Path(signal['source_snapshot'])
        if sha(oldpath)!=signal['source_sha256']:raise ValueError('original signal snapshot changed')
        pos=sessions.index(signal['signal_date']);last=pos+contract['forward']['label_horizon_sessions']
        if last>=len(sessions):continue
        entry,end=sessions[pos+1],sessions[last]
        close=pd.Timestamp(end+'T15:30:00+08:00')
        if pd.Timestamp(now)<close or entry not in days or end not in days:continue
        for ident,observations in signal['scores'].items():
            for code in observations:
                sample=f'{ident}|{signal["signal_date"]}|{code}'
                dest=directory/'label_receipts'/(hashlib.sha256(sample.encode()).hexdigest()+'.json')
                if dest.exists():
                    verified(dest);continue
                known_rows=False
                if code not in values['open'].columns or code not in values['close'].columns:
                    first,last=retained_lookup.get((code,entry)),retained_lookup.get((code,end))
                    if first is None or last is None:pending.add(code);continue
                    opening=first['open']*first['adjustment_factor'];closing=last['close']*last['adjustment_factor']
                    known_rows=True
                else:
                    opening=values.at[pd.Timestamp(entry),('open',code)];closing=values.at[pd.Timestamp(end),('close',code)]
                if not (np.isfinite(opening) and opening>0 and np.isfinite(closing)):
                    known_rows=known_rows or ('has_market_row' in values.columns.get_level_values(0)
                        and bool(pd.notna(values.at[pd.Timestamp(entry),('has_market_row',code)]) and values.at[pd.Timestamp(entry),('has_market_row',code)]==True)
                        and bool(pd.notna(values.at[pd.Timestamp(end),('has_market_row',code)]) and values.at[pd.Timestamp(end),('has_market_row',code)]==True))
                    if not known_rows:pending.add(code);continue
                label=float(closing/opening-1) if np.isfinite(opening) and opening>0 and np.isfinite(closing) else None
                save_new(dest,{'sample_id':sample,'contract_sha256':contract['sha256'],'signal_sha256':signal['sha256'],
                    'interval_end_at':end+'T15:00:00+08:00','computed_at':now.isoformat(),'available_at':now.isoformat(),
                    'dependency_available_at':[signal['recorded_at_utc'],arrival['observed_at_utc'],
                        *([retained_source_refs['available_at']] if retained_source_refs and code not in codes else [])],
                    'source_files_sha256':{str(oldpath):signal['source_sha256'],str(target.resolve()):digest,
                        **(retained_source_refs.get('files_sha256',{}) if retained_source_refs and code not in codes else {})},
                    'label':label,'value_status':'valid' if label is not None else 'missing',
                    'calendar_basis':'verified complete exchange session list','backdated':False})
                new_labels+=1
    elapsed=[d for d in window if d<today or (d==today and local.strftime('%H:%M')>='15:30')]
    return {'status':state,'new_signal_sessions':new_signals,'new_label_receipts':new_labels,
        'signals_total':len(list((directory/'signals').glob('*.json'))),
        'missing_signal_sessions':[d for d in elapsed if not (directory/'signals'/(d+'.json')).exists()],
        'window_dates_known':len(window),'window_target_sessions':contract['forward']['signal_sessions'],
        'dependency_missing_codes':sorted(pending),
        'calendar_coverage_end':calendar['coverage_end'],'formal_delta_u':None,'interim_performance_evaluated':False}

def register():
    if METHOD.exists():return verified(METHOD)
    c=verified(FORWARD/'contract.json');calendar=verified(CALENDAR)
    if str(datetime.now(timezone.utc).astimezone(ZoneInfo('Asia/Shanghai')).date())>=c['first_signal_date'] or list((FORWARD/'signals').glob('*.json')) or list((FORWARD/'label_receipts').glob('*.json')):
        raise ValueError('operational method must be registered before the prospective window and observations')
    schedule(c,calendar)
    return save_new(METHOD,{'schema':'certalpha.forward-operational-guard/v3',
        'registered_at_utc':datetime.now(timezone.utc).isoformat(),'script_sha256':sha(__file__),
        'parent_research_contract_sha256':sha(FORWARD/'contract.json'),'calendar_file_sha256':sha(CALENDAR),
        'parent_source_scripts_sha256':{str(ROOT/'scripts'/name):sha(ROOT/'scripts'/name) for name in ['akshare_market_backfill.py','akshare_forward_bridge.py']},
        'retained_collector_sha256':sha(ROOT/'scripts/line_a_retained_quotes.py'),
        'research_formula_or_threshold_changed':False,'old_collector_retained':True,
        'semantics':'operational gates enforce existing same-day, calendar-window and dependency-receipt requirements',
        'first_prospective_session':'2026-11-02','production_clock_override_available':False})

def run_impl():
    method=verified(METHOD);c=verified(FORWARD/'contract.json');calendar=verified(CALENDAR)
    if method['script_sha256']!=sha(__file__) or method['parent_research_contract_sha256']!=sha(FORWARD/'contract.json') or method['calendar_file_sha256']!=sha(CALENDAR):raise ValueError('guard contract or calendar changed')
    for name,digest in method['parent_source_scripts_sha256'].items():
        if sha(name)!=digest:raise ValueError('parent source script changed')
    if sha(ROOT/'scripts/line_a_retained_quotes.py')!=method['retained_collector_sha256']:raise ValueError('retained quote collector changed')
    inventory={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'certalpha').rglob('*.py'))}
    if inventory!=c['code_files_sha256']:raise ValueError('frozen research code inventory changed')
    pointer=json.loads((BASE/'latest.json').read_text(encoding='utf8'));source=Path(pointer['run'])
    if sha(source/'report.json')!=pointer['report_sha256']:raise ValueError('report pointer mismatch')
    report=verified(source/'report.json')
    for file,key in [('market_panel.parquet','market_panel_sha256'),('bars.parquet','bars_sha256')]:
        if sha(source/file)!=report[key]:raise ValueError('source file hash mismatch: '+file)
    member=verified(source/'membership/receipt.json')
    if sha(source/'membership/snapshot.parquet')!=member['snapshot_sha256']:raise ValueError('membership snapshot changed')
    now=datetime.now(timezone.utc);today=str(now.astimezone(ZoneInfo('Asia/Shanghai')).date())
    if any(d>today for d in member['source_effective_dates']):raise ValueError('future membership snapshot')
    if report['successful_stocks']!=300 or report['failed_stocks']:raise ValueError('incomplete stock download')
    market=pd.read_parquet(source/'market_panel.parquet');bars=pd.read_parquet(source/'bars.parquet')
    known=bars.assign(has_market_row=True).pivot(index='date',columns='instrument',values='has_market_row').reindex(index=market.index,columns=member['codes']).eq(True)
    for code in member['codes']:market['has_market_row',code]=known[code]
    retained_pointer=BASE/'retained_quotes/latest.json'
    if not retained_pointer.exists():raise ValueError('run retained quote collector before guard, including zero-retained runs')
    rp=json.loads(retained_pointer.read_text(encoding='utf8'));retained_root=Path(rp['run'])
    if sha(retained_root/'report.json')!=rp['report_sha256']:raise ValueError('retained report pointer mismatch')
    rr=verified(retained_root/'report.json')
    if rr['membership_report_sha256']!=sha(source/'report.json') or rr['research_contract_sha256']!=c['sha256']:
        raise ValueError('retained quotes target another market batch or contract')
    if sha(retained_root/'bars.parquet')!=rr['bars_sha256']:raise ValueError('retained quote snapshot changed')
    retained=pd.read_parquet(retained_root/'bars.parquet')
    result=observe(market,member['codes'],c,calendar,FORWARD,now,retained=retained,
        retained_source_refs={'available_at':rr['observed_at_utc'],
            'files_sha256':{str((retained_root/'bars.parquet').resolve()):rr['bars_sha256'],
                            str((retained_root/'report.json').resolve()):sha(retained_root/'report.json')}})
    result.update(retained_quote_report_sha256=sha(retained_root/'report.json'),
        retained_request_codes=rr['retained_request_codes'],pending_or_stale_retained_codes=rr['pending_or_stale_codes'],
        no_real_forward_ledger_available=rr['no_real_forward_ledger_available'])
    result.update(observed_at_utc=now.isoformat(),source_run=str(source.resolve()),research_contract_sha256=c['sha256'],
        operational_method_sha256=method['sha256'],source_report_sha256=sha(source/'report.json'))
    save_new(OUT/'runs'/(now.strftime('%Y%m%dT%H%M%S%fZ')+'.json'),result)
    print(json.dumps(result,ensure_ascii=False,indent=2));return result

def exclusive_lock(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/'collector.lock'
    try:
        with path.open('x',encoding='utf8') as f:json.dump({'pid':os.getpid(),'created_at_utc':datetime.now(timezone.utc).isoformat()},f)
    except FileExistsError as exc:raise ValueError('collector already running or stale lock requires review') from exc
    return path

def run():
    lock=exclusive_lock(OUT)
    try:return run_impl()
    finally:lock.unlink()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true');args=p.parse_args()
    try:
        if args.register:register()
        run()
    except Exception as exc:
        save_new(OUT/'failures'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json'),
            {'recorded_at_utc':datetime.now(timezone.utc).isoformat(),'error':str(exc),'formal_delta_u':None})
        raise
