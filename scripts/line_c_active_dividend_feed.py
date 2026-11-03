"""Actively observe returned dividend histories; coverage is not issuer-feed completeness."""
import argparse,json,threading,time,re
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
import requests
import akshare as ak
from certalpha.daily_sim_campaign import save_new,verified,sha
from certalpha.evaluation_protocol import content_hash
from certalpha.akshare_dividend_evidence import normalize_sina

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'certalpha_runs/parallel_abcd_20261030/C/active_feed'
OLD=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030/fractional_simulation_v1/forward/collection'

def observation_key(r):
    # No fiscal-year claim: source does not return fiscal year. Stage transition
    # can change announcement date and is not merged by a year-only heuristic.
    return '|'.join([r['instrument'],r.get('source_announcement_date') or 'UNKNOWN',str(r.get('Schedu'))])

def fingerprint(r):
    return content_hash({k:r.get(k) for k in ['instrument','Schedu','source_announcement_date',
        'record_date','ex_date','share_available_date','Perspt','Pertran','Btperdiv','raw_progress']})

def unique_records(records):
    grouped=defaultdict(dict)
    for r in records:grouped[observation_key(r)][fingerprint(r)]=r
    accepted={k:next(iter(v.values())) for k,v in grouped.items() if len(v)==1}
    conflicts={k:list(v.values()) for k,v in grouped.items() if len(v)>1}
    return accepted,conflicts

def changes(previous,current):
    return {'new':[k for k in current if k not in previous],
        'revised':[k for k in current if k in previous and fingerprint(current[k])!=fingerprint(previous[k])],
        'unchanged':[k for k in current if k in previous and fingerprint(current[k])==fingerprint(previous[k])],
        'not_returned':[k for k in previous if k not in current]}

def coverage_status(requested,succeeded,empty,failed):
    if succeeded!=requested or empty or failed:return 'PARTIAL_OR_UNCERTAIN'
    return 'ALL_TARGET_QUERIES_RETURNED_RECORDS_NOT_FEED_COMPLETENESS'

def relevant(r,cutoff='2026-10-30',first='2026-10-31'):
    return ((r.get('source_announcement_date') or '')>=cutoff or
            any((r.get(f) or '')>=first for f in ['record_date','ex_date','share_available_date']))

def supported_security(code):
    return bool(re.fullmatch(r'(?:00[0-3]|30[01]|60[0135]|68[89])\d{3}',code))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workers',type=int,default=2);p.add_argument('--output');a=p.parse_args()
    if not 1<=a.workers<=3:raise ValueError('workers must be 1..3')
    now=datetime.now(timezone.utc);tag=now.strftime('%Y%m%dT%H%M%S%fZ')
    out=Path(a.output) if a.output else BASE/'runs'/tag;out.mkdir(parents=True,exist_ok=False)
    pointer=json.loads((ROOT/'certalpha_runs/akshare_market_bridge/latest.json').read_text(encoding='utf8'))
    market=Path(pointer['run']);membership=verified(market/'membership/receipt.json');codes=set(membership['codes']);origcodes=set(codes)
    latest=json.loads((OLD/'latest_run.json').read_text(encoding='utf8'));oldpath=Path(latest['equity_event_receipt']);old=verified(oldpath)
    codes.update(str(r['fields']['Stkcd']).zfill(6) for r in old['rows'])
    retention_sources=[]
    for path in (ROOT/'certalpha_runs/parallel_abcd_20261030/C/runs').glob('*/event_register.json'):
        register=verified(path);codes.update(r['event_key'][0] for r in register['events']);retention_sources.append(str(path.resolve()))
    for directory in [ROOT/'certalpha_runs/akshare_market_bridge/forward',OLD.parent]:
        for path in (directory/'signals').glob('*.json'):
            s=verified(path)
            for values in s['scores'].values():codes.update(values)
            retention_sources.append(str(path.resolve()))
        for path in (directory/'positions').glob('*.json'):
            data=json.loads(path.read_text(encoding='utf8'));positions=data.get('positions',{})
            if isinstance(positions,dict):codes.update(positions)
            else:codes.update(str(x['instrument']).zfill(6) for x in positions)
            retention_sources.append(str(path.resolve()))
    codes=sorted(codes)
    previous={};prevref=None
    if (BASE/'latest.json').exists():
        prevref=json.loads((BASE/'latest.json').read_text(encoding='utf8'));previous=verified(Path(prevref['run'])/'state.json')['records']
    plan=save_new(out/'plan.json',{'started_at_utc':now.isoformat(),'source':'AKShare/Sina stock_history_dividend_detail',
        'akshare_version':ak.__version__,'requested_codes':codes,'query_range':'full returned history for each security; no source completeness claim',
        'current_membership_count':len(origcodes),'membership_receipt_sha256':sha(market/'membership/receipt.json'),
        'retained_security_sources':retention_sources,'old_observations_sha256':sha(oldpath),'old_observations_path':str(oldpath.resolve()),
        'previous_feed':prevref,'collector_sha256':sha(__file__),'cutoff_announcement_date':'2026-10-30','first_forward_date':'2026-10-31',
        'fiscal_identity':'source announcement date and stage only; collisions quarantined; no year-only joins',
        'current_membership_is_only_coverage_annotation':True,'retained_securities_never_removed_on_pool_exit':True})
    original=requests.get;local=threading.local()
    def capture(*args,**kwargs):
        kwargs.setdefault('timeout',(5,15));r=original(*args,**kwargs);local.seq+=1
        file=local.folder/f'http_{local.seq:03d}.body';file.write_bytes(r.content)
        save_new(local.folder/f'http_{local.seq:03d}.json',{'url':r.url,'status_code':r.status_code,'body_sha256':sha(file),
            'observed_at_utc':datetime.now(timezone.utc).isoformat()});r.raise_for_status();return r
    requests.get=capture
    def fetch(code):
        folder=out/'stocks'/code;folder.mkdir(parents=True);local.folder=folder;local.seq=0;errors=[]
        for attempt in range(2):
            try:
                frame=ak.stock_history_dividend_detail(symbol=code,indicator='分红');frame.to_parquet(folder/'source.parquet',index=False)
                if frame.empty:return code,[],'EMPTY_RETURN_NOT_NO_EVENTS'
                source=folder/'source.parquet';digest=sha(source)
                records=[normalize_sina(r,code=code,source_ref=str(source.resolve())+'#row='+str(i),source_sha256=digest) for i,r in enumerate(frame.to_dict('records'))]
                observed=datetime.now(timezone.utc).isoformat()
                for r in records:
                    r.update(observed_at_utc=observed,fiscal_year=None,source_returned_history_complete=False,
                        supported_by_current_cny_settlement=supported_security(code))
                    if not supported_security(code):r['unit_contract']='security/currency outside current CNY A-share protocol; source units not certified'
                save_new(folder/'observation.json',{'observed_at_utc':observed,'source_sha256':digest,'records':records,'prior_failures':errors})
                return code,records,None
            except Exception as exc:errors.append(type(exc).__name__+': '+str(exc));time.sleep(.2)
        save_new(folder/'failure.json',{'errors':errors,'observed_at_utc':datetime.now(timezone.utc).isoformat()})
        return code,[],errors[-1]
    records=[];failed={};empty=[];success=[]
    try:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for n,f in enumerate(as_completed([pool.submit(fetch,c) for c in codes]),1):
                code,values,error=f.result()
                if error:
                    if error.startswith('EMPTY_RETURN'):empty.append(code)
                    else:failed[code]=error
                else:success.append(code);records.extend(values)
                if n%25==0 or n==len(codes):print('C feed',n,'/',len(codes),'failed',len(failed),'empty',len(empty),flush=True)
    finally:requests.get=original
    current,collisions=unique_records(records);delta=changes(previous,current)
    save_new(out/'current_observations.json',{'records':current,'identity_collisions':collisions})
    cumulative={**previous,**current}
    save_new(out/'state.json',{'records':cumulative,'not_returned_keys_retained':delta['not_returned'],'prior_feed':prevref})
    save_new(out/'version_changes.json',{**delta,'revisions':[{'key':k,'old':previous[k],'new':current[k]} for k in delta['revised']],
        'removed_from_provider_is_not_cancelled_event':True})
    pending=[]
    for key,r in current.items():
        if not relevant(r):continue
        missing=[f for f in ['pay_date','record_date','ex_date','Perspt','Pertran','Btperdiv'] if r.get(f) is None]
        if (r.get('Perspt') not in (None,'0') or r.get('Pertran') not in (None,'0')) and r.get('share_available_date') is None:missing.append('share_available_date')
        pending.append({'source_identity':key,'instrument':r['instrument'],'stage':r['Schedu'],
            'current_snapshot_member':r['instrument'] in origcodes,'record':r,'missing_fields':missing,
            'settlement_ready':False,'primary_announcement_verified':False,
            'blockers':(['not_implemented'] if r['Schedu']!=3 else [])+
                (['source_announcement_date_after_observation_day'] if (r.get('source_announcement_date') or '')>now.astimezone(__import__('zoneinfo').ZoneInfo('Asia/Shanghai')).date().isoformat() else [])+
                (['unsupported_security_or_currency_scope'] if not supported_security(r['instrument']) else [])+
                ['implementation_source_and_dates_need_verification']+missing})
    reconciliation=[]
    for target in old['rows']:
        t=target['fields'];code=t['Stkcd']
        matches=[r for r in records if r['instrument']==code and t.get('Regdt') and t.get('Exdistdt') and r['record_date']==t['Regdt'] and r['ex_date']==t['Exdistdt'] and r['Schedu']==3]
        reconciliation.append({'event_key':[str(t[k]) for k in ['Stkcd','Finyear','Disye','Rank']],
            'exact_record_ex_date_match_count':len(matches),'source_observation_keys':[observation_key(r) for r in matches],
            'status':'NO_UNIQUE_MATCH' if len(matches)!=1 else 'MATCHED_FOR_REVIEW',
            'old_source_fields':{f:t.get(f) for f in ['Regdt','Exdistdt','Divdt','Perspt','Pertran','Btperdiv']},
            'secondary_fields':{f:matches[0].get(f) for f in ['record_date','ex_date','pay_date','Perspt','Pertran','Btperdiv']} if len(matches)==1 else None})
    save_new(out/'old_86_reconciliation.json',{'events':reconciliation,'no_automatic_overwrite':True})
    readychecks=[]
    for path in (ROOT/'certalpha_runs/parallel_abcd_20261030/C/runs').glob('*/ready_current_events_package.json'):
        from certalpha.csmar_settlement import require_settlement_rows
        package=verified(path)
        for event in require_settlement_rows(package):
            found=[r for r in records if r['instrument']==event['instrument'] and r['record_date']==event['record_date'] and r['ex_date']==event['ex_date'] and r['Schedu']==3]
            unchanged=(len(found)==1 and all(__import__('decimal').Decimal(found[0][f])==__import__('decimal').Decimal(event['source_fields'][f]) for f in ('Btperdiv','Perspt','Pertran')))
            readychecks.append({'event_key':event['event_key'],'match_count':len(found),'entitlements_unchanged':unchanged,
                'ready_package_sha256':sha(path),'pay_date_primary_source_retained_not_inferred_from_secondary':True})
    save_new(out/'prior_ready_reconciliation.json',{'events':readychecks,'old_ready_packages_unchanged':True})
    save_new(out/'relevant_events.json',{'events':pending,'all_source_records_retained_separately':True})
    report=save_new(out/'report.json',{'source':'AKShare/Sina','completed_at_utc':datetime.now(timezone.utc).isoformat(),
        'requested_stocks':len(codes),'successful_stocks':len(success),'failed_stocks':failed,'empty_returns':empty,
        'requested_current_members':len(origcodes),'successful_current_members':len(origcodes&set(success)),
        'coverage_status':coverage_status(len(codes),len(success),empty,failed),
        'source_records':len(records),'unique_source_identities':len(current),'identity_collision_count':len(collisions),
        'first_full_source_baseline':prevref is None,'new_source_observations':len(delta['new']),'revised_source_observations':len(delta['revised']),
        'relevant_new_observations':sum(relevant(current[k]) for k in delta['new']),
        'relevant_revised_observations':sum(relevant(current[k]) for k in delta['revised']),
        'relevant_events':len(pending),'relevant_stage_counts':dict(Counter(str(x['stage']) for x in pending)),
        'old_86_unique_matches':sum(x['exact_record_ex_date_match_count']==1 for x in reconciliation),
        'prior_ready_events_checked':len(readychecks),'prior_ready_events_unchanged':sum(x['entitlements_unchanged'] for x in readychecks),
        'unsupported_current_protocol_securities':[c for c in codes if not supported_security(c)],
        'event_categories_queried':['cash dividends','bonus shares','capital-reserve share transfers'],
        'event_categories_not_covered':['mergers/share exchanges','rights offerings','restructurings','delisting settlements','other non-dividend security transformations'],
        'new_feed_records_executable_without_primary_supplement':0,'event_feed_completeness_certified':False,
        'limitations':['source full-history response does not prove all issuer events were supplied',
            'Sina lacks fiscal period and cash-payment date; primary implementation evidence remains necessary',
            'proposal and implementation announcements not merged on year alone','failure/empty/removal never proves no event'],
        'frozen_contracts_and_prior_ready_packages_modified':False,'formal_delta_u':None})
    BASE.mkdir(parents=True,exist_ok=True);(BASE/'latest.json').write_text(json.dumps({'run':str(out.resolve()),'report_sha256':sha(out/'report.json'),'state_sha256':sha(out/'state.json')},indent=2),encoding='utf8')
    print(json.dumps({k:report[k] for k in ['requested_stocks','successful_stocks','failed_stocks','empty_returns','source_records','relevant_events','relevant_stage_counts','old_86_unique_matches']},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
