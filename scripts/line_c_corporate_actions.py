"""Source-bound event register; no implicit zero, no cross-version summation."""
import argparse,json,re,hashlib
from pathlib import Path
from datetime import datetime,timezone,timedelta
from decimal import Decimal
from collections import Counter,defaultdict
import requests
import pandas as pd
import akshare as ak
import pymupdf
from certalpha.daily_sim_campaign import verified,save_new,sha
from certalpha.csmar_settlement import normalize_dividends,require_settlement_rows
from certalpha.akshare_dividend_evidence import normalize_sina
from certalpha.evaluation_protocol import content_hash

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'certalpha_runs/parallel_abcd_20261030/C'
PROGRESS={1:'proposal',2:'approved',3:'implemented',4:'not_approved'}
SEMANTIC=['Schedu','Ddadt','Regdt','Exdistdt','Divdt','Paydt','Perspt','Pertran','Btperdiv']

def event_key(fields):
    return tuple([str(fields['Stkcd']).zfill(6),*[(str(int(float(fields[k])))) for k in ('Finyear','Disye','Rank')]])

def group_versions(observations):
    grouped=defaultdict(list)
    for x in observations:grouped[event_key(x['fields'])].append(x)
    out=[]
    for key,versions in sorted(grouped.items()):
        unique={ (v['source_sha256'],v['source_row']):v for v in versions}
        versions=list(unique.values())
        conflicts={f:sorted({str(v['fields'][f]) for v in versions if v['fields'].get(f) is not None}) for f in SEMANTIC}
        conflicts={f:values for f,values in conflicts.items() if len(values)>1}
        out.append({'event_key':list(key),'observations':versions,'version_count':len(versions),
                    'conflicts':conflicts,'amounts_from_versions_summed':False})
    return out

def field_state(v):
    if v is None:return 'missing'
    return 'explicit_zero' if Decimal(str(v))==0 else 'reported_positive'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output');p.add_argument('--no-fetch',action='store_true');a=p.parse_args()
    now=datetime.now(timezone.utc);out=Path(a.output) if a.output else DEFAULT/('runs/'+now.strftime('%Y%m%dT%H%M%S%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    ops=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030/fractional_simulation_v1/forward/collection'
    latest=json.loads((ops/'latest_run.json').read_text(encoding='utf8'));src=Path(latest['equity_event_receipt']);events=verified(src)
    pointer=json.loads((ROOT/'certalpha_runs/akshare_market_bridge/latest.json').read_text(encoding='utf8'));market=Path(pointer['run'])
    membership=verified(market/'membership/receipt.json');codes=set(membership['codes'])
    dictionary=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030/v2/CD_Dividend_dictionary.txt'
    rows=events['rows'];groups=group_versions(rows);source_files={str(src.resolve()):sha(src),str((market/'membership/receipt.json').resolve()):sha(market/'membership/receipt.json')}
    for s in latest['sources']:
        if s['table']=='CD_Dividend':
            if sha(s['snapshot'])!=s['sha256']:raise ValueError('upstream snapshot changed')
            source_files[s['snapshot']]=s['sha256']
    archive=out/'input_observations.json';save_new(archive,{'rows':rows,'source_receipt':str(src.resolve()),'source_sha256':sha(src)})
    source_files[str(archive.resolve())]=sha(archive)
    oldget=requests.get;folder=out;seq=0
    def capture(*args,**kwargs):
        nonlocal seq
        kwargs.setdefault('timeout',(5,20));r=oldget(*args,**kwargs);seq+=1
        path=folder/('http_%03d.body'%seq);path.write_bytes(r.content)
        save_new(folder/('http_%03d.json'%seq),{'url':r.url,'status_code':r.status_code,'sha256_body':sha(path),
                 'observed_at_utc':datetime.now(timezone.utc).isoformat()})
        r.raise_for_status();return r
    requests.get=capture
    merged=[];register=[];supplements=[]
    try:
        for group in groups:
            key=group['event_key'];raw=dict(group['observations'][0]['fields']);code=key[0]
            stage=PROGRESS.get(int(float(raw.get('Schedu',0))),'unknown')
            record={'event_key':key,'stage':stage,'current_300_snapshot_member':code in codes,
                'snapshot_membership_is_not_historical_universe':True,'source_versions':group['observations'],
                'conflicts':group['conflicts'],'fields':raw,'leg_states':{f:field_state(raw.get(f)) for f in ('Perspt','Pertran','Btperdiv')},
                'first_observed_at_utc':min(x['first_observed_at_utc'] for x in group['observations']),
                'historical_announcement_available_at_order_time_verified':False,'initial_account':'empty',
                'retained_after_future_pool_exit':True,'uses_future_labels_to_select_events':False,'settlement_ready':False}
            evidence={};corrections={}
            if stage=='implemented' and code in codes and not a.no_fetch and not group['conflicts']:
                folder=out/code;folder.mkdir();seq=0
                try:
                    frame=ak.stock_history_dividend_detail(symbol=code,indicator='分红')
                    sina=folder/'sina_frame.parquet';frame.to_parquet(sina,index=False);source_files[str(sina.resolve())]=sha(sina)
                    normalized=[normalize_sina(r,code=code,source_ref=str(sina.resolve())+'#row='+str(i),source_sha256=sha(sina)) for i,r in enumerate(frame.to_dict('records'))]
                    matches=[r for r in normalized if r['Schedu']==3 and r['record_date']==raw.get('Regdt') and r['ex_date']==raw.get('Exdistdt')]
                    evidence['secondary_match_count']=len(matches)
                    if len(matches)==1:
                        match=matches[0];conf=[]
                        for f in ('Btperdiv','Perspt','Pertran'):
                            if raw.get(f) is not None and match[f] is not None and Decimal(str(raw[f]))!=Decimal(match[f]):conf.append(f)
                        if conf:evidence['secondary_conflicting_fields']=conf
                        else:
                            for f in ('Perspt','Pertran'):
                                if raw.get(f) is None and match[f] is not None:corrections[f]={'value':match[f],'source':match['source_ref'],'sha256':match['source_sha256'],'state':match[f+'_state']}
                    day=pd.Timestamp(raw['Ddadt'])
                    query=requests.get('https://np-anotice-stock.eastmoney.com/api/security/ann',params={'sr':-1,'page_size':100,'page_index':1,'ann_type':'A','client_source':'web','stock_list':code,
                        'begin_time':str((day-timedelta(days=1)).date()),'end_time':str((day+timedelta(days=1)).date())}).json()
                    titles=[x for x in query['data']['list'] if '实施' in x['title'] and any(t in x['title'] for t in ('权益分派','利润分配','分红派息'))]
                    if len(titles)!=1:raise ValueError('implementation PDF not uniquely located: '+str(len(titles)))
                    title=titles[0];url='https://pdf.dfcfw.com/pdf/H2_'+title['art_code']+'_1.pdf';response=requests.get(url)
                    if not response.content.startswith(b'%PDF-'):raise ValueError('non-PDF response')
                    pdf=folder/'implementation.pdf';pdf.write_bytes(response.content);source_files[str(pdf.resolve())]=sha(pdf)
                    text=''.join(p.get_text() for p in pymupdf.open(pdf));compact=re.sub(r'\s+','',text).replace(',','')
                    (folder/'extracted.txt').write_text(text,encoding='utf8')
                    cash=Decimal(str(raw['Btperdiv']));tokens=[format(cash,'f'),format(cash*10,'f')]
                    hits=[x for x in tokens if re.search(r'(?<![0-9.])'+re.escape(x)+r'(?:0*)元',compact)]
                    dates={}
                    for f in ('Regdt','Exdistdt','Divdt'):
                        d=pd.Timestamp(raw[f]);dates[f]=bool(re.search(str(d.year)+r'[年/.-]0?'+str(d.month)+r'[月/.-]0?'+str(d.day)+r'(?:日|[^0-9]|$)',compact))
                    evidence['implementation']={'url':url,'file':str(pdf.resolve()),'sha256':sha(pdf),'title':title['title'],
                        'grade':'issuer_implementation_PDF_rehosted','cash_numeric_phrase_found':bool(hits),'dates_found':dates,
                        'date_check_scope':'expected dates present in implementation; original mapped field semantics retained'}
                    if not hits or not all(dates.values()):raise ValueError('cash/date implementation crosscheck incomplete')
                    for f,change in corrections.items():raw[f]=change['value']
                    raw['field_provenance']={'supplements':corrections,'implementation':evidence['implementation']}
                except Exception as exc:evidence['error']=str(exc)
                supplements.append({'event_key':key,'evidence':evidence,'proposed_secondary_supplements':corrections})
            record['evidence']=evidence;record['normalized_fields']=dict(raw)
            if stage=='implemented' and not group['conflicts']:merged.append(raw)
            register.append(record)
    finally:requests.get=oldget
    merged_path=out/'merged_implemented_rows.json';save_new(merged_path,{'rows':merged,'cash_basis':'gross per original share CNY','missing_values_filled_with_zero':False})
    source_files[str(merged_path.resolve())]=sha(merged_path)
    mapped=normalize_dividends([{**r,'source_ref':str(merged_path.resolve())+'#row='+str(i),'source_sha256':sha(merged_path)} for i,r in enumerate(merged)],
        dictionary_path=dictionary,cash_basis='supplier_reported_gross',source_files=source_files)
    bykey={tuple(x['event_key']):x for x in mapped['rows']+mapped['rejected']}
    for r in register:
        m=bykey.get(tuple(r['event_key']));r['settlement_ready']=bool(m is not None and 'reasons' not in m)
        r['settlement_blockers']=m.get('reasons',[]) if m else ['not_implemented_or_version_conflict']
    save_new(out/'event_register.json',{'events':register,'all_market_events_preserved':True,'future_holdings_or_labels_not_used':True,'no_versions_summed':True})
    save_new(out/'supplement_evidence.json',{'events':supplements})
    with (out/'all_implemented_package.json').open('x',encoding='utf8') as f:json.dump(mapped,f,ensure_ascii=False,indent=2)
    ready=[x for x in mapped['rows'] if x['instrument'] in codes]
    ready_keys={tuple(x['event_key']) for x in ready}
    readyraw=[r for r in merged if event_key(r) in ready_keys]
    subset=normalize_dividends([{**r,'source_ref':str(merged_path.resolve())+'#row='+str(merged.index(r)),'source_sha256':sha(merged_path)} for r in readyraw],dictionary_path=dictionary,cash_basis='supplier_reported_gross',source_files=source_files)
    subset.update(scope='Only explicitly mapped, ready current-snapshot events; not the complete future action feed',feed_completeness_certified=False,formal_evaluation_authorized=False)
    subset['sha256']=content_hash({k:v for k,v in subset.items() if k!='sha256'})
    with (out/'ready_current_events_package.json').open('x',encoding='utf8') as f:json.dump(subset,f,ensure_ascii=False,indent=2)
    require_settlement_rows(subset)
    report=save_new(out/'report.json',{'line':'C','observed_at_utc':now.isoformat(),'all_market_observations':len(rows),'unique_events':len(register),
        'current_snapshot_events':sum(x['current_300_snapshot_member'] for x in register),
        'stage_counts':dict(Counter(x['stage'] for x in register)),
        'current_snapshot_stage_counts':dict(Counter(x['stage'] for x in register if x['current_300_snapshot_member'])),
        'all_implemented_structurally_ready':mapped['accepted_rows'],'all_implemented_rejected':mapped['rejected_rows'],
        'current_snapshot_strict_ready':len(ready),'current_implemented_unresolved':sum(x['stage']=='implemented' and x['current_300_snapshot_member'] and not x['settlement_ready'] for x in register),
        'conflicting_event_count':sum(bool(x['conflicts']) for x in register),'strict_rejection_reasons':mapped['reason_counts'],
        'ready_event_keys':[x['event_key'] for x in ready],'ready_package_sha256':sha(out/'ready_current_events_package.json'),
        'supplier_zero_is_secondary_evidence_not_issuer_explicit_zero':True,'feed_completeness_certified':False,
        'historical_available_at_order_time_certified':False,'cash_scope':'gross before investor-specific dividend tax',
        'formal_delta_u':None,'original_files_modified':False,
        'daily_entrypoint':'scripts/line_c_corporate_actions.py; each run uses latest immutable collection and membership receipts',
        'new_data_dependency':'CSMAR export refresh or independently archived issuer implementation source is required; same old input is never a complete new-day action feed'})
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
