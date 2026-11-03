"""Replay the user's source/3-percent/scope ruling against archived real inputs."""
from pathlib import Path
import hashlib,json,sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.historical_acceptance_policy import apply_index_policy,exclude_out_of_scope,compare_ohlc
POLICY=ROOT/'profiles/pku_certalpha/historical_acceptance_ruling_v2.json'
OLD=ROOT/'certalpha_runs/historical_source_adjudication_20261103_v1'
OUT=ROOT/'certalpha_runs/historical_source_ruling_20261103_v2'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(name,value):(OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def bound(p):return {'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}

def main():
    config=read(POLICY);prices=[]
    for item in read(OLD/'limit_adjudication.json')['rows']:
        p=ROOT/item['tencent_file']
        if bound(p)['sha256']!=item['tencent_sha256']:raise ValueError('archived price source changed')
        found=[r for r in read(p)['days'] if r[0]==item['date']]
        if len(found)!=1:raise ValueError('missing/duplicate reference day')
        day=found[0];obs={k:item['original'][v] for k,v in [('open','Opnprc'),('high','Hiprc'),('low','Loprc'),('close','Clsprc')]}
        ref=dict(zip(['open','close','high','low'],day[1:5]))
        result=compare_ohlc(obs,ref,config['price_threshold'])
        prices.append(dict(code=item['code'],date=item['date'],observed=obs,reference=ref,source=bound(p),result=result,
            limit_adjudication=item['adjudication'],limit_release_status=item['release_status']))
    write('ohlc_acceptance.json',{'policy':bound(POLICY),'rows':prices,'accepted':sum(x['result']['accepted'] for x in prices),
        'total':len(prices),'max_relative_error':str(max(float(y['relative_error']) for x in prices for y in x['result']['fields'].values() if y['relative_error'] is not None)),
        'limit_conflicts_still_blocked':305,'boundary':'User-approved cross-source OHLC tolerance only; no change to limit status or tradability guards.'})
    parts=[];sources=[]
    for year in range(2012,2017):
        for p in sorted((ROOT/'data_csmar/IDX_Samples').glob(str(year)+'*.parquet')):parts.append(pd.read_parquet(p));sources.append(bound(p))
    raw=pd.concat(parts,ignore_index=True);raw=raw[raw.Indexcd.isin(['000300','000852'])].copy();before=raw.copy(deep=True)
    masters=[]
    for p in sorted((ROOT/'data_csmar/AF_Co').glob('*.parquet')):masters.append(pd.read_parquet(p));sources.append(bound(p))
    master=pd.concat(masters,ignore_index=True)
    _,original_counts,original_detail=exclude_out_of_scope(raw,master,config['index_launch_dates'],exclude_prelisting_announcement=True)
    corrected,detail=apply_index_policy(raw,master,policy=POLICY)
    pd.testing.assert_frame_equal(raw,before)
    original_detail.to_csv(OUT/'original_scope_classification.csv',index=False,encoding='utf-8-sig')
    detail.to_csv(OUT/'effective_scope_classification.csv',index=False,encoding='utf-8-sig')
    corrected.to_csv(OUT/'accepted_index_events.csv',index=False,encoding='utf-8-sig')
    by_index={}
    for code,g in raw.groupby('Indexcd'):
        _,counts,_=exclude_out_of_scope(g,master,config['index_launch_dates'],exclude_prelisting_announcement=True);by_index[code]=counts
    old=read(OLD/'index_announcement_bindings.json')
    official=config['index_event_rulings'][0]
    addition=[dict(index='000852',code=r['Chgsmp02'],direction=r['Chgsmp04'],effective_date=r['Chgsmp01'],publication_date=r['Chgsmp06'],
        status='OFFICIAL_SSE_PRECEDENCE_USER_RULING',sources=official['sources']) for r in official['official_rows']]
    bindings=old['rows']+addition
    active_keys=set(zip(corrected.Indexcd,corrected.Chgsmp01,corrected.Chgsmp02,corrected.Chgsmp04.astype(str)))
    active_bindings=[r for r in bindings if (r['index'],r['effective_date'],r['code'],r['direction']) in active_keys]
    write('index_source_ruling.json',{'raw_source_files':sources,'policy':bound(POLICY),'original_scope_counts':original_counts,'original_counts_by_index':by_index,
        'superseded_provider_rows':[dict(r,status='SUPERSEDED',superseded_by=official['ruling_id']) for r in raw[raw.Indexcd.eq('000852')&raw.Chgsmp01.eq('2014-12-16')].to_dict(orient='records')],
        'applied':corrected.attrs['historical_acceptance_policy'],'bindings':active_bindings,'official_bound_rows':len(active_bindings),
        'initial_rosters_verified':False,'raw_rows_unchanged':True,'full_pit_certified':False,
        'scope_note':'Prelaunch is based on effective membership date, not merely announcement date. Initial roster announcement before index launch is not discarded if its effect is on/after launch.'})
    write('summary.json',{'price_comparison':{'total':len(prices),'accepted_within_3pct':sum(r['result']['accepted'] for r in prices),'limit_conflicts_still_blocked':305},
        'original_index_scope':original_counts,'applied':corrected.attrs['historical_acceptance_policy'],'official_bound_rows':len(active_bindings),
        'full_pit_certified':False,'initial_rosters_verified':False})
    print(json.dumps(read(OUT/'summary.json'),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
