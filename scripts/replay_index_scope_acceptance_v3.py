"""Read-only production membership replay with explicitly bounded acceptance."""
from pathlib import Path
import sys,json,hashlib,datetime,argparse
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha import csmar_loader as loader
from certalpha.historical_acceptance_policy import apply_index_policy,POLICY
from certalpha.universe_coverage import load_snapshot
BASE=ROOT/'certalpha_runs/index_scope_acceptance_20261103_v3'
OUT=BASE
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8')
def main():
 global OUT
 ap=argparse.ArgumentParser();ap.add_argument('--run-id',required=True);args=ap.parse_args()
 if not args.run_id.replace('_','').replace('-','').isalnum():raise ValueError('invalid run id')
 OUT=BASE/args.run_id;OUT.mkdir(exist_ok=False)
 code_names=['historical_acceptance_policy.py','universe_coverage.py','csmar_loader.py','pit_data.py']
 code_before={n:sha(ROOT/'certalpha'/n) for n in code_names}
 if (OUT/'production_replay.json').exists():raise FileExistsError('preserve prior run; use a new run directory/version')
 raw=loader._load_table('IDX_Samples');master=loader._load_table('AF_Co')
 calendar=loader._load_table('IDX_Idxtrd',year_lo=2012,year_hi=2016)
 calendar=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.Indexcd.eq('000300'),'Idxtrd01']).unique()).sort_values()
 corrected,detail=apply_index_policy(raw[raw.Indexcd.isin(['000300','000852'])&raw.Chgsmp01.between('2012-01-01','2016-12-31')],master)
 corrected.to_csv(OUT/'accepted_index_events_v3.csv',index=False,encoding='utf-8-sig');detail.to_csv(OUT/'event_scope_v3.csv',index=False,encoding='utf-8-sig')
 cases=[];masks={}
 for idx,start in [('000300','2012-01-04'),('000852','2015-01-05')]:
  dates=calendar[calendar>=start];mask=loader.universe_mask_from_events(dates,None,index_code=idx);audit=mask.attrs['universe_coverage'];masks[idx]=mask
  daily=pd.DataFrame(audit['daily']);daily.to_csv(OUT/f'{idx}_daily_membership.csv',index=False,encoding='utf-8-sig')
  expected=300 if idx=='000300' else 1000
  failures=daily[(daily.reconstructed_members!=expected)|(daily.panel_members!=expected)]
  event_errors=audit.get('event_integrity_errors',[])
  first_error=min((e['date'] for e in event_errors),default='9999-12-31')
  valid=daily[(daily.reconstructed_members==expected)&(daily.panel_members==expected)&(daily.date<first_error)]
  ranges=[]
  for _,block in daily.assign(ok=daily.date.isin(valid.date)).groupby((daily.date.isin(valid.date)!=daily.date.isin(valid.date).shift()).cumsum()):
   ranges.append({'start':block.date.iloc[0],'end':block.date.iloc[-1],'trading_days':len(block),'status':'PASS' if block.ok.all() else 'FAIL'})
  cases.append({'index_code':idx,'start':str(dates[0].date()),'end':str(dates[-1].date()),'trading_days':len(dates),'expected_members':expected,'min_members':int(mask.sum(axis=1).min()),'max_members':int(mask.sum(axis=1).max()),'cardinality_failed_days':len(failures),'status':'PASS' if audit['membership_complete'] else 'FAIL','checked_subranges':ranges,'event_integrity_errors':event_errors,'scope':'membership replay on frozen source calendar only; not trading/financial/whole-PIT certification','source_snapshot':audit['initial_snapshot'],'source_policy':audit['source_policy'],'unknown_listing_rows_retained':audit['source_policy']['exclusions']['unknown_listing_rows_retained'],'historical_publication_verified':audit['historical_publication_verified']})
  print(json.dumps({k:v for k,v in cases[-1].items() if k not in ['source_snapshot','source_policy']},ensure_ascii=False),flush=True)
 # Independent endpoint: the full hs300 call started in 2012 and used the 2011 seed.
 anchor=load_snapshot(loader.CSMAR_DIR/'universe_snapshots','000300','2015-01-01')
 actual=set(masks['000300'].columns[masks['000300'].loc['2014-12-31']]);reference=set(anchor['members'])
 endpoint={'date':'2014-12-31','index':'000300','replayed':len(actual),'reference':len(reference),'only_replay':sorted(actual-reference),'only_reference':sorted(reference-actual),'status':'PASS' if actual==reference else 'FAIL'}
 probes=[];original=loader._load_table
 for idx,cut in [('000300','2013-09-18'),('000300','2015-01-26'),('000300','2015-12-30'),('000852','2015-06-15'),('000852','2015-12-14')]:
  full=masks[idx];dates=full.index[full.index<=cut];expected=full.loc[dates]
  for mode in ['truncate','future_code_perturbation']:
   def source(name,*args,**kwargs):
    if name=='IDX_Samples':
     frame=raw.copy()
     if mode=='truncate':return frame[frame.Chgsmp01.le(cut)].copy()
     # Preserve fixed original-source rulings; perturb all later non-ruling events.
     future=frame.Chgsmp01.gt(max(cut,'2014-12-16'));frame.loc[future,'Chgsmp02']='999999';return frame
    if name=='AF_Co':return master.copy()
    return original(name,*args,**kwargs)
   loader._load_table=source
   try:
    observed=loader.universe_mask_from_events(dates,full.columns,index_code=idx)
    pd.testing.assert_frame_equal(observed,expected,check_flags=False)
    probes.append({'index':idx,'cut':cut,'mode':mode,'status':'PASS','scope':'membership values on fixed columns and unchanged listing master; not full model/data pipeline'})
    print(json.dumps(probes[-1]),flush=True)
   finally:loader._load_table=original
 # Directly exercise shared PIT entry points; bind returned query identity.
 from certalpha.pit_data import get_panel
 pit_calls=[]
 for pool,start,end,code in [('hs300','2013-09-17','2013-09-23','000333'),('hs300','2015-01-23','2015-01-27','000166'),('zz1000','2015-01-05','2015-01-09',None)]:
  try:
   result=get_panel(['universe_member'],pool,start,end,asof_rule='after_close',adjustment='raw')
   data=result.data['universe_member'];metadata=result.metadata
   pit_calls.append({'universe':pool,'start':start,'end':end,'status':'PASS','query_hash':metadata['query_hash'],'pit_data_version':metadata['pit_data_version'],'daily_counts':{str(d.date()):int(v) for d,v in data.sum(axis=1).items()},'focus_code':code,'focus_membership':{str(d.date()):bool(v) for d,v in data[code].items()} if code else None,'scope':'production get_panel universe_member only; raw adjustment; after_close'})
  except Exception as exc:pit_calls.append({'universe':pool,'start':start,'end':end,'status':'BLOCKED','error':type(exc).__name__+': '+str(exc)})
  print(json.dumps(pit_calls[-1],ensure_ascii=False),flush=True)
 # No direct seed is allowed to backfill the launch interval from a later anchor.
 pre=load_snapshot(loader.CSMAR_DIR/'universe_snapshots','000852','2014-10-17')
 inputs=[]
 for table in ['IDX_Samples','AF_Co','IDX_Idxtrd']:
  for p in sorted((loader.CSMAR_DIR/table).glob('*.parquet')):
   if table=='IDX_Idxtrd' and p.name[:4] not in {str(y) for y in range(2012,2017)}:continue
   inputs.append({'path':str(p.relative_to(ROOT)),'sha256':sha(p)})
 before=json.loads((BASE/'before_hashes.json').read_text());changed=[name for name,digest in before.items() if sha(ROOT/name)!=digest]
 code_after={n:sha(ROOT/'certalpha'/n) for n in code_names}
 report={'schema':'scoped-index-acceptance/v3','cases':cases,'independent_endpoint_check':endpoint,'probes':probes,'pit_calls':pit_calls,'launch_interval':{'index':'000852','start':'2014-10-17','end':'2014-12-30','status':'NOT_ACCEPTED_DIRECT_SNAPSHOT','future_seed_loaded':pre is not None},'event_exclusions':corrected.attrs['historical_acceptance_policy']['exclusions'],'inputs':inputs,'policy_sha256':sha(POLICY),'code_hashes':code_after,'code_unchanged_during_run':code_before==code_after,'original_inputs_changed':changed,'all_fields_pit_certified':False,'original_announcement_required':False}
 write('production_replay.json',report)
 if changed or code_before!=code_after or pre is not None or endpoint['status']!='PASS' or any(c['status']!='PASS' for c in cases):raise RuntimeError('full requested range acceptance failed; exact passing subranges and failure evidence retained')
if __name__=='__main__':main()
