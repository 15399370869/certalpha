"""Verify the active identity mapping with real production membership and PIT calls."""
from pathlib import Path
import argparse,json,hashlib,sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha import csmar_loader as loader
from certalpha.pit_data import get_panel
from certalpha.universe_coverage import load_snapshot


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    def save(n,x):(out/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8')
    root=loader.CSMAR_DIR/'universe_snapshots'
    protected=json.loads((ROOT/'certalpha_runs/security_identity_601313_20261103_v1/protected_inputs_before.json').read_text(encoding='utf8'))
    bound={str(p):sha(p) for p in list((root/'identity_v1').rglob('*')) if p.is_file()}
    bound.update({str(p):sha(p) for p in [root/'active_registry_v4.json',ROOT/'certalpha/universe_coverage.py',ROOT/'certalpha/pit_data.py',ROOT/'certalpha/csmar_loader.py']})
    raw=loader._load_table('IDX_Samples')
    calendar=loader._load_table('IDX_Idxtrd',year_lo=2015,year_hi=2016)
    dates=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.Indexcd.eq('000300'),'Idxtrd01']).unique()).sort_values()
    full=loader.universe_mask_from_events(dates,None,'000852')
    audit=full.attrs['universe_coverage'];save('production_coverage.json',audit)
    pd.DataFrame(audit['daily']).to_csv(out/'daily_membership.csv',index=False,encoding='utf-8-sig')
    original_seed=json.loads((root/'accepted_v3/000852_2014-12-31.json').read_text(encoding='utf8'))
    # Preserve the old seed's own column universe, including the obsolete identifier.
    old=loader.universe_mask_from_events(dates,None,'000852',snapshot=original_seed)
    refs=json.loads((root/'identity_v1/sources/reference_snapshots_2016.json').read_text(encoding='utf8'))['snapshots']
    endpoints=[]
    for ref in refs:
        day=ref['date'];expected=set(ref['members']);actual=set(full.columns[full.loc[day]])
        endpoints.append({'date':day,'reference_count':len(expected),'actual_count':len(actual),
                          'only_replay':sorted(actual-expected),'only_reference':sorted(expected-actual),
                          'status':'PASS' if actual==expected else 'FAIL','reference_transformed':False})
    probes=[];original=loader._load_table
    for cut in ['2016-06-08','2016-06-13','2016-12-12']:
        prefix=full.loc[:cut]
        for mode in ['truncate','future_code_perturbation']:
            def source(name,*args,**kwargs):
                if name=='IDX_Samples':
                    frame=raw.copy()
                    if mode=='truncate':return frame[frame.Chgsmp01.le(cut)].copy()
                    frame.loc[frame.Chgsmp01.gt(cut),'Chgsmp02']='999999'
                    return frame
                return original(name,*args,**kwargs)
            loader._load_table=source
            try:
                observed=loader.universe_mask_from_events(prefix.index,full.columns,'000852')
                pd.testing.assert_frame_equal(observed,prefix,check_flags=False)
                probes.append({'cut':cut,'mode':mode,'status':'PASS','scope':'membership on fixed columns and unchanged source snapshots/master only'})
            finally:loader._load_table=original
    calls=[]
    for start,end in [('2016-06-08','2016-06-15'),('2016-11-30','2016-12-01'),('2016-12-29','2016-12-30')]:
        result=get_panel(['universe_member'],'zz1000',start,end,asof_rule='after_close',adjustment='raw')
        members=result.data['universe_member'];coverage=result.metadata['universe_coverage']
        calls.append({'start':start,'end':end,'membership_complete':coverage['membership_complete'],
                      'daily_counts':{str(d.date()):int(n) for d,n in members.sum(axis=1).items()},
                      'focus_601313':{str(d.date()):bool(n) for d,n in members['601313'].items()} if '601313' in members else 'not in this query',
                      'query_hash':result.metadata['query_hash'],'pit_version':result.metadata['pit_data_version'],
                      'active_registry_version':coverage['initial_snapshot'].get('active_registry_version'),
                      'mapping_sha256':coverage['initial_snapshot'].get('identity_normalization',{}).get('mapping_sha256')})
    changed=[p for p,h in protected.items() if sha(ROOT/p)!=h]
    binding_changed=[p for p,h in bound.items() if sha(Path(p))!=h]
    passed=(audit['membership_complete'] and len(dates)==488 and full.sum(axis=1).eq(1000).all()
            and all(x['status']=='PASS' for x in endpoints+probes)
            and all(c['membership_complete'] and all(v==1000 for v in c['daily_counts'].values()) for c in calls)
            and not changed and not binding_changed)
    report={'status':'PASS' if passed else 'FAIL','scope':'2015-01-05 through 2016-12-30 source-bound CSI1000 membership replay only',
            'trading_days':len(dates),'event_errors':audit['event_integrity_errors'],
            'baseline':{'membership_complete':old.attrs['universe_coverage']['membership_complete'],
                        'cardinality_failed_days':sum(d['reconstructed_members']!=1000 for d in old.attrs['universe_coverage']['daily'])},
            'endpoints':endpoints,'probes':probes,'pit_calls':calls,
            'protected_inputs_changed':changed,'bindings_changed_during_run':binding_changed,'bindings':bound,
            'replay_script_sha256':sha(Path(__file__)),
            'june_exact_independent_before_after_rosters_verified':False,
            'historical_publication_verified':False,'all_fields_pit_certified':False,
            'tradability_or_profitability_certified':False}
    save('report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='bindings'},ensure_ascii=False),flush=True)
    if not passed:raise RuntimeError('identity production replay failed; see report')


if __name__=='__main__':main()
