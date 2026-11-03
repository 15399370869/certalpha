"""prepare/check/execute a fully bound exploratory campaign; prepare never scores candidates."""
from pathlib import Path
import argparse,json,sys,shutil,platform,importlib.metadata,zipfile
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.frozen_multifactor_activity import sha
from certalpha.baseline_validation import code_inventory

def write(p,obj):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False,default=str)
def versions():return {k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','scikit-learn','pyarrow']}
def prepare(args):
    import pandas as pd
    from certalpha.pit_data import get_panel,get_corporate_actions
    from certalpha.portfolio_execution import REQUIRED_FIELDS
    draft=json.loads(args.draft.read_text(encoding='utf-8'));benchdir=args.benchmark.resolve()
    bm=json.loads((benchdir/'benchmark_binding.json').read_text(encoding='utf-8'))
    if bm['status']!='VERIFIED_OFFICIAL_SERIES' or bm['code']!='H00300':raise ValueError('Benchmark unverified')
    for rel,h in bm['files'].items():
        if sha(benchdir/rel)!=h:raise ValueError('Benchmark source drift')
    out=args.directory.resolve();out.mkdir(parents=True,exist_ok=False)
    for name in ['H00300_validated.csv','benchmark_binding.json','H00300_raw.bin','000300_raw.bin','H00300_request.json','000300_request.json']:
        shutil.copy2(benchdir/name,out/name)
    before=code_inventory(ROOT)
    print('Preparing frozen raw CSMAR inputs; no candidate computation',flush=True)
    pit=get_panel(fields=sorted(REQUIRED_FIELDS|{'limit_status_known'}),availability_lag=0,**draft['query'])
    panel=pit.data;panel.to_parquet(out/'panel.parquet')
    actions=get_corporate_actions(codes=panel['close'].columns,start=draft['query']['start'],end=draft['query']['end'])
    write(out/'corporate_actions.json',actions);write(out/'data_provenance.json',pit.metadata)
    src=ROOT/'certalpha_runs/multifactor_pilot_20261028/v2'
    shutil.copy2(src/'execution_registry.json',out/'execution_registry.json')
    if sha(out/'execution_registry.json')!=draft['protocol_registry_sha256']:raise ValueError('Protocol identity mismatch')
    if before!=code_inventory(ROOT):raise ValueError('Code drift during prepare')
    with zipfile.ZipFile(out/'source_snapshot.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for rel in before['files']:z.write(ROOT/rel,rel)
    inputs={p.name:sha(p) for p in out.iterdir() if p.is_file()}
    contract={**draft,'schema':'certalpha.executable-multifactor-activity/v2','campaign_id':draft['campaign_id']+'_executable_v2',
        'supersedes_draft_sha256':sha(args.draft),'status':'FROZEN_NOT_EXECUTED','inputs':inputs,
        'implementation':before,'python_version':platform.python_version(),'dependencies':versions(),
        'execution_gate':'BOUND_INPUTS_AND_CODE_REQUIRED; EXPLICIT_EXECUTE_ONLY',
        'strict_total_return_index_gate':'OFFICIAL_H00300_CALENDAR_AND_FIRST_OPEN_VERIFIED',
        'benchmark_comparison':bm['comparison_label'],'remaining_benchmark_mismatches':bm['remaining_mismatches'],
        'joint_eligibility':'all six factors finite at decision time; common across eight methods; independent of labels',
        'warmup_rule':'63-session momentum may lack early training rows; preserve dates and missingness, no backfill',
        'failure_rule_details':{'primary_base_scenario':'base','strict_positive':True,
            'fold_return':'continuous account equity change over each frozen fold, no reset'},
        'return_record_scope':'six raw IC series and 24 combination net return series; no standalone new-candidate strategy return claim',
        'freeze_scope':'executable historical development activity only, not a confirmation contract',
        'prepared_at':datetime.now(timezone.utc).isoformat()}
    write(out/'contract.json',contract)
    (out/'contract.sha256').write_text(sha(out/'contract.json'),encoding='ascii')
    print(json.dumps({'prepared':str(out),'contract_sha256':sha(out/'contract.json'),'candidate_results_read':False}),flush=True)

def check(directory,expected):
    d=directory.resolve();digest=sha(d/'contract.json')
    if not expected or digest!=expected:raise ValueError('Explicit contract hash mismatch')
    c=json.loads((d/'contract.json').read_text(encoding='utf-8'))
    if c['implementation']!=code_inventory(ROOT):raise ValueError('Local implementation drift')
    if c['dependencies']!=versions() or c['python_version']!=platform.python_version():raise ValueError('Environment version drift')
    for name,h in c['inputs'].items():
        p=(d/name).resolve()
        if not p.is_relative_to(d) or sha(p)!=h:raise ValueError('Frozen input drift: '+name)
    return c

def execute(args):
    import numpy as np,pandas as pd
    from certalpha.frozen_multifactor_activity import features_for_roster,combination_signals
    from certalpha.portfolio_execution import safe_portfolio_execution
    from certalpha.prescreen import daily_rank_ic
    from certalpha.trade_journal import validate_journal
    c=check(args.directory,args.contract_sha);d=args.directory.resolve();out=d/'results'
    # Shape/calendar readiness is repeatable and does not compute a factor or score.
    panel=pd.read_parquet(d/'panel.parquet');bm=pd.read_csv(d/'H00300_validated.csv')
    if len(panel)<260 or panel.index.has_duplicates or len(bm)!=194:raise ValueError('Input readiness insufficient')
    if out.exists():raise ValueError('Activity already attempted; preserve results/failure and use explicit audited recovery, not a fresh run')
    out.mkdir();write(out/'access.json',{'contract_sha256':args.contract_sha,'started_at':datetime.now(timezone.utc).isoformat()})
    try:
        features,joint=features_for_roster(panel,c['candidates'])
        ix=panel.index[(panel.index>=c['common_start'])&(panel.index<=c['common_end'])]
        features={k:f.loc[ix] for k,f in features.items()}
        label=(panel['close'].shift(-5)/panel['open'].shift(-1)-1).where(joint).loc[ix]
        for k,f in features.items():f.to_parquet(out/(k+'_outputs.parquet'))
        ic={k:daily_rank_ic(f,label,min_stocks=20).reindex(ix) for k,f in features.items()}
        pd.DataFrame(ic).to_csv(out/'all_candidate_raw_ic.csv')
        signals,folds,fits=combination_signals(features,label,c);write(out/'folds.json',folds)
        first=folds[0]['test_start'];start=panel.index.get_loc(pd.Timestamp(first));execpanel=panel.iloc[start-20:]
        actions=json.loads((d/'corporate_actions.json').read_text(encoding='utf-8'))['rows']
        records=[];matrix={};icmatrix={};counter=0
        for method,signal in signals.items():
            signal=signal.loc[first:];signal.to_parquet(out/(method+'_scores.parquet'))
            icmatrix[method]=daily_rank_ic(signal,label.reindex_like(signal),min_stocks=20).reindex(signal.index)
            for scenario,ref in c['cost_scenarios'].items():
                counter+=1
                if counter>c['max_execution_budget']:raise ValueError('Execution budget exceeded')
                result=safe_portfolio_execution(signal,execpanel,corporate_actions=actions,
                    protocol_ref=ref,protocol_registry_path=str(d/'execution_registry.json'),**c['execution'])
                name=method+'__'+scenario;write(out/(name+'.json'),result)
                row={'configuration':name,'method':method,'scenario':scenario,'status':result['status'],'reason':result.get('reason')}
                if result['status']=='COMPUTED':
                    j=result['trade_journal'];validate_journal(j)
                    active=[x for x in j['daily'] if x['date']>first]
                    matrix[name]=pd.Series({x['date']:x['net_return'] for x in active})
                    row['net_return']=active[-1]['equity_cents']/j['initial_cash_cents']-1
                    row['fold_net_return']=[]
                    for f in folds:
                        rows=[x for x in active if f['test_start']<=x['date']<=f['test_end']]
                        preceding=[x for x in j['daily'] if x['date']<f['test_start']]
                        begin=preceding[-1]['equity_cents'] if preceding else j['initial_cash_cents']
                        row['fold_net_return'].append(rows[-1]['equity_cents']/begin-1 if rows else None)
                else:matrix[name]=pd.Series(dtype=float)
                records.append(row)
        matrix=pd.DataFrame(matrix);matrix.to_csv(out/'all_configuration_net_returns.csv')
        pd.DataFrame(icmatrix).to_csv(out/'all_configuration_raw_ic.csv')
        pd.DataFrame(records).to_csv(out/'all_failures_and_results.csv',index=False)
        check(args.directory,args.contract_sha)
        complete=all(r['status']=='COMPUTED' for r in records)
        rows={r['configuration']:r for r in records};verdicts={}
        for method in c['methods']:
            base=rows[method+'__base'];ref=rows['old_equal_control__base'];stress=rows[method+'__stress'];sref=rows['old_equal_control__stress']
            if any(r['status']!='COMPUTED' for r in (base,ref,stress,sref)):
                verdicts[method]={'status':'CONDITION_INSUFFICIENT'};continue
            delta=base['net_return']-ref['net_return'];sd=stress['net_return']-sref['net_return']
            fd=[x-y for x,y in zip(base['fold_net_return'],ref['fold_net_return'])]
            failed=[]
            if delta<=0:failed.append('nonpositive_increment')
            if base['net_return']<=0:failed.append('nonpositive_net_return')
            if sum(x<=0 for x in fd)>=2:failed.append('majority_fold_increment_nonpositive')
            if sd<=0:failed.append('stress_increment_nonpositive')
            verdicts[method]={'status':'EXPLORATORY_RULE_PASS' if not failed else 'EXPLORATORY_RULE_FAIL',
                'failed':failed,'delta_u':delta,'stress_delta_u':sd,'fold_delta_u':fd,'independent_acceptance':False}
        index_total=float(bm.equity_next_open.iloc[-1]-1)
        write(out/'report.json',{'status':'COMPLETED' if complete else 'CONDITION_INSUFFICIENT',
            'physical_executions':counter,'inner_fits':fits,'verdicts':verdicts,'total_return_index':index_total,
            'net_minus_gross_index':{r['configuration']:r.get('net_return',np.nan)-index_total for r in records if r['status']=='COMPUTED'},
            'independent_evaluation':False,'model_release_allowed':False})
    except Exception as exc:
        write(out/'failure.json',{'status':'TECHNICAL_FAILURE_RETAINED','error_type':type(exc).__name__,'message':str(exc),'contract_sha256':args.contract_sha})
        raise

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','check','execute']);p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--draft',type=Path);p.add_argument('--benchmark',type=Path);p.add_argument('--contract-sha');a=p.parse_args()
    if a.mode=='prepare':prepare(a)
    elif a.mode=='check':check(a.directory,a.contract_sha);print('READY_BOUND_NOT_EXECUTED')
    else:execute(a)
if __name__=='__main__':main()
