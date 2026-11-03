"""Frozen development confirmation under floor/ceil simulation assumptions."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime,timezone,timedelta
from zoneinfo import ZoneInfo
import json
from pathlib import Path
import pandas as pd
from certalpha.daily_sim_campaign import verified,save_new,sha,scores
from certalpha.csmar_loader import CSMAR_DIR
from certalpha.csmar_settlement import require_settlement_rows
from certalpha.portfolio_execution import run_portfolio_execution
from certalpha.strict_execution_inputs import compare_execution_journals
from certalpha.trade_journal import validate_journal
from certalpha.evaluation_protocol import content_hash

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030'
OLD=ROOT/'certalpha_runs/daily_sim_forward_20261030/v1'
OUT=BASE/'fractional_simulation_v1'

def pair(task):
    mode,stress=task;contract=verified(OUT/'contract.json')
    panel=pd.read_parquet(OUT/'panel.parquet');actions=verified(OUT/'actions.json')['rows']
    design=verified(OLD/'design.json');results=[];journals={}
    registry=OUT/(mode+'_registry.json')
    for ident in ['baseline',*contract['candidate_ids']]:
        try:
            signal=pd.read_parquet(OUT/(ident+'_scores.parquet'))
            result=run_portfolio_execution(signal,panel,corporate_actions=actions,
                protocol_registry_path=str(registry),top_n=30,capital_cny=1000000.,rebalance_days=5,
                participation_rate=.01,daily_stress=design['assumptions'][stress])
            journal=result['trade_journal'];validate_journal(journal)
            with (OUT/(mode+'_'+stress+'_'+ident+'_journal.json')).open('x',encoding='utf8') as f:
                json.dump(journal,f,ensure_ascii=False,allow_nan=False)
            journals[ident]=journal
            record={'rounding':mode,'stress':stress,'candidate':ident,'status':'COMPUTED',
                'net_return':journal['daily'][-1]['equity_cents']/journal['initial_cash_cents']-1}
            if ident!='baseline' and 'baseline' in journals:
                record.update(compare_execution_journals(journal,journals['baseline']))
            results.append(record)
            print(mode,stress,ident,'COMPUTED',flush=True)
        except Exception as exc:
            results.append({'rounding':mode,'stress':stress,'candidate':ident,'status':'INSUFFICIENT','error':str(exc)})
            print(mode,stress,ident,'INSUFFICIENT',str(exc),flush=True)
    save_new(OUT/(mode+'_'+stress+'_results.json'),{'results':results})
    return results

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    design=verified(OLD/'design.json');shortlist=verified(OLD/'screen.json')['preliminary_shortlist']
    package_path=BASE/'precision_resolution_v2/strict_package.json'
    package=verified(package_path);actions=require_settlement_rows(package)
    start,end=design['development_screen']['start'],design['development_screen']['end']
    selected=[r for r in actions if r['record_date']>=start and r['ex_date']<=end]
    save_new(OUT/'actions.json',{'rows':selected,'package_sha256':sha(package_path),
        'excluded_prior_ex_date_rows':len(actions)-len(selected),'initial_inventory':'empty'})
    base_registry=json.loads((OLD/'execution_registry.json').read_text(encoding='utf8'))
    now=datetime.now(timezone.utc)
    for mode in ('floor','ceil'):
        registry=deepcopy(base_registry)
        proto=deepcopy(next(x for x in registry['protocols'] if x['protocol_id']=='portfolio_daily_sim_forward'))
        proto.update(protocol_id='portfolio_daily_sim_fractional_'+mode,protocol_version='1.0.0',
            fractional_share_policy=mode,registered_at_utc=now.isoformat(),
            description='Daily simulation, per-event total additional shares '+mode+'; actual shareholder allocation unobserved')
        registry['protocols'].append(proto);registry['defaults']['portfolio']=proto['protocol_id']+'@1.0.0'
        with (OUT/(mode+'_registry.json')).open('x',encoding='utf8') as f:json.dump(registry,f,ensure_ascii=False,indent=2)
    source=ROOT/'certalpha_runs/remaining_conditions_20261029/prefix_v4/raw_panel.parquet'
    panel=pd.read_parquet(source);coverage=panel.attrs['universe_coverage'];panel.attrs.clear()
    scoremap={'baseline':scores(panel,design['baseline']),
        **{x['id']:scores(panel,x) for x in design['search_roster'] if x['id'] in shortlist}}
    for ident,signal in scoremap.items():signal.loc[start:end].to_parquet(OUT/(ident+'_scores.parquet'))
    panel=panel.loc[start:end].copy();codes=panel['close'].columns
    rawfiles=sorted((Path(CSMAR_DIR)/'TRD_Dalyr').glob('202[23]_p*.parquet'))
    raw=pd.concat([pd.read_parquet(p,columns=['Stkcd','Trddt','LimitUp','LimitDown','PreClosePrice']) for p in rawfiles],ignore_index=True)
    raw['date']=pd.to_datetime(raw.Trddt);raw=raw[raw.Stkcd.isin(codes)&raw.date.between(panel.index.min(),panel.index.max())]
    if raw.duplicated(['date','Stkcd']).any():raise ValueError('duplicate source rows')
    extras=[]
    for name,col in [('price_limit_up','LimitUp'),('price_limit_down','LimitDown'),('opening_reference_price','PreClosePrice')]:
        wide=raw.pivot(index='date',columns='Stkcd',values=col).reindex(index=panel.index,columns=codes)
        wide.columns=pd.MultiIndex.from_product([[name],codes],names=panel.columns.names);extras.append(wide)
    panel=pd.concat([panel,*extras],axis=1)
    panel.attrs['universe_coverage']={'membership_complete':coverage.get('membership_complete'),
        'status':coverage.get('status'),'full_coverage_sha256':content_hash(coverage)}
    panel.to_parquet(OUT/'panel.parquet')
    contract={'schema':'certalpha.fractional-daily-simulation/v1','registered_at_utc':now.isoformat(),
        'prospective_effective_not_before':(now.astimezone(ZoneInfo('Asia/Shanghai')).date()+timedelta(days=1)).isoformat(),
        'development_interval':[start,end],'development_replay_reannotated_after_protocol_change':True,
        'baseline':design['baseline'],'candidate_ids':shortlist,'modes':['floor','ceil'],
        'rounding_unit':'total additional shares per account and implemented event, bonus plus transfer; no rounding existing shares',
        'residual':'rational remainder and ex-date reference-price theoretical value; never cash credit',
        'sensitivity_rule':'max absolute daily equity spread <= 1bp of initial capital for each strategy in each cost scenario; delta U spread <= 1bp',
        'sensitivity_threshold_bps':1.,'acceptance':'net return >0 and delta U >0 in all four combinations, plus sensitivity rule',
        'not_a_proven_global_pathwise_return_bound':True,'cash_basis':'gross dividends, after trading costs, before investor-specific dividend tax',
        'exact_account_replay':{'300015':'KNOWN_EXTERNAL_DEPENDENCY_PUBLIC_SOURCES_INSUFFICIENT',
            'needed':'actual account settlement allocation or full shareholder allocation result','no_more_announcement_search_needed':True},
        'formal_forward_result':None,'independent_historical_validation':False,'old_contracts_modified':False,
        'files_sha256':{str(p.resolve()):sha(p) for p in [source,package_path,*rawfiles,*OUT.glob('*registry.json'),OUT/'actions.json',OUT/'panel.parquet',*OUT.glob('*_scores.parquet')]},
        'code_sha256':{str(p.resolve()):sha(p) for p in [*sorted((ROOT/'certalpha').glob('*.py')),Path(__file__)]}}
    save_new(OUT/'contract.json',contract)
    all_results=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(pair,[(m,s) for m in ('floor','ceil') for s in ('primary_stress','secondary_stress')]):all_results.extend(result)
    sensitivity=[]
    for stress in ('primary_stress','secondary_stress'):
        for ident in ['baseline',*shortlist]:
            paths=[OUT/(mode+'_'+stress+'_'+ident+'_journal.json') for mode in ('floor','ceil')]
            if not all(p.exists() for p in paths):continue
            a,b=[json.loads(p.read_text(encoding='utf8')) for p in paths]
            validate_journal(a);validate_journal(b)
            if a['dates']!=b['dates']:raise ValueError('sensitivity calendars differ')
            spread=max(abs(x['equity_cents']-y['equity_cents']) for x,y in zip(a['daily'],b['daily']))/a['initial_cash_cents']*1e4
            sensitivity.append({'stress':stress,'candidate':ident,'max_daily_equity_spread_bps':spread,
                'terminal_return_spread_bps':abs(a['daily'][-1]['equity_cents']-b['daily'][-1]['equity_cents'])/a['initial_cash_cents']*1e4,
                'passed_1bp':spread<=1})
    qualified=[]
    for ident in shortlist:
        r=[x for x in all_results if x['candidate']==ident]
        sens=[x for x in sensitivity if x['candidate'] in ('baseline',ident)]
        differences=[abs(next((x.get('delta_u',float('inf')) for x in r if x['stress']==s and x['rounding']=='floor'),float('inf'))-
                         next((x.get('delta_u',-float('inf')) for x in r if x['stress']==s and x['rounding']=='ceil'),-float('inf')))*1e4 for s in ('primary_stress','secondary_stress')]
        if len(r)==4 and all(x.get('net_return',-1)>0 and x.get('delta_u',-1)>0 for x in r) and len(sens)==4 and all(x['passed_1bp'] for x in sens) and max(differences)<=1:qualified.append(ident)
    for name,digest in {**contract['files_sha256'],**contract['code_sha256']}.items():
        if sha(name)!=digest:raise ValueError('frozen input/code changed during run: '+name)
    save_new(OUT/'comparison.json',{'results':all_results,'sensitivity':sensitivity,'qualified_ids':qualified,
        'formal_delta_u':None,'development_only':True,'protocol_sha256':sha(OUT/'contract.json')})
    print('COMPLETE qualified:',qualified,flush=True)

if __name__=='__main__':main()
