"""Execute a frozen, bounded, explicitly developmental multifactor campaign."""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import hashlib,json,time
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from certalpha.multifactor_pilot import METHODS,factor_features,build_signals
from certalpha.pit_data import get_panel,get_corporate_actions
from certalpha.portfolio_execution import REQUIRED_FIELDS,safe_portfolio_execution
from certalpha.portfolio_evaluation import performance,EvaluationPolicy
from certalpha.prescreen import daily_rank_ic
from certalpha.evaluation_protocol import load_registry,get_protocol,content_hash
from certalpha.baseline_validation import code_inventory


def write(path,value):
    with path.open('x',encoding='utf-8') as f: json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False,default=str)


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    parents=['ws_20261027_133928_45b5e4','ws_20261027_133929_c6aebf']
    expressions=['rank(-ts_delta(close,5)*ts_delta(volume,5))','rank(ts_delta(volume,10))-rank(ts_delta(close,10))']
    bindings=[]
    for ident,expected in zip(parents,expressions):
        p=ROOT/'certalpha_runs/workspace'/ident/'report_snapshot.json'
        doc=json.loads(p.read_text(encoding='utf-8'))
        if doc['factor']['expression']!=expected: raise ValueError('候选公式身份变化')
        bindings.append({'run_id':ident,'source':str(p),'sha256':sha(p),'expression':expected})
    base_ref='portfolio_execution@6.0.0'; base=get_protocol(base_ref); registry=load_registry(); refs={'base':base_ref}
    for name,mult in [('high',1.5),('stress',2.)]:
        p=deepcopy(base); p.update(protocol_id=f'multifactor_cost_{name}_20261028',protocol_version='1.0.0')
        for key in ('commission_bps','minimum_commission_cny','half_spread_bps_per_edge',
                    'residual_slippage_bps_per_edge','impact_k','impact_cap_bps'): p['cost_model'][key]*=mult
        refs[name]=p['protocol_id']+'@1.0.0'; registry['protocols'].append(p)
    reg_path=out/'execution_registry.json'; write(reg_path,registry)
    plan={'schema':'certalpha.multifactor-pilot/v1','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'EXPLORATORY_DEVELOPMENT','independent_evaluation':False,
        'prior_exposure':'Candidates were proposed and screened using this development history; outer folds are process diagnostics, not independent evidence.',
        'parents':bindings,'query':{'universe':'hs300','start':'2021-11-01','end':'2023-08-31',
            'asof_rule':'after_close','adjustment':'csmar_total_return'},
        'common_start':'2022-01-18','common_end':'2023-08-31','directions':[1,1],
        'preprocessing':'Historical membership applied before each cross-sectional rank; joint finite eligibility without labels; percentile rank*2-1; no temporal fitting or neutralization.',
        'label':'adjusted_close(t+5)/adjusted_open(t+1)-1, training target cross-section rank*2-1',
        'outer':{'initial_train_sessions':200,'folds':3,'horizon':5,'additional_pre_test_gap':5},
        'inner':{'folds':3,'alphas':[.1,1.,10.],'reward':'mean_inner_RankIC - .5*(mean-worst) - .25*fold_std','tie_break':'smallest alpha'},
        'dedup':{'threshold':.7,'metric':'training mean absolute daily rank correlation','priority':['repair','divergence']},
        'execution':{'top_n':30,'rebalance_days':5,'capital_cny':50000000.,'participation_rate':.05},
        'method_budget':list(METHODS),'execution_budget':15,'cost_scenarios':refs,
        'execution_warmup_sessions':20,'metric_window':'Cash-only 20-session execution context excluded from reported performance ratios; retained in raw journals.',
        'no_post_result_selection':True,'code_inventory':code_inventory(ROOT),
        'registry_sha256':sha(reg_path),
        'claim_boundary':'Exploratory simulation only; no independent profitability, whole-chain no-lookahead or opening fill certification.'}
    write(out/'00_frozen_plan.json',plan)
    print('[1/5] plan frozen; loading PIT development panel',flush=True)
    pit=get_panel(fields=sorted(REQUIRED_FIELDS|{'limit_status_known'}),availability_lag=0,**plan['query'])
    panel=pit.data; features,joint=factor_features(panel)
    ix=panel.index[(panel.index>=plan['common_start'])&(panel.index<=plan['common_end'])]
    features={k:f.loc[ix] for k,f in features.items()}
    label=(panel['close'].shift(-5)/panel['open'].shift(-1)-1).where(joint).loc[ix]
    print(f'[2/5] {len(ix)} sessions x {len(label.columns)} securities; nested selection',flush=True)
    signals,folds=build_signals(features,label)
    write(out/'fold_manifest.json',folds); write(out/'data_provenance.json',pit.metadata)
    first=pd.Timestamp(folds[0]['test_start'])
    first_pos=panel.index.get_loc(first)
    execution_panel=panel.iloc[first_pos-20:]
    # First row is the signal date; initial cash is valued before next-open entry.
    actions=get_corporate_actions(codes=label.columns,start=str(execution_panel.index[0].date()),end=plan['common_end'])
    write(out/'corporate_actions.json',actions)
    execution_panel.to_parquet(out/'execution_panel.parquet')
    for name,f in features.items(): f.to_parquet(out/f'feature_{name}.parquet')
    signal_dir=out/'signals'; signal_dir.mkdir(); executions=out/'executions'; executions.mkdir()
    rows=[]; daily_records=[]; alias_checks=[]
    for method,signal in signals.items():
        signal=signal.loc[first:]; signal.to_parquet(signal_dir/f'{method}.parquet')
        daily=daily_rank_ic(signal,label.reindex_like(signal),min_stocks=20).reindex(signal.index)
        fold_ic=[]
        for fold in folds:
            s=daily.loc[fold['test_start']:fold['test_end']].dropna()
            fold_ic.append(float(s.mean()) if len(s) else None)
        for day,value in daily.items(): daily_records.append({'method':method,'date':str(day.date()),'rankic':float(value) if np.isfinite(value) else None})
        for scenario,ref in refs.items():
            print(f'[3/5] {method} / {scenario}',flush=True)
            result=safe_portfolio_execution(signal,execution_panel,corporate_actions=actions['rows'],
                protocol_ref=ref,protocol_registry_path=str(reg_path),**plan['execution'])
            filename=f'{method}__{scenario}.json'; write(executions/filename,result)
            summary=result.get('summary') or {}; analytic=result.get('analytics') or {}; g=analytic.get('groups') or {}
            perf={}; active_days=None
            if result['status']=='COMPUTED':
                journal=result['trade_journal']; before=[d for d in journal['daily'] if d['date']<=str(first.date())]
                if any(d['fill_count'] or d['equity_cents']!=journal['initial_cash_cents'] for d in before):
                    raise ValueError('流动性预热区发生交易或现金变化')
                active=[d for d in journal['daily'] if d['date']>str(first.date())]
                perf,_=performance([journal['initial_cash_cents']]+[d['equity_cents'] for d in active],
                    [str(first.date())]+[d['date'] for d in active],EvaluationPolicy())
                active_days=len(active)
            row={'method':method,'scenario':scenario,'status':result['status'],'reason':result.get('reason'),
                'artifact':filename,'artifact_sha256':sha(executions/filename),
                'mean_rankic':float(daily.mean()) if daily.notna().any() else None,
                'icir':float(daily.mean()/daily.std()) if daily.count()>1 and daily.std()>0 else None,
                'fold_rankic':fold_ic,'gross_return':summary.get('gross_return'),'net_return':summary.get('net_return'),
                'turnover_on_initial':summary.get('turnover'),'annualized_turnover':
                    (g.get('trading',{}).get('turnover') or {}).get('value')/active_days*252 if active_days else None,
                'sharpe':(perf.get('risk_adjusted',{}).get('sharpe') or {}).get('value'),
                'max_drawdown':(perf.get('risk',{}).get('max_drawdown') or {}).get('value'),
                'cost_bps':(result.get('cost_detail') or {}).get('total_bps_of_initial_capital'),
                'unfilled_weight':summary.get('unfilled_weight'),'capacity_estimate':summary.get('capacity_estimate')}
            rows.append(row)
    print('[4/5] reconcile paired diagnostics',flush=True)
    for a in METHODS:
        for b in METHODS:
            if a<b and signals[a].equals(signals[b]): alias_checks.append([a,b])
    pd.DataFrame(daily_records).to_csv(out/'daily_rankic.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False)
    base_rows={r['method']:r for r in rows if r['scenario']=='base'}
    pairs=[]
    for name in METHODS:
        for reference in ('A_repair','A_divergence','B_equal'):
            if name==reference: continue
            x,y=base_rows[name],base_rows[reference]
            pairs.append({'method':name,'reference':reference,'net_return_delta':
                x['net_return']-y['net_return'] if x['net_return'] is not None and y['net_return'] is not None else None})
    unchanged=(code_inventory(ROOT)==plan['code_inventory'] and sha(reg_path)==plan['registry_sha256']
        and all(sha(Path(b['source']))==b['sha256'] for b in bindings))
    report={'schema':'certalpha.multifactor-pilot-report/v1','status':'COMPLETED' if unchanged and all(r['status']=='COMPUTED' for r in rows) else 'INCOMPLETE',
        'independent_evaluation':False,'prior_development_exposure':True,'plan_sha256':sha(out/'00_frozen_plan.json'),
        'bindings_unchanged':unchanged,'elapsed_seconds':time.monotonic()-started,'execution_count':len(rows),
        'common_execution_start':str(first.date()),'end':plan['common_end'],'results':rows,'paired_deltas':pairs,
        'identical_signal_methods':alias_checks,'folds':folds,'claim_boundary':plan['claim_boundary']}
    write(out/'report.json',report)
    print('[5/5] '+json.dumps({'status':report['status'],'seconds':report['elapsed_seconds'],'out':str(out)}),flush=True)
    return 0 if report['status']=='COMPLETED' else 2


if __name__=='__main__': raise SystemExit(main())
