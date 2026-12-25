from pathlib import Path
import argparse,hashlib,json,sys
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd
from certalpha.multifactor_attribution import index_reference,cost_attribution
from certalpha.formula_validation import validate_formula

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,o):
    with p.open('x',encoding='utf-8') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    src=ROOT/'certalpha_runs/multifactor_pilot_20261028/v2';out=a.out.resolve()
    v=json.loads((src/'verification.json').read_text(encoding='utf-8'))['artifact_sha256']
    if not all(sha(src/p)==h for p,h in v.items()):raise ValueError('Prior campaign drift')
    index_files=[ROOT/f'data_csmar/IDX_Idxtrd/{y}_p000.parquet' for y in (2022,2023)]
    codefiles=[Path(__file__),ROOT/'certalpha/multifactor_attribution.py']
    bindings={str(p):sha(p) for p in index_files+codefiles}
    out.mkdir(parents=True,exist_ok=False)
    write(out/'00_analysis_plan.json',{'created_at':datetime.now(timezone.utc).isoformat(),
        'source_sha256':v,'new_bindings':bindings,'scope':'POST_RESULT_EXPLORATORY_ATTRIBUTION',
        'benchmark':'000300 CSMAR price index; signal-close and next-open aligned references; no fees; NOT total-return matched',
        'fee_scope':'Additive same-realised-fill decomposition, no strategy optimization'})
    ix=pd.concat([pd.read_parquet(p) for p in index_files]); codes=sorted(ix.Indexcd.astype(str).unique().tolist())
    ix=ix[ix.Indexcd.astype(str).eq('000300')].copy()
    ix.index=pd.to_datetime(ix.Idxtrd01);ix=ix.rename(columns={'Idxtrd02':'open','Idxtrd05':'close'})
    reg=json.loads((src/'execution_registry.json').read_text(encoding='utf-8'));rows=[];daily=[]
    original=json.loads((src/'00_frozen_plan.json').read_text(encoding='utf-8'))
    first=json.loads((src/'report.json').read_text(encoding='utf-8'))['common_execution_start']
    for path in sorted((src/'executions').glob('*.json')):
        d=json.loads(path.read_text(encoding='utf-8'));j=d['trade_journal']
        p=next(p for p in reg['protocols'] if p['protocol_id']+'@'+p['protocol_version']==d['protocol_ref'])
        row=cost_attribution(d,p['cost_model']); dates=[x['date'] for x in j['daily'] if x['date']>first]
        if any(x['equity_cents']!=j['initial_cash_cents'] or x['fill_count'] for x in j['daily'] if x['date']<=first):raise ValueError('Warmup was not cash-only')
        eq=index_reference(ix[['open','close']],first,dates)
        close_reference=ix.loc[pd.Timestamp(dates[-1]),'close']/ix.loc[pd.Timestamp(first),'close']-1
        bm=float(eq.iloc[-1]-1)
        row.update(method=path.stem.split('__')[0],scenario=path.stem.split('__')[1],
            signal_date=first,first_execution_date=dates[0],end_date=dates[-1],sessions=len(dates),
            index_next_open_price_return=bm,index_signal_close_price_return=float(close_reference),
            difference_vs_price_reference=row['net_return']-bm,
            excess_return_status='NOT_MATCHED_TOTAL_RETURN_OR_TRADABLE_COST_BENCHMARK')
        rows.append(row)
        for day in dates:
            e=next(x for x in j['daily'] if x['date']==day)
            daily.append({'method':row['method'],'scenario':row['scenario'],'date':day,
                'strategy_equity':e['equity_cents']/j['initial_cash_cents'],'index_price_reference_equity':float(eq.loc[day])})
    pd.DataFrame(daily).to_csv(out/'aligned_equity.csv',index=False)
    flat=[{k:v for k,v in row.items() if not isinstance(v,dict)} for row in rows]
    pd.DataFrame(flat).to_csv(out/'comparison.csv',index=False)
    write(out/'attribution.json',{'rows':rows,'index_codes_in_local_files':codes,
        'strict_index_benchmark_status':'CONDITION_INSUFFICIENT_H00300_TOTAL_RETURN_AND_INVESTABLE_COSTS_ABSENT',
        'independent_evaluation':False,'source_window':'2022-11-17 to 2023-08-31'})
    # New candidate activity: freeze before computing any candidate output or score.
    candidates=[
      ('control_repair','rank(-ts_delta(close,5)*ts_delta(volume,5))','prior development control'),
      ('control_divergence','rank(ts_delta(volume,10))-rank(ts_delta(close,10))','prior development control'),
      ('momentum63','rank(close/delay(close,63)-1)','medium-term price persistence hypothesis'),
      ('reversal5','rank(-(close/delay(close,5)-1))','short-term reversal hypothesis'),
      ('lowvol20','rank(-ts_std(close/delay(close,1)-1,20))','lower volatility hypothesis'),
      ('volume_surprise20','rank(volume/ts_mean(volume,20)-1)','relative volume surprise hypothesis')]
    roster=[]
    for ident,expr,hyp in candidates:
        parsed=validate_formula(expr)
        roster.append({'candidate_id':ident,'expression':expr,'direction':1,'required_fields':parsed['fields'],
            'hypothesis':hyp,'status':'EXPLORATORY_UNVERIFIED','prior_exposure':'development history already used; no independence claim'})
    campaign={'schema':'certalpha.multifactor-candidate-freeze/v1','campaign_id':'multifactor_candidates_20261029_v1',
        'created_at':datetime.now(timezone.utc).isoformat(),'status':'FROZEN_NOT_EXECUTED','candidates':roster,
        'protocol_registry_sha256':sha(src/'execution_registry.json'),'source_plan_sha256':sha(src/'00_frozen_plan.json'),
        'data_provenance_sha256':sha(src/'data_provenance.json'),'code_bindings':bindings,
        'query':original['query'],'common_start':original['common_start'],'common_end':original['common_end'],
        'universe_boundary':'Existing 282 columns with 212-214 daily eligible historical members; not full HS300',
        'preprocessing':original['preprocessing'],'label':original['label'],'outer':original['outer'],'inner':original['inner'],
        'execution':original['execution'],'cost_scenarios':original['cost_scenarios'],
        'methods':['old_equal_control','old_ridge_control','old_plus_momentum63','old_plus_reversal5','old_plus_lowvol20','old_plus_volume_surprise20','all_six_equal','all_six_ridge'],
        'max_execution_budget':24,'max_inner_alphas_per_fold':3,'max_total_ridge_inner_fits':54,
        'combination_rule':'named equal methods use equal signed percentile-rank inputs; ridge methods use frozen nested selection rules',
        'primary_utility':'paired cumulative simulated net return versus old_equal_control under same calendar and execution',
        'failure_conditions':['nonpositive paired net-return increment','nonpositive net return','at least two of three folds have nonpositive incremental return','stress-cost incremental return nonpositive'],
        'technical_failures':'CONDITION_INSUFFICIENT, retain all raw outputs; never recode as economic failure or delete',
        'max_new_candidate_searches':0,'no_post_result_direction_or_window_change':True,'record_all_candidate_ic_returns_failures':True,
        'record_all_config_return_matrix':True,'execution_gate':'NOT_IMPLEMENTED_FOR_THIS_NEW_ROSTER: freeze is a reviewed draft until exact runner and evaluation bindings are frozen; no result access authorized by this file',
        'strict_total_return_index_gate':'WAITING_H00300_OR_EXPLICIT_RETURN_BASIS_RULE','model_release_allowed':False,
        'freeze_scope':'Candidate identities, methods, budgets and research rules fixed; not a complete executable confirmation contract',
        'independent_evaluation':False,'forward_evaluation':'separate future contract and actual arrival timestamps required'}
    write(out/'new_candidate_activity.json',campaign)
    if not all(sha(Path(p))==h for p,h in bindings.items()) or not all(sha(src/p)==h for p,h in v.items()):raise ValueError('Input drift')
    write(out/'manifest.json',{p.name:sha(p) for p in out.iterdir() if p.is_file()})
    print(json.dumps({'status':'COMPLETED_WITH_BENCHMARK_LIMITATION','methods_checked':len(rows),'candidate_count':len(roster),'out':str(out)}))
if __name__=='__main__':main()
