"""Run predeclared development short list against corrected settlement data."""
import json
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import pandas as pd
from certalpha.csmar_loader import CSMAR_DIR
from certalpha.csmar_settlement import require_settlement_rows
from certalpha.daily_sim_campaign import verified, save_new, scores, sha
from certalpha.portfolio_execution import run_portfolio_execution
from certalpha.strict_execution_inputs import compare_execution_journals

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'certalpha_runs/daily_sim_forward_20261030/v1'
EVID=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030/announcement_closeout_v2'
OUT=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030/development_replay_v6'
PANEL=ROOT/'certalpha_runs/remaining_conditions_20261029/prefix_v4/raw_panel.parquet'

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    design=verified(RUN/'design.json'); screen=verified(RUN/'screen.json')
    settlement=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030/announcement_closeout_v3/strict_package.json'
    package=verified(settlement); all_actions=require_settlement_rows(package)
    start,end=design['development_screen']['start'],design['development_screen']['end']
    actions=[r for r in all_actions if r['record_date']>=start and r['ex_date']<=end]
    dropped=[r for r in all_actions if r not in actions]
    if any(r['ex_date']>=start for r in dropped):raise ValueError('pre-inception entitlement crosses into period')
    files=sorted((Path(CSMAR_DIR)/'TRD_Dalyr').glob('202[23]_p*.parquet'))
    if not files:raise ValueError('raw daily data missing')
    manifest={'design_sha256':sha(RUN/'design.json'),'screen_sha256':sha(RUN/'screen.json'),
        'settlement_package_sha256':sha(settlement),'panel_sha256':sha(PANEL),
        'registry_sha256':sha(RUN/'execution_registry.json'),
        'daily_source_sha256':{str(f.resolve()):sha(f) for f in files},
        'candidate_ids':screen['preliminary_shortlist'],'baseline':design['baseline'],
        'interval':[start,end],'initial_account':'empty inventory; equal starting capital for each alternative',
        'excluded_prior_actions':len(dropped),'prior_actions_rule':'ex-date before account inception',
        'cash_basis':'gross, before investor dividend tax','independent_evaluation':False,
        'formal_forward':False,'formal_delta_u':None,
        'code_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'certalpha').glob('*.py'))+[Path(__file__)]}}
    save_new(OUT/'manifest.json',manifest)
    panel=pd.read_parquet(PANEL); full_coverage=panel.attrs['universe_coverage']; panel.attrs.clear()
    from certalpha.evaluation_protocol import content_hash
    coverage={'membership_complete':full_coverage.get('membership_complete'),
              'full_coverage_sha256':content_hash(full_coverage),
              'status':full_coverage.get('status')}
    factor={s['id']:scores(panel,s) for s in design['search_roster'] if s['id'] in screen['preliminary_shortlist']}
    baseline=scores(panel,design['baseline'])
    panel=panel.loc[start:end].copy(); panel.attrs['universe_coverage']=coverage
    codes=panel['close'].columns
    raw=pd.concat([pd.read_parquet(f,columns=['Stkcd','Trddt','Clsprc','LimitUp','LimitDown','PreClosePrice']) for f in files],ignore_index=True)
    raw['date']=pd.to_datetime(raw.Trddt)
    check=raw[(raw.Stkcd=='600188') & raw.Trddt.isin(['2023-07-14','2023-07-17'])]
    if len(check)!=2:raise ValueError('600188 daily reference observations missing or duplicated')
    first=check.set_index('Trddt').loc['2023-07-14']; second=check.set_index('Trddt').loc['2023-07-17']
    expected=((Decimal(str(first.Clsprc))-Decimal('4.30'))/Decimal('1.5')).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
    observed=Decimal(str(second.PreClosePrice));
    save_new(OUT/'600188_reference_check.json',{'previous_close':str(first.Clsprc),'gross_cash_per_share':'4.30',
        'bonus_shares_per_share':'0.5','expected_reference':str(expected),'observed_reference':str(observed),
        'rounding':'CNY 0.01 half-up','matched':expected==observed,'source_files_sha256':manifest['daily_source_sha256']})
    if expected!=observed:raise ValueError('600188 ex-right reference discrepancy')
    raw=raw[raw.Stkcd.isin(codes)&raw.date.between(panel.index.min(),panel.index.max())]
    if raw.duplicated(['date','Stkcd']).any():raise ValueError('duplicate daily prices')
    extras=[]
    for name,col in [('price_limit_up','LimitUp'),('price_limit_down','LimitDown'),('opening_reference_price','PreClosePrice')]:
        wide=raw.pivot(index='date',columns='Stkcd',values=col).reindex(index=panel.index,columns=codes)
        wide.columns=pd.MultiIndex.from_product([[name],codes],names=panel.columns.names);extras.append(wide)
    panel=pd.concat([panel,*extras],axis=1);panel.attrs['universe_coverage']=coverage
    results=[]
    for scenario in ('primary_stress','secondary_stress'):
        common=dict(corporate_actions=actions,protocol_registry_path=str(RUN/'execution_registry.json'),
            top_n=design['assumptions']['top_n'],capital_cny=design['assumptions']['capital_cny'],
            rebalance_days=5,participation_rate=design['assumptions']['participation_rate'],
            daily_stress=design['assumptions'][scenario])
        baseline_journal=None
        for ident in ['baseline',*screen['preliminary_shortlist']]:
            try:
                output=run_portfolio_execution(baseline if ident=='baseline' else factor[ident],panel,**common)
                journal=output['trade_journal']
                with (OUT/(scenario+'_'+ident+'_journal.json')).open('x',encoding='utf8') as f:
                    json.dump(journal,f,ensure_ascii=False,indent=2,allow_nan=False)
                if ident=='baseline':baseline_journal=journal
                elif baseline_journal is None:results.append({'scenario':scenario,'candidate':ident,'status':'INSUFFICIENT_BASELINE'})
                else:results.append({'scenario':scenario,'candidate':ident,'status':'COMPUTED',
                                     **compare_execution_journals(journal,baseline_journal)})
                print(scenario,ident,'complete',flush=True)
            except Exception as exc:
                results.append({'scenario':scenario,'candidate':ident,'status':'INSUFFICIENT','error':str(exc)})
                print(scenario,ident,'insufficient',str(exc),flush=True)
                if ident=='baseline':
                    results.extend({'scenario':scenario,'candidate':key,'status':'INSUFFICIENT_BASELINE',
                                    'error':str(exc)} for key in screen['preliminary_shortlist'])
                    break
    save_new(OUT/'comparison.json',{'results':results,'formal_forward':False,'formal_delta_u':None})

if __name__=='__main__':main()
