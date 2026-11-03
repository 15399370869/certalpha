"""Sequential daily-simulation setup, finite development screen and capture."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from certalpha.daily_sim_campaign import verified,save_new,scores,sha,capture_now,register_roster
from certalpha.csmar_settlement import require_settlement_rows
from certalpha.prescreen import daily_rank_ic
from certalpha.portfolio_execution import run_portfolio_execution
from certalpha.strict_execution_inputs import compare_execution_journals


def screen(root,panel_path):
    root=Path(root);d=verified(root/'design.json');panel_path=Path(panel_path)
    ix=pd.DatetimeIndex(pd.read_parquet(panel_path,columns=[]).index)
    if ix.empty or ix.max()>=pd.Timestamp('2026-10-27'):raise ValueError('development screen prohibits forward interval')
    repo=Path(__file__).resolve().parents[1]
    save_new(root/'search_binding.json',{'design_sha256':d['sha256'],'panel_sha256':sha(panel_path),
        'registry_sha256':sha(root/'execution_registry.json'),'actions_sha256':sha(root/'gross_actions.json'),
        'source_path':str(panel_path.resolve()),'prior_development_exposure':True,
        'code_sha256':{str(p.relative_to(repo)):sha(p) for p in sorted((repo/'certalpha').glob('*.py'))+[Path(__file__)]}})
    panel=pd.read_parquet(panel_path);coverage=panel.attrs.get('universe_coverage',{})
    panel.attrs.clear()
    rule=d['development_screen'];start,end=rule['start'],rule['end']
    label=panel['close'].shift(-5)/panel['open'].shift(-1)-1
    member=panel['universe_member'].eq(True)
    baseline=scores(panel,d['baseline'])
    results={};frames={};minimum=pd.Timestamp(start)
    for spec in d['search_roster']:
        factor=scores(panel,spec);frames[spec['id']]=factor
        ic=daily_rank_ic(factor.loc[start:end],label.loc[start:end],min_stocks=20).reindex(panel.loc[start:end].index)
        coverage_ratio=(factor.notna()&member).sum(axis=1)/member.sum(axis=1).replace(0,np.nan)
        prefix=True
        for cut in ('2023-06-15','2023-07-14'):
            try:pd.testing.assert_frame_equal(factor.loc[:cut],scores(panel.loc[:cut],spec),check_exact=True)
            except AssertionError:prefix=False
        mean=float(ic.mean()) if ic.notna().any() else None
        cov=float(coverage_ratio.loc[start:end].mean())
        results[spec['id']]={'mean_rankic':mean,'valid_ic_sessions':int(ic.notna().sum()),
            'mean_feature_coverage':cov,'prefix_consistent':prefix,
            'preliminary_pass':bool(mean is not None and mean>=rule['mean_rankic_min'] and cov>=rule['mean_valid_coverage_min'] and prefix),
            'passed':False,'execution':{},'status':'PRELIMINARY_ONLY'}
    shortlist=sorted([k for k,v in results.items() if v['preliminary_pass']],
                     key=lambda k:(-results[k]['mean_rankic'],k))[:rule['max_execution_shortlist']]
    package=verified(root/'gross_actions.json')
    blocker=None
    try:actions=require_settlement_rows(package)
    except ValueError as exc:blocker=str(exc)
    for key in shortlist:
        if blocker:
            results[key].update(status='INSUFFICIENT_CORPORATE_ACTION_EVIDENCE',blocker=blocker)
            continue
        execution_panel=panel.loc[start:end].copy();execution_panel.attrs['universe_coverage']=coverage
        for name in ('primary_stress','secondary_stress'):
            common=dict(corporate_actions=actions,protocol_registry_path=str(root/'execution_registry.json'),
                top_n=d['assumptions']['top_n'],capital_cny=d['assumptions']['capital_cny'],rebalance_days=5,
                participation_rate=d['assumptions']['participation_rate'],daily_stress=d['assumptions'][name])
            try:
                c=run_portfolio_execution(frames[key],execution_panel,**common)
                b=run_portfolio_execution(baseline,execution_panel,**common)
                comp=compare_execution_journals(c['trade_journal'],b['trade_journal'])
                results[key]['execution'][name]=comp
            except Exception as exc:results[key]['execution'][name]={'status':'insufficient','reason':str(exc)}
        results[key]['passed']=all(results[key]['execution'][n].get('candidate_net_return',-np.inf)>0 and
            results[key]['execution'][n].get('delta_u',-np.inf)>0 for n in ('primary_stress','secondary_stress'))
        results[key]['status']='DEVELOPMENT_SCREEN_PASS' if results[key]['passed'] else 'FAILED_OR_INSUFFICIENT'
    selected=[k for k in shortlist if results[k]['passed']]
    result=save_new(root/'screen.json',{'design_sha256':d['sha256'],'results':results,
        'preliminary_shortlist':shortlist,'selected_ids':selected,'corporate_action_blocker':blocker,
        'trial_count':len(results),'formal_acceptance':False,'independent_evaluation':False})
    if selected:register_roster(root/'forward',root/'design.json',root/'screen.json')
    save_new(root/'stage_status.json',{'design_frozen':True,'baseline_frozen':True,
        'development_trials':len(results),'preliminary_shortlist':shortlist,'qualified_candidates':selected,
        'forward_registered':bool(selected),'reason':None if selected else 'No fully confirmed candidate; do not freeze an empty or unconfirmed roster',
        'formal_delta_u':None})
    print(json.dumps({'trials':len(results),'preliminary_shortlist':shortlist,'qualified':selected,'blocker':blocker},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['screen','collect'])
    p.add_argument('--directory',required=True);p.add_argument('--panel',required=True);p.add_argument('--contract')
    a=p.parse_args()
    if a.action=='screen':screen(a.directory,a.panel)
    else:print(json.dumps(capture_now(a.directory,a.panel,contract_path=a.contract),indent=2))


if __name__=='__main__':main()
