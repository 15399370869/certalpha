from types import SimpleNamespace
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

import certalpha.multifactor_portfolio as mp
import certalpha.multifactor_runner as runner
from test_multifactor_runner import bundle
from test_multifactor_portfolio_constraints import opt_inputs


def test_nan_optimizer_success_cannot_pass_constraints(monkeypatch):
    a,b,cov,ind,sty,c=opt_inputs()
    monkeypatch.setattr(mp,'minimize',lambda *a,**k:SimpleNamespace(success=True,x=np.full(20,np.nan),fun=np.nan,message='reported success'))
    with pytest.raises(mp.CombinationError):
        mp.optimize_portfolio(a,b,b,cov,ind,sty,constraints=c)


def test_nan_factor_projection_is_rejected(monkeypatch):
    monkeypatch.setattr(mp,'minimize',lambda *a,**k:SimpleNamespace(success=True,x=np.full(2,np.nan),message='reported success'))
    with pytest.raises(mp.CombinationError):mp._bounded_weights(np.array([.5,.5]),.7)


def test_json_serialization_failure_does_not_leave_success_file(tmp_path):
    path=tmp_path/'result.json'
    with pytest.raises(ValueError):runner._write(path,{'status':'COMPUTED','metric':float('nan')})
    assert not path.exists()


def make_family(bundle,monkeypatch,neighbor_value=2.):
    manifest,m=bundle
    base=json.loads(json.dumps(m));base['factor_ids']=['close'];base['directions']={'close':1}
    neighbor=json.loads(json.dumps(m));neighbor['constraints']['risk_aversion']=neighbor_value
    for name,conf in [('base',base),('neighbor',neighbor)]:
        (manifest.parent/(name+'.json')).write_text(json.dumps(conf),encoding='utf8')
    family={'cases':{'baseline':'base.json','candidate':'manifest.json','neighbor_risk':'neighbor.json'},'max_rank_ic_drop':.02,'max_net_return_drop':.02}
    path=manifest.parent/'family.json';path.write_text(json.dumps(family),encoding='utf8')
    def fake_run(source,output):
        value=.03 if Path(output).name=='baseline' else .04
        return {'research':{'evaluation':{'rank_ic':value,'windows':[{'start':'a','end':'b','rank_ic':value}]}},
                'execution':{'summary':{'net_return':value,'turnover':.2},'portfolio':{'net':{'max_drawdown':.1}}},
                'elapsed_seconds':1.,'monitor':{'breach_days':0}}
    monkeypatch.setattr(runner,'run_manifest',fake_run)
    return path


def test_one_sided_neighbor_is_insufficient(bundle,monkeypatch):
    path=make_family(bundle,monkeypatch)
    report=runner.run_family(path,path.parent/'family')
    assert not report['research_checks_passed']
    assert 'parameter_neighbors_one_sided:constraints.risk_aversion' in report['veto_reasons']


def test_optimizer_uses_original_pending_order_only_until_new_target():
    from test_portfolio_execution_layer import _panel
    from certalpha.portfolio_execution import run_portfolio_execution
    scores,panel=_panel(n_days=4,n_stocks=3)
    # A is blocked on the first execution day; the next target owns only B.
    def allocator(**kw):
        return ({'000001':1.} if kw['initial'] else {'000002':1.}),{}
    result=run_portfolio_execution(scores,panel,corporate_actions=[],rebalance_days=1,
            target_allocator=allocator,allocation_identity={'protocol_hash':'audit'})
    days=result['trade_journal']['days']
    assert not any(f['instrument']=='000001' and f['side']=='BUY' for d in days[1:] for f in d['fills'])
    cancelled=[o for d in days[1:] for o in d['orders'] if o['instrument']=='000001' and o['status']=='CANCELLED']
    assert cancelled and cancelled[0]['reason']=='TARGET_REPLACED'


def test_preexisting_history_is_used_for_first_execution(monkeypatch):
    from test_portfolio_execution_layer import _panel
    import certalpha.portfolio_execution as pe
    scores,panel=_panel(n_days=35,n_stocks=3); observed=[]
    original=pe.run_day
    def record(*a,**kw):
        observed.append(kw['liquidity']);return original(*a,**kw)
    monkeypatch.setattr(pe,'run_day',record)
    result=pe.run_portfolio_execution(scores.iloc[25:],panel.iloc[25:],corporate_actions=[],
              history_panel=panel.iloc[:25],top_n=1)
    assert observed[0]['000001'].history_days==20
    assert observed[0]['000001'].adv20_cny>1000000
    assert result['trade_journal']['initial_date']==str(panel.index[25].date())


@pytest.mark.parametrize('mode',['missing','failed','wrong_contract','wrong_hypothesis','bad_digest'])
def test_unfinished_failed_or_unbound_confirmation_is_rejected(monkeypatch,mode):
    from certalpha import dual_track
    spec=SimpleNamespace(hyp_id='h',contract_sha256='a'*64,factor_id='f')
    entry={'hyp_id':'h','contract_sha256':'a'*64}
    result={'kind':'result_published','run_id':'run','hyp_id':'h','contract_sha256':'a'*64,
            'status':'success','result_sha256':'b'*64}
    events=[result]
    if mode=='missing':events=[]
    if mode=='failed':result['status']='failed'
    if mode=='wrong_contract':result['contract_sha256']='c'*64
    if mode=='wrong_hypothesis':result['hyp_id']='other'
    if mode=='bad_digest':result['result_sha256']='invalid'
    monkeypatch.setattr(dual_track,'confirmation_entry',lambda *a,**k:entry)
    monkeypatch.setattr(dual_track,'_load_events',lambda *a:events)
    with pytest.raises(mp.CombinationError,match='published result'):
        runner._require_completed_certificate(spec,{'run_id':'run'},'fixture')


def test_bound_successful_confirmation_receipt_is_accepted(monkeypatch):
    from certalpha import dual_track
    spec=SimpleNamespace(hyp_id='h',contract_sha256='a'*64,factor_id='f')
    record={'kind':'result_published','run_id':'run','hyp_id':'h','contract_sha256':'a'*64,
            'status':'success','result_sha256':'b'*64}
    monkeypatch.setattr(dual_track,'confirmation_entry',lambda *a,**k:record)
    monkeypatch.setattr(dual_track,'_load_events',lambda *a:[record])
    assert runner._require_completed_certificate(spec,{'run_id':'run'},'fixture')=='b'*64


def test_success_publication_cannot_overwrite_older_result(tmp_path):
    path=tmp_path/'result.json';runner._write(path,{'value':1})
    with pytest.raises(FileExistsError):runner._write(path,{'value':2})
    assert json.loads(path.read_text())=={'value':1}
    assert list(tmp_path.glob('*.tmp'))==[]


def test_new_hypothesis_registry_cannot_hide_under_same_relative_path(bundle,monkeypatch):
    path=make_family(bundle,monkeypatch)
    family=json.loads(path.read_text());sub=path.parent/'other';sub.mkdir()
    base=json.loads((path.parent/'base.json').read_text())
    base['inputs']={k:str((path.parent/v).resolve()) for k,v in base['inputs'].items()}
    (sub/'base.json').write_text(json.dumps(base),encoding='utf8')
    family['cases']['baseline']='other/base.json';path.write_text(json.dumps(family),encoding='utf8')
    with pytest.raises(mp.CombinationError,match='registry resolves'):
        runner.run_family(path,path.parent/'family')


def test_manifest_edit_during_replay_does_not_publish_result(bundle,monkeypatch):
    import certalpha.portfolio_execution as pe
    manifest,m=bundle;original=pe.run_portfolio_execution
    def modified(*a,**kw):
        r=original(*a,**kw)
        manifest.write_text(manifest.read_text()+' ',encoding='utf8')
        return r
    monkeypatch.setattr(pe,'run_portfolio_execution',modified)
    out=manifest.parent/'mutated'
    with pytest.raises(mp.CombinationError,match='changed during experiment'):runner.run_manifest(manifest,out)
    assert not (out/'result.json').exists() and (out/'error.json').exists()


def test_future_prewarm_rows_are_rejected():
    from test_portfolio_execution_layer import _panel
    from certalpha.portfolio_execution import run_portfolio_execution,PortfolioExecutionError
    scores,panel=_panel(n_days=30,n_stocks=3)
    with pytest.raises(PortfolioExecutionError,match='早于'):
        run_portfolio_execution(scores.iloc[25:],panel.iloc[25:],corporate_actions=[],history_panel=panel)


def test_family_preflight_failure_is_logged(tmp_path):
    path=tmp_path/'family.json'
    path.write_text(json.dumps({'cases':{'baseline':'missing.json','candidate':'other.json'},
                                'max_rank_ic_drop':.01,'max_net_return_drop':.02}),encoding='utf8')
    with pytest.raises(FileNotFoundError):runner.run_family(path,tmp_path/'run')
    error=json.loads((tmp_path/'run/error.json').read_text(encoding='utf8'))
    assert error['metrics']=={} and error['evaluated'] is False
    assert 'missing.json' in (tmp_path/'run/error.log').read_text(encoding='utf8')


def test_changed_code_invalidates_family_case_and_excludes_its_metrics(bundle,monkeypatch):
    path=make_family(bundle,monkeypatch)
    fake=runner.run_manifest;version={'value':'old'}
    monkeypatch.setattr(runner,'code_inventory',lambda:{'module.py':version['value']})
    def drift(*a,**kw):
        result=fake(*a,**kw);version['value']='new';return result
    monkeypatch.setattr(runner,'run_manifest',drift)
    report=runner.run_family(path,path.parent/'drift')
    assert report['status']=='FAILED' and report['comparisons']=={}
    assert len(report['failures'])==3
