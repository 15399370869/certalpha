import copy
import json
from pathlib import Path
import numpy as np
import pytest
from certalpha import d2_research_v2 as d
from scripts.run_d2_research_v2 import cache_key


@pytest.fixture
def protocol():
    p=json.loads((Path(d.__file__).resolve().parents[1]/'profiles/pku_certalpha/d2_research_v2.json').read_text())
    p.update(epochs=1,bootstrap_draws=40,max_candidates=2,shortlist_size=7)
    return p


@pytest.fixture
def pack():
    rng=np.random.default_rng(29); t,n,f=300,40,7
    x=rng.normal(size=(t,n,f)).astype(np.float32)
    x[:,:,1]=x[:,:,0]  # Exact redundant factor.
    y=(.25*x[:,:,0]+.5*x[:,:,2]+.25*x[:,:,3]+rng.normal(size=(t,n))).astype(np.float32)
    returns=(.001*y+rng.normal(0,.01,(t,n))).astype(np.float32)
    states=rng.normal(size=(t,4)).astype(np.float32); states[:,1]=abs(states[:,1])
    dates=np.array(__import__('pandas').date_range('2019-01-01',periods=t).strftime('%Y-%m-%d'),dtype='U10')
    return dict(x=x,y=y,returns=returns,eligible=np.ones((t,n),bool),states=states,dates=dates,
                stocks=np.array([f'{i:06}' for i in range(n)]))


def test_protocol_and_axes_reject_bad_inputs(pack,protocol):
    d.validate_pack(pack,list('abcdefg'),protocol)
    protocol['max_development_date']='2026-01-01'
    with pytest.raises(ValueError,match='scope'): d.validate_pack(pack,list('abcdefg'),protocol)


def test_initial_rolling_state_warmup_is_not_filled_or_used(pack,protocol):
    pack['states'][:5,:2]=np.nan
    d.validate_pack(pack,list('abcdefg'),protocol)
    result=d.snapshot(pack,list('abcdefg'),protocol,252)
    assert result['training'][0]>str(pack['dates'][5])
    assert np.isnan(pack['states'][0,0])
    pack['states'][30,0]=np.nan
    with pytest.raises(ValueError,match='state'): d.validate_pack(pack,list('abcdefg'),protocol)


def test_gap_blocks_return_metrics_without_relabeling_ic(pack,protocol):
    scores=pack['x'][:60,:,0]; r=pack['returns'][:60].copy()
    top=np.argmax(scores[10]); r[10,top]=np.nan
    m,ic=d.diagnostic(scores,pack['y'][:60],r,pack['eligible'][:60],protocol)
    assert m['return_status']=='BLOCKED_DATA_GAP'
    assert m['diagnostic_net_sharpe'] is None and m['diagnostic_net_return'] is None
    assert m['rankic'] is not None and m['missing_return_days']==1


def test_budget_counts_failed_attempt_before_fitting():
    b=d.Budget(2); b.spend('ridge',['a']); b.spend('residual',['a'])
    with pytest.raises(ValueError,match='budget'): b.spend('mlp',['a'])
    assert sum(e['fits'] for e in b.events)==2


def test_fit_ledger_written_before_work_and_no_fit_after_log_failure():
    events=[]; b=d.Budget(3,event_sink=events.append); b.spend('model',['a'],count=3)
    assert events==b.events
    def broken(event): raise OSError('disk full')
    b=d.Budget(3,event_sink=broken)
    with pytest.raises(OSError): b.spend('model',['a'])
    assert b.events==[]


def test_lifecycle_suspension_cooldown_recovery_and_insufficient(protocol):
    weak=dict(valid_ic_days=60,rankic=-.1,rankic_interval=[-.2,0],return_status='IDEALIZED_RESEARCH_ONLY')
    good=dict(valid_ic_days=60,rankic=.1,rankic_interval=[.01,.2],return_status='IDEALIZED_RESEARCH_ONLY')
    a=d.lifecycle(None,weak,protocol); assert a['status']=='DOWNWEIGHT'
    b=d.lifecycle(a,weak,protocol); assert b['status']=='SUSPENDED'
    missing=dict(weak,valid_ic_days=0,rankic=None)
    held=d.lifecycle(b,missing,protocol)
    assert held['weak']==b['weak'] and held['cooldown']==b['cooldown']
    assert d.lifecycle(b,good,protocol)['status']=='SUSPENDED'
    recovered=d.lifecycle(d.lifecycle(b,good,protocol),good,protocol)
    assert recovered['status']=='RETAIN'


def test_capped_weights_ramp_cash_and_exit(protocol):
    w=d.bounded_weights([1,1,1],[0,0,0],protocol)
    assert np.all(w<=.2+1e-8) and w.sum()<=1
    v=d.bounded_weights([0,0,1],w,protocol)
    assert np.max(abs(v-w))<=.2+1e-8 and v.max()<=.35+1e-8
    with pytest.raises(ValueError): d.bounded_weights([1,1],[.7,.7],protocol)


def test_paired_arms_require_identical_coverage(pack,protocol):
    a=pack['x'][:40,:,0].copy(); b=a.copy(); b[0,0]=np.nan
    with pytest.raises(ValueError,match='coverage'): d.paired(a,b,pack['y'][:40],pack['returns'][:40],pack['eligible'][:40],protocol)


def test_duplicate_factor_rejected_before_expensive_fits(pack,protocol):
    result=d.snapshot(pack,list('abcdefg'),protocol,252)
    assert any(r['decision']=='REDUNDANT' for r in result['relationships'])
    assert result['budget']['used']<=protocol['max_fits_per_decision']
    assert result['max_label_event']<result['day']
    assert not result['production_use_allowed']
    assert all(c['after']<=protocol['max_factor_weight']+1e-8 for c in result['changes'])
    assert result['incremental'] and result['ablation'] and result['nonlinear_comparison']


def test_future_perturbation_cannot_change_decision(pack,protocol):
    a=d.snapshot(pack,list('abcdefg'),protocol,252)
    changed={k:v.copy() for k,v in pack.items()}
    cutoff=252-protocol['horizon']-protocol['embargo']
    changed['y'][cutoff:]=1000; changed['returns'][cutoff:]=1000
    changed['x'][253:]=1000; changed['states'][253:]=1000
    b=d.snapshot(changed,list('abcdefg'),protocol,252)
    assert d.json_sha(a)==d.json_sha(b)
    assert cache_key(pack,list('abcdefg'),protocol,252,{}, {})==cache_key(changed,list('abcdefg'),protocol,252,{}, {})


def test_cache_binds_protocol_code_and_prior_allocation(pack,protocol):
    ids=list('abcdefg'); key=cache_key(pack,ids,protocol,252,{}, {})
    assert key!=cache_key(pack,ids,{**protocol,'seed':99},252,{}, {})
    assert key!=cache_key(pack,ids,protocol,252,{'weights':{'a':.1}}, {})
    assert key!=cache_key(pack,ids,protocol,252,{}, {'model':'changed'})


def test_cash_exposure_scales_actual_diagnostic_returns(pack,protocol):
    scores=pack['x'][:60,:,0]; y=pack['y'][:60]; r=pack['returns'][:60]; e=pack['eligible'][:60]
    m,_=d.diagnostic(scores,y,r,e,protocol,np.zeros(60))
    assert m['diagnostic_net_return']==0 and m['mean_two_way_turnover']==0


def test_web_binding_rejects_tampering_and_escape(tmp_path):
    from certalpha.d2_research_web import overview
    base=tmp_path/'certalpha_runs/d2_research_v2'; base.mkdir(parents=True)
    (base/'latest.json').write_text(json.dumps(dict(report='../outside.json',sha256='bad')))
    assert overview(tmp_path)['status']=='EVIDENCE_BLOCKED'
    (base/'latest.json').write_text(json.dumps(dict(report='certalpha_runs/d2_research_v2/report.json',sha256='bad')))
    (base/'report.json').write_text('{}')
    assert overview(tmp_path)['status']=='EVIDENCE_BLOCKED'


def test_state_evidence_changes_factor_scores_without_future_labels(pack,protocol):
    pack['states'][:,1]=1
    up=pack['states'][:,0]>=0
    rng=np.random.default_rng(77)
    pack['y']=np.where(up[:,None],pack['x'][:,:,0],pack['x'][:,:,2])+.5*rng.normal(size=pack['y'].shape)
    pack['states'][252,0]=1
    a=d.snapshot(pack,list('abcdefg'),protocol,252)
    pack['states'][252,0]=-1
    b=d.snapshot(pack,list('abcdefg'),protocol,252)
    assert a['current_state']!=b['current_state']
    assert a['factors'][0]['state_evidence_used'] and b['factors'][0]['state_evidence_used']
    assert a['factors'][0]['allocation_score']>b['factors'][0]['allocation_score']
    assert b['factors'][2]['allocation_score']>a['factors'][2]['allocation_score']


def test_combination_signal_requires_named_factors_and_preserves_cash(pack):
    ids=list('abcdefg')
    scores,gross=d.compose_factor_scores(pack['x'],ids,pack['eligible'],{'a':.2,'c':.3})
    np.testing.assert_allclose(scores,.2*pack['x'][:,:,0]+.3*pack['x'][:,:,2],atol=1e-7)
    assert gross==.5
    with pytest.raises(ValueError,match='identity'): d.compose_factor_scores(pack['x'],ids,pack['eligible'],{'unknown':1})
    empty,gross=d.compose_factor_scores(pack['x'],ids,pack['eligible'],{})
    assert np.isnan(empty).all() and gross==0


def test_runner_cache_reuses_all_decisions_and_detects_corruption(tmp_path,pack,protocol):
    from scripts.run_d2_research_v2 import run
    inputs=tmp_path/'inputs'; inputs.mkdir(); np.savez_compressed(inputs/'panels.npz',**pack)
    (inputs/'00_input_plan.json').write_text(json.dumps(dict(independent_evaluation=False)))
    fc=dict(feature_ids=list('abcdefg'))
    manifest=dict(status='READY_DEVELOPMENT',scope='EXPLORATORY_DEVELOPMENT',feature_contract=fc,
        feature_contract_sha256=d.json_sha(fc),panel_sha256=d.file_sha(inputs/'panels.npz'),
        plan_sha256=d.file_sha(inputs/'00_input_plan.json'),raw_data_manifest_sha256='fixture-only')
    (inputs/'manifest.json').write_text(json.dumps(manifest))
    pp=tmp_path/'protocol.json'; pp.write_text(json.dumps(protocol))
    a=run(inputs,tmp_path/'a',pp,tmp_path/'cache')
    b=run(inputs,tmp_path/'b',pp,tmp_path/'cache')
    assert a['budget']['executed_fits']>0 and b['budget']['executed_fits']==0
    assert b['budget']['cache_hits']==b['decision_count']
    assert a['latest']==b['latest'] and a['diagnostic']==b['diagnostic']
    assert (tmp_path/'a/fit_attempts.jsonl').exists()
    path=tmp_path/'b/report.json'
    proposal=d.load_combination_proposal(path,d.file_sha(path),b['scope'])
    assert proposal['requires_portfolio_admission'] and not proposal['production_use_allowed']
    with pytest.raises(ValueError,match='scope'): d.load_combination_proposal(path,d.file_sha(path),{})
    (tmp_path/'b/combination_proposal.json').write_text('{}')
    with pytest.raises(ValueError,match='proposal'): d.load_combination_proposal(path,d.file_sha(path),b['scope'])
    first=next((tmp_path/'cache').glob('*.json')); first.write_text('{}')
    with pytest.raises((ValueError,KeyError)): run(inputs,tmp_path/'c',pp,tmp_path/'cache')
    assert (tmp_path/'c/failure.json').exists()
