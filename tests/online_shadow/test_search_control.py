import numpy as np
import pandas as pd
import pytest
from certalpha.factor_search import search_control as s

def template(i=0):return s.template_from_seed({'candidate_id':f's{i}','expression':f'ts_mean(close, {5+i*5})','source_status':'TEST'})

def test_logic_parameter_separation_preserves_structure():
    t=template();assert s.instantiate(t,{'window_0':20})=='ts_mean(close, 20)'
    assert template(1)['structure_id']==t['structure_id']
    with pytest.raises(ValueError):s.instantiate(t,{'window_0':-1})
    with pytest.raises(ValueError):s.instantiate(t,{'window_0':True})
    with pytest.raises(ValueError):s.instantiate(t,{'window_0':20,'future':1})

def test_window_order_and_static_guard():
    t=s.template_from_seed({'candidate_id':'s','expression':'ts_mean(close,5)-ts_mean(close,20)'})
    with pytest.raises(ValueError):s.instantiate(t,{'window_0':40,'window_1':20})
    with pytest.raises(ValueError):s.template_from_seed({'candidate_id':'s','expression':'delay(close,-1)'})

def test_catalog_merges_parameter_aliases_and_keeps_sources():
    cat=s.make_catalog([{'candidate_id':'a','expression':'ts_mean(close,5)'},{'candidate_id':'b','expression':'ts_mean(close,20)'}])
    assert len(cat['templates'])==1 and len(cat['templates'][0]['root_seed_ids'])==2
    assert cat['templates'][0]['space']['window_0']==[5,10,20,40,60]

def test_financial_claim_cannot_be_enabled_by_string_flags():
    m={'status':'ECONOMIC_EVALUATED','quality':.1}
    r=s.reward_authority(m,novelty=.2,delta_quality=.01,complexity=2,require_portfolio=True,portfolio={'eligible':True,'authority':'BOUND_EXECUTION_LEDGER'})
    assert r['reward'] is None and not r['eligible_for_update']
    assert not s.reward_authority({'status':'INSUFFICIENT'},novelty=.1,delta_quality=.1,complexity=2)['eligible_for_update']

def test_negative_economic_rewards_update_but_engineering_failures_do_not():
    t=template();c=s.Controller([t],17,'D',8,cap_fraction=1.)
    r=c.propose(0);c.observe({**r,'eligible_for_update':False,'reward':-999});c.end_batch(0)
    assert not c.updates
    c.observe({**r,'eligible_for_update':True,'reward':-.2});c.end_batch(1)
    assert c.values[t['lineage_id']]==[-.2]

def test_lineage_cap_and_state_changes():
    ts=[s.template_from_seed({'candidate_id':str(i),'expression':e}) for i,e in enumerate(['ts_mean(close,5)','ts_mean(volume,5)','ts_std(close,5)','ts_max(high,5)'])]
    c=s.Controller(ts,17,'D',20,cap_fraction=.25)
    for i in range(20):
        r=c.propose(i);c.observe({**r,'eligible_for_update':True,'reward':.5 if r['lineage_id']==ts[0]['lineage_id'] else -.2});c.end_batch(i)
    assert max(c.counts.values())<=5 and sum(c.counts.values())==20
    with pytest.raises(ValueError):c.propose(20)
    assert len(c.snapshot()['updates'])==20

def test_behavior_equivalence_and_insufficient_not_novel():
    a=pd.DataFrame(np.random.default_rng(4).normal(size=(50,30)))
    assert s.behavior_similarity(a,-a)==pytest.approx(1.)
    assert s.behavior_similarity(a,a*np.nan) is None

def test_missing_economic_metrics_never_produce_reward():
    a=pd.DataFrame(np.nan,index=range(50),columns=range(30));m,_=s.predictive_metrics(a,a)
    assert m['status']=='INSUFFICIENT' and m['reward'] is None
