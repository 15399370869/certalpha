import copy,json
import pandas as pd
import pytest
from certalpha.cost_evidence import ledger_cost,resolve_cost
from certalpha.trading_design import validate_design,identity,apply_design,register_trial,finish_trial
from certalpha.factor_search.reward import reward_from_evaluation
from test_portfolio_execution_layer import _panel
from certalpha.portfolio_execution import run_portfolio_execution

def design(hold=5):
    return dict(schema='trading-design/v1',label_horizon_days=5,expected_holding_days=hold,rebalance_days=hold,signal_update_days=1,
        smoothing=dict(method='none',window=1),buffer=dict(method='none'),cost_assumption_ref='test-cost')

@pytest.fixture(scope='module')
def journal():
    s,p=_panel(65,3)
    return run_portfolio_execution(s,p,corporate_actions=[],top_n=1,trading_design=design())['trade_journal']

def rec():return dict(evaluated=True,status='mine_passed',z_ic=1,stability=.8,complexity=2,metrics=dict(inner_oos_quality=.2,icir=1,coverage=1,turnover=.5,max_abs_corr_incumbent=.1))

def test_estimate_labeled_and_strict_never_falls_back():
    r=rec();r['metrics']['total_cost_bps']=0
    out=reward_from_evaluation(r,{'mode':'early_exploration'})
    assert out['cost_evidence']['source']=='estimated'
    assert out['cost_evidence']['amount_bps']==pytest.approx(.5*18.8)
    for mode in ('precision_screen','formal','unknown'):
        out=reward_from_evaluation(r,{'mode':mode})
        assert not out['eligible_for_update'] and out['cost_evidence']['source']=='unknown'

def test_cost_recomputed_no_double_deduction(journal):
    c=ledger_cost(journal)
    expected=sum(d['commission_cents']+d['stamp_tax_cents'] for d in journal['daily'])
    effect=sum((f['fill_price_cents']-f['ref_price_cents'])*f['fill_qty']*(1 if f['side']=='BUY' else -1) for f in journal['trades'])
    assert c['amount_bps']==pytest.approx((expected+effect)/journal['initial_cash_cents']*10000)
    assert c['already_embedded_in_net_returns'] and c['unfilled_opportunity_cost'] is None
    r=rec();r['trade_journal']=journal
    out=reward_from_evaluation(r,{'mode':'precision_screen'})
    assert out['cost_evidence']['source']=='ledger_verified' and out['eligible_for_update']

def test_claim_mismatch_or_tamper_rejected(journal):
    r=rec();r['trade_journal']=journal;r['metrics']['total_cost_bps']=99999
    assert resolve_cost(r,{'mode':'precision_screen'},18.8)['source']=='unknown'
    r=rec();r['trade_journal']=copy.deepcopy(journal);r['trade_journal']['daily'][0]['cash_cents']+=1
    assert resolve_cost(r,{'mode':'early_exploration'},18.8)['source']=='unknown'

def test_design_identity_and_prefix_transform():
    d=design();d['smoothing']=dict(method='sma',window=3);d['signal_update_days']=2
    s=pd.DataFrame({'a':[1.,2.,3.,4.,5.,6.]})
    pd.testing.assert_frame_equal(apply_design(s,d).iloc[:4],apply_design(s.iloc[:4],d))
    assert identity('rank(close)',design(5))['configuration_hash']!=identity('rank(close)',design(10))['configuration_hash']
    assert identity('rank(close)',design(5))['formula_family_hash']==identity('rank(close)',design(10))['formula_family_hash']
    bad=design();bad['buffer']={'method':'threshold','value':.01}
    with pytest.raises(ValueError,match='Buffer'):validate_design(bad)

def test_execution_design_matches_and_is_bound():
    s,p=_panel(35,3)
    from certalpha.portfolio_execution import PortfolioExecutionError
    with pytest.raises(PortfolioExecutionError,match='rebalance'):run_portfolio_execution(s,p,corporate_actions=[],rebalance_days=10,trading_design=design())
    a=run_portfolio_execution(s,p,corporate_actions=[],trading_design=design(5))
    b=run_portfolio_execution(s,p,corporate_actions=[],trading_design=design(10))
    assert a['trade_journal']['identity']['execution_inputs_hash']!=b['trade_journal']['identity']['execution_inputs_hash']

def test_configurations_registered_before_evaluation_and_all_retained(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr('certalpha.trial_ledger.increment',lambda **kw:calls.append(kw) or len(calls))
    for hold,status in [(5,'failed'),(10,'rejected'),(20,'passed')]:
        r=register_trial(tmp_path,'rank(close)',design(hold))
        rows=[json.loads(s) for s in (tmp_path/'configuration_trials.jsonl').read_text().splitlines()]
        assert rows[-1]['event']=='registered'
        finish_trial(tmp_path,r,status)
    assert len(calls)==3 and len({x['ast_hash'] for x in calls})==3
    assert len({x['family_id'] for x in calls})==1
    assert len((tmp_path/'configuration_trials.jsonl').read_text().splitlines())==6

def test_generator_requires_explicit_design(monkeypatch):
    from certalpha.llm_adapter import HypothesisAgent
    agent=HypothesisAgent(client=None);agent._require_trading_design=True;agent.cost_assumption_ref='test-cost'
    payload={'expression':'rank(close)','params':{},'hypothesis':'x','economic_rationale':'x'}
    with pytest.raises(ValueError):agent._spec_from_dict(payload,1,None)
    payload['params']['trading_design']=design(10)
    spec=agent._spec_from_dict(payload,1,None)
    assert spec.label.horizon==5 and spec.params['trading_design']['expected_holding_days']==10
    assert spec.params['configuration_hash']==identity(spec.expression,design(10))['configuration_hash']
    assert 'signal_update_days' in agent._prompt() and 'test-cost' in agent._prompt()

def test_runner_retains_multiple_holding_configs_before_any_result(tmp_path,monkeypatch):
    from certalpha.factor_search.v2_runner import run_one
    from test_unified_candidate_search import _ctx,_economic_evaluator
    calls=[]
    monkeypatch.setattr('certalpha.trial_ledger.increment',lambda **kw:calls.append(kw) or len(calls))
    hashes=[]
    for hold in (5,10):
        directory=tmp_path/str(hold)
        def evaluate(state,arm,params,expr):
            registered=[json.loads(l) for l in (directory/'configuration_trials.jsonl').read_text().splitlines()]
            assert registered[-1]['event']=='registered'
            assert state['trading_design']['expected_holding_days']==hold
            if hold==10:raise ValueError('simulated failed evaluation')
            r=_economic_evaluator(state,arm,params,expr);r['configuration_hash']=state['configuration_hash'];return r
        run_one(evaluate,'A_stratified_random',seed=1,budget=1,cold=0,batch_size=1,n_batches=1,top_arms=1,camp_dir=directory,ctx=_ctx(trading_design=design(hold)))
        rows=[json.loads(l) for l in (directory/'configuration_trials.jsonl').read_text().splitlines()]
        assert [r['event'] for r in rows]==['registered','finished']
        hashes.append(rows[0]['configuration_hash'])
        if hold==10:assert rows[-1]['status']=='evaluation_error'
    assert len(calls)==2 and hashes[0]!=hashes[1]

def test_reward_binds_design_to_journal(journal):
    r=rec();r['trade_journal']=journal
    assert resolve_cost(r,{'mode':'precision_screen','trading_design':design(10)},18.8)['source']=='unknown'
    assert resolve_cost(r,{'mode':'precision_screen','trading_design':design(5)},18.8)['source']=='ledger_verified'

