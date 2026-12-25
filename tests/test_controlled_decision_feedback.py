import copy,json
import pytest
from certalpha.research_feedback import ResearchFeedback,render_feedback
from certalpha.decision_feedback import paired_feedback
from certalpha.evaluation_protocol import content_hash
from certalpha.portfolio_execution import run_portfolio_execution
from test_portfolio_execution_layer import _panel

@pytest.fixture(scope='module')
def pair():
    scores,p=_panel(65,3)
    kw=dict(corporate_actions=[],top_n=1,rebalance_days=5,capital_cny=100000)
    b=run_portfolio_execution(scores,p,**kw)['trade_journal']
    a=run_portfolio_execution(-scores,p,**kw)['trade_journal']
    dates=b['dates']
    scope=dict(data_start=str(p.index[0].date()),data_end=dates[-1],metric_start=dates[0],metric_end=dates[-1],universe='synthetic_fixture',
        protocol_name='fixture',protocol_version='1',protocol_hash=b['identity']['protocol_hash'],code_version='test',data_version='test',
        phase='exploration',holdout_touched=False,feedback_allowed=True,label_available=dates[-1],data_source='fixture',exploration_cutoff=dates[-1])
    pool=[dict(factor_id='base',expression='rank(close)',params={},weight=1.,version='fixture-v1')]
    return b,a,scope,pool

def feedback(pair,**kw):
    b,a,s,p=pair
    return paired_feedback('candidate',baseline=b,augmented=a,scope=s,pool=p,expression='rank(-close)',risk_metric='max_drawdown',**kw)

def test_full_decision_contract(pair):
    f=feedback(pair);r=f.prompt_record()
    assert {'delta_net_utility','delta_turnover','delta_cost','delta_risk'}<=r['delta_metrics'].keys()
    assert r['baseline_pool_hash']==content_hash(pair[3])
    ci=r['confidence_interval']['delta_net_utility'];assert ci['method']=='paired moving block bootstrap' and ci['n_days']==64
    assert 'not total' in r['metric_definitions']['cost']
    assert r['suggestion_authority']=='advisory_only'
    assert json.loads(render_feedback([f]))[0]==r

@pytest.mark.parametrize('where',['scope','uncertainty','error_location','confidence_interval'])
def test_nested_sealed_provenance_never_reaches_model(pair,where):
    f=feedback(pair);getattr(f,where)['payload']={'source_partition':'forward_final','reason':'SEALED_SECRET'}
    assert render_feedback([f])=='[]'

@pytest.mark.parametrize('part',['holdout','confirm','final','forward','unknown'])
def test_whole_record_excluded(pair,part):
    f=feedback(pair);f.partition=part;f.reason='SEALED_SECRET';f.suggested_next_action='SEALED_SECRET'
    assert render_feedback([f])=='[]'

def test_malformed_record_does_not_break_batch(pair):
    f=feedback(pair);bad=copy.deepcopy(f);bad.scope['extra']=float('nan')
    assert len(json.loads(render_feedback([bad,f])))==1
    bad=copy.deepcopy(f);bad.scope.pop('holdout_touched')
    assert render_feedback([bad])=='[]'
    assert render_feedback([f],max_records=0)=='[]'

def test_ci_metric_mismatch(pair):
    f=feedback(pair);f.confidence_interval['delta_net_utility']['metric']='ic'
    assert render_feedback([f])=='[]'

def test_noncomparable_or_tampered_journal(pair):
    b,a,s,p=copy.deepcopy(pair);a['daily'][0]['equity_cents']+=1
    with pytest.raises(ValueError):paired_feedback('x',baseline=b,augmented=a,scope=s,pool=p)
    b,a,s,p=copy.deepcopy(pair);a['identity']['cost_hash']='other';a['sha256']=content_hash({k:v for k,v in a.items() if k!='sha256'})
    with pytest.raises(ValueError,match='identity'):paired_feedback('x',baseline=b,augmented=a,scope=s,pool=p)

def test_risk_missing_and_unknown_pool_not_zero(pair):
    b,a,s,p=copy.deepcopy(pair);f=paired_feedback('x',baseline=b,augmented=a,scope=s,pool=p)
    r=f.prompt_record();assert 'delta_risk' not in r['delta_metrics'] and 'delta_risk' in r['missing_metrics']
    p[0].pop('weight')
    with pytest.raises(ValueError,match='Pool'):paired_feedback('x',baseline=b,augmented=a,scope=s,pool=p)

def test_actual_agent_context_contains_decision_feedback(pair,monkeypatch):
    from certalpha.llm_adapter import HypothesisAgent
    f=feedback(pair);agent=HypothesisAgent(client=None,research_feedback=[f],pool_context={'factors':pair[3],'pool_hash':content_hash(pair[3])})
    monkeypatch.setattr(agent,'_fetch_web_evidence',lambda *a,**k:[])
    ctx=agent.build_context([],query='test')
    assert 'delta_net_utility' in ctx and 'delta_cost' in ctx and f.baseline_pool_hash in ctx
    class Captured(Exception): pass
    class Client:
        def chat(self,system,user):
            assert 'delta_net_utility' in user and 'delta_cost' in user and f.baseline_pool_hash in user
            raise Captured()
    agent.client=Client()
    with pytest.raises(Captured):agent.propose([],seq=1,query='test',data_source='csmar')

def test_function_feedback_consumer_preserves_contract(pair):
    from certalpha.hybrid_miner import FunctionLibrary
    f=feedback(pair)
    text=FunctionLibrary.feedback_text(None,[{'research_feedback':f.prompt_record()}])
    assert 'delta_risk' in text and f.baseline_pool_hash in text

def test_small_sample_has_no_fabricated_interval(pair):
    from certalpha.trade_journal import _tables
    b,a,s,p=copy.deepcopy(pair)
    for j in (b,a):
        j['days']=j['days'][:8];j['dates']=[d['exec_date'] for d in j['days']]
        j.update(_tables(j));j['sha256']=content_hash({k:v for k,v in j.items() if k!='sha256'})
    s['metric_end']=b['dates'][-1]
    f=paired_feedback('x',baseline=b,augmented=a,scope=s,pool=p)
    r=f.prompt_record()
    assert r['failure_category']=='statistical_insufficient'
    assert r['confidence_interval']['delta_net_utility']['status']=='not_estimated'
    assert 'low' not in r['confidence_interval']['delta_net_utility']

@pytest.mark.parametrize('failure,category',[('parse','technical_error'),('data_insufficiency','data_insufficient'),('statistical_insufficiency','statistical_insufficient'),('economic_increment_insufficient','economic_increment_insufficient')])
def test_failure_categories(failure,category):
    f=ResearchFeedback('x',partition='implementation',failure_type=failure)
    assert f.prompt_record()['failure_category']==category

@pytest.mark.parametrize("flat_volume", [False, True])
def test_bound_loop_delivers_feedback_to_next_proposal(pair,tmp_path,flat_volume):
    from certalpha.contribution_loop import run_loop
    from certalpha.evaluation_protocol import load_registry
    from dataclasses import dataclass
    scores,panel=_panel(65,3)
    if not flat_volume:
        # A volume-ranked proposal needs cross-sectional variation to pass signal().
        for i, code in enumerate(panel["volume"].columns):
            volume = 2_000_000 + i * 100_000
            panel["volume", code] = volume
            panel["amount", code] = panel["close", code] * volume
    b,a,scope,pool=copy.deepcopy(pair)
    pool[0]['direction']=1
    candidate=dict(factor_id='new',expression='rank(-close)',direction=1)
    registry=tmp_path/'registry.json';registry.write_text(json.dumps(load_registry()),encoding='utf8')
    from certalpha.spec import FactorSpec
    from certalpha.generation_guard import REGISTRY
    def Proposal():
        return FactorSpec(factor_id='next', hypothesis=REGISTRY['low_volume'][2].format(window=3),
            economic_rationale='exploratory only', expression='rank(-ts_mean(volume,3))',
            params={'family':'volume','direction_contract':{'hypothesis_key':'low_volume','window':3,'position_direction':1}})
    class Agent:
        def propose(self,*args,**kw):
            r=json.loads(render_feedback(self.research_feedback))[0]
            assert r['baseline_pool_hash']==self.pool_context['pool_hash']
            assert 'delta_cost' in r['delta_metrics']
            proposal=Proposal()
            plan=next(p for p in self.navigation.plans if p['knowledge_id']=='volume')
            proposal.params['navigation_plan']=dict(card_hash=self.navigation.card['card_hash'],plan_id=plan['plan_id'],
                difference='volume vs price fixture',expected_tradeoff='unknown',test='paired evaluation',stop='insufficient evidence')
            return proposal
    out=run_loop(tmp_path/'loop',panel=panel,baseline_scores=scores,candidate_scores=-scores,pool=pool,candidate=candidate,
        scope=scope,actions=[],registry_path=registry,execution=dict(top_n=1,rebalance_days=5,capital_cny=100000),agent=Agent())
    if flat_volume:
        assert out['generation']=='failed' and out['error_type']=='FlatSignal'
    else:
        assert out['generation']=='generated_and_formula_checked'
    assert not out['candidate_accepted']
    r=json.loads((tmp_path/'loop/feedback.json').read_text(encoding='utf8'))
    contract=json.loads((tmp_path/'loop/contract.json').read_text(encoding='utf8'))
    assert r['evidence_ids'][0]==contract['sha256']
    assert r['metric_definitions']['risk']==contract['risk_metric']

def test_fixed_model_adapter_requires_verified_execution(pair):
    from certalpha.incremental_evaluation import decision_feedback_from_increment
    b,a,s,p=pair
    result={'status':'exploration_only','scope':{'risk_metric':'max_drawdown'},'execution_comparison':{'status':'computed','arms':{'baseline':{'trade_journal':b},'augmented':{'trade_journal':a}}}}
    f=decision_feedback_from_increment(result,candidate_id='x',pool=p,feedback_scope=s)
    assert 'delta_risk' in f.prompt_record()['delta_metrics']
    result['status']='forward_final'
    with pytest.raises(ValueError):decision_feedback_from_increment(result,candidate_id='x',pool=p,feedback_scope=s)


def test_sealed_pool_metadata_is_rejected(pair):
    b,a,s,p=copy.deepcopy(pair);p[0]['source_partition']='forward_final'
    with pytest.raises(ValueError,match='provenance'):paired_feedback('x',baseline=b,augmented=a,scope=s,pool=p)

def test_unrecognized_risk_does_not_silently_change_definition(pair):
    b,a,s,p=pair
    with pytest.raises(ValueError,match='risk'):paired_feedback('x',baseline=b,augmented=a,scope=s,pool=p,risk_metric='selected_after_results')



def test_custom_agent_cannot_bypass_snapshot_direction_guard(pair, tmp_path):
    from certalpha.contribution_loop import run_loop
    from certalpha.evaluation_protocol import load_registry
    from certalpha.spec import FactorSpec
    from certalpha.generation_guard import REGISTRY
    scores,panel=_panel(65,3)
    b,a,scope,pool=copy.deepcopy(pair);pool[0]['direction']=1
    registry=tmp_path/'registry.json';registry.write_text(json.dumps(load_registry()),encoding='utf8')
    class Agent:
        def propose(self,*args,**kw):
            return FactorSpec(factor_id='bad',hypothesis=REGISTRY['low_volume'][2].format(window=3),
                economic_rationale='exploration',expression='rank(ts_mean(volume,3))',
                params={'family':'volume','direction_contract':{'hypothesis_key':'low_volume','window':3,'position_direction':1}})
    out=run_loop(tmp_path/'loop',panel=panel,baseline_scores=scores,candidate_scores=-scores,pool=pool,
        candidate=dict(factor_id='new',expression='rank(-close)',direction=1),scope=scope,actions=[],
        registry_path=registry,execution=dict(top_n=1,rebalance_days=5,capital_cny=100000),agent=Agent())
    assert out['generation']=='failed'
    report=json.loads((tmp_path/'loop/next_candidate_guard.json').read_text(encoding='utf8'))
    assert 'DIRECTION_CONTRADICTION' in report['issues']
    assert not (tmp_path/'loop/next_candidate.json').exists()
