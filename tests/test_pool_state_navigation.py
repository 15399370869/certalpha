import copy
import json
from pathlib import Path
import pytest
from certalpha.evaluation_protocol import content_hash
from certalpha.pool_state_card import build_pool_state, formula_keys, snapshot_capabilities
from certalpha.research_navigation import NavigationSession, NavigationBudgetError, rank_research_plans
from test_generation_guard import panel, payload as legacy_payload, ScriptedClient


def payload(*args, **kwargs):
    value=legacy_payload(*args, **kwargs)
    value["params"]["direction"]=1
    value["params"]["trading_design"].update(schema="trading-design/v2",
        selection={"method":"top_k","top_n":20,"weighting":"equal"})
    return value
from certalpha.generation_guard import bind_snapshot


@pytest.fixture
def inputs():
    data = panel(); contract = bind_snapshot(data)
    scope = dict(data_start='2020-01-01', data_end='2020-01-25', metric_start='2020-01-02',
        metric_end='2020-01-25', universe='fixture', protocol_name='fixture', protocol_version='1',
        protocol_hash='p', data_version='d', code_version='c', phase='exploration',
        holdout_touched=False, feedback_allowed=True, label_available='2020-01-25',data_source='fixture',exploration_cutoff='2020-01-25')
    factors = [dict(factor_id='old', expression='rank(close)', direction=1, params={'family':'price_volume'})]
    pool = dict(factors=factors, pool_hash=content_hash(factors), kind='exploration')
    budget = {k:dict(limit=n, used=0, reserved=0, evidence_id='activity-contract')
              for k,n in [('calls',2),('candidates',2),('evaluations',0)]}
    return dict(pool=pool, scope=scope, asof='2020-01-25', capabilities=snapshot_capabilities(contract,'2020-01-25'), budget=budget)


def nav_params(nav, key='volume'):
    plan = next(p for p in nav.plans if p['knowledge_id']==key)
    return dict(card_hash=nav.card['card_hash'], plan_id=plan['plan_id'],
        difference='成交量信息，与当前价格水平基线区分；尚无独立性证明',
        expected_tradeoff='换手与成本敏感度待检验', test='同口径固定基线配对评价', stop='证据不足时停止晋级')


def test_unknown_is_not_a_proven_gap_and_sort_is_stable(inputs):
    card=build_pool_state(**inputs); plans=rank_research_plans(card)
    assert card['unknown_mechanism_ids']==['old']
    assert all(p['coverage']=='NOT_OBSERVED_WITH_UNKNOWN_METADATA' for p in plans)
    assert plans==rank_research_plans(card)
    quality=next(p for p in plans if p['mechanism']=='profitability_quality')
    assert quality['status']=='BLOCKED_PREREQUISITES'
    assert 'PUBLICATION_TIMING_UNPROVEN' in quality['blockers']
    assert not card['economic_complementarity_proven']


def test_window_signature_does_not_erase_economic_constants(inputs):
    a,b=formula_keys('rank(ts_mean(close,5)+2)'),formula_keys('rank(ts_mean(close,20)+2)')
    assert a[0]!=b[0] and a[1]==b[1]
    assert a[1]!=formula_keys('rank(ts_mean(close,5)+3)')[1]
    factors=[dict(factor_id=str(k),expression=f'rank(ts_mean(close,{k}))',direction=1,mechanism='momentum') for k in (5,20)]
    inputs['pool']=dict(factors=factors,pool_hash=content_hash(factors))
    card=build_pool_state(**inputs)
    assert card['output_overlap'][0]['kind']=='window_variant'
    assert not card['output_overlap'][0]['predictive_redundancy_proven']


def observation(inputs, **overrides):
    return dict(kind='trading', scope=inputs['scope'], pool_hash=inputs['pool']['pool_hash'],
        label_available=inputs['asof'], n_days=24, cost_policy={'bps':20}, evidence_ids=['observation-artifact'],
        mechanism='volume', metrics={'turnover':.8}, **overrides)


@pytest.mark.parametrize('change', ['future','sealed','different_pool','different_data','missing_cost'])
def test_invalid_observations_never_reach_prompt(inputs,change):
    row=copy.deepcopy(observation(inputs)); row['secret']='DO_NOT_LEAK'
    if change=='future': row['label_available']='2020-01-26'
    elif change=='sealed': row['nested']={'phase':'confirmation'}
    elif change=='different_pool': row['pool_hash']='elsewhere'
    elif change=='different_data': row['scope']['data_version']='other'
    else: row.pop('cost_policy')
    card=build_pool_state(**inputs,observations=[row])
    assert not card['observations'] and card['quarantined']
    assert 'DO_NOT_LEAK' not in NavigationSession(card).prompt()


def test_ic_series_overlap_is_not_output_correlation(inputs):
    inputs['pool']['factors'].append(dict(factor_id='other',expression='rank(volume)',direction=1))
    inputs['pool']['pool_hash']=content_hash(inputs['pool']['factors'])
    row=dict(kind='ic_series_correlation',factors=['old','other'],value=.9,n_days=40,n_stocks=20,
        pool_hash=inputs['pool']['pool_hash'],scope=inputs['scope'],available_at=inputs['asof'],evidence_ids=['correlation-artifact'])
    card=build_pool_state(**inputs,overlaps=[row])
    assert card['output_overlap'][0]['kind']=='ic_series_correlation'
    assert not any(r['kind']=='factor_output_rank_correlation' for r in card['output_overlap'])


def test_card_and_pool_tampering_fail(inputs):
    card=build_pool_state(**inputs); card['asof']='2030-01-01'
    with pytest.raises(ValueError,match='changed'): NavigationSession(card)
    nav=NavigationSession(build_pool_state(**inputs))
    with pytest.raises(ValueError,match='identity'):nav.verify({'factors':[], 'pool_hash':'bad'})
    nav.plans[0]['status']='BLOCKED'
    with pytest.raises(ValueError,match='plan'):nav.prompt()


def test_unknown_and_exhausted_budget_block_before_generation(inputs):
    from certalpha.llm_adapter import HypothesisAgent
    for budget in (None,{**inputs['budget'],'calls':dict(limit=0,used=0,reserved=0,evidence_id='activity')}):
        nav=NavigationSession(build_pool_state(**{**inputs,'budget':budget}))
        client=ScriptedClient([]); agent=HypothesisAgent(client,navigation=nav,pool_context=inputs['pool'])
        with pytest.raises(NavigationBudgetError):agent.propose([],seq=1)
        assert not client.calls


def test_reservation_precedes_work_and_failed_calls_are_charged(inputs):
    events=[]; nav=NavigationSession(build_pool_state(**inputs),event_sink=events.append)
    class Broken:
        def chat(self,*args):
            assert events[-1]['kind']=='calls'
            raise RuntimeError('provider unavailable')
    nav.begin_candidate('test'); client=nav.client(Broken())
    with pytest.raises(RuntimeError):client.chat('s','u')
    with pytest.raises(RuntimeError):client.chat('s','u')
    with pytest.raises(NavigationBudgetError):client.chat('s','u')
    assert nav.budget['calls']['used']==2 and nav.budget['candidates']['used']==2
    def broken_sink(event):raise OSError('disk full')
    nav=NavigationSession(build_pool_state(**inputs),event_sink=broken_sink)
    with pytest.raises(OSError):nav.begin_candidate('test')
    assert nav.budget['candidates']['used']==0


def test_actual_agent_receives_card_and_returns_bound_plan(inputs,monkeypatch):
    from certalpha.llm_adapter import HypothesisAgent
    nav=NavigationSession(build_pool_state(**inputs)); response=payload()
    response['params']['navigation_plan']=nav_params(nav)
    client=ScriptedClient([response]); agent=HypothesisAgent(client,navigation=nav,pool_context=inputs['pool'],generation_contract=bind_snapshot(panel()))
    monkeypatch.setattr(agent,'_fetch_web_evidence',lambda *a,**kw:[])
    assert agent.plan_directions('test') and not client.calls
    result=agent.propose([],seq=1,data_source='csmar')
    assert result.params['navigation_binding']['status']=='UNEVALUATED_RESEARCH_PROPOSAL'
    assert nav.card['card_hash'] in client.calls[0][1]
    assert 'expected_tradeoff' in client.calls[0][1] and agent.client is client


def test_generated_window_variant_rejected_before_evaluation(inputs):
    inputs['pool']['factors'][0]['expression']='rank(-ts_mean(volume,20))'
    inputs['pool']['pool_hash']=content_hash(inputs['pool']['factors'])
    nav=NavigationSession(build_pool_state(**inputs))
    with pytest.raises(ValueError,match='window variant'):
        nav.validate_proposal('rank(-ts_mean(volume,5))',{'navigation_plan':nav_params(nav)})


def test_candidate_overlap_does_not_inflate_existing_mechanism_coverage(inputs):
    candidate=dict(factor_id='prior',expression='rank(-ts_mean(volume,20))',direction=1,mechanism='volume')
    card=build_pool_state(**inputs,candidates=[candidate]);nav=NavigationSession(card)
    assert 'volume' not in card['mechanisms'] and card['candidate_inventory'][0]['mechanism']=='volume'
    with pytest.raises(ValueError,match='window variant'):
        nav.validate_proposal('rank(-ts_mean(volume,5))',{'navigation_plan':nav_params(nav)})


def test_function_generator_and_evaluator_use_same_budget(inputs):
    from certalpha.hybrid_miner import FunctionFactory,evaluate_function
    nav=NavigationSession(build_pool_state(**inputs))
    client=ScriptedClient([dict(factor_id='function',hypothesis='test',rationale='test',
        code="def factor(data):\n    return -data['volume']",params={'navigation_plan':nav_params(nav)})])
    candidate=FunctionFactory.generate(client,'test',navigation=nav)
    assert candidate.navigation_binding['card_hash']==nav.card['card_hash']
    assert nav.card['card_hash'] in client.calls[0][1]
    with pytest.raises(NavigationBudgetError):evaluate_function(lambda d:pytest.fail('must not execute'),{},None,navigation=nav)


def test_evolution_evaluation_budget_blocks_even_seed_windows(inputs,tmp_path):
    from certalpha.llm_evolve import LLMEvolutionSearch
    data=panel(); nav=NavigationSession(build_pool_state(**inputs))
    search=LLMEvolutionSearch(ScriptedClient([]),data,data['close'],data.index[10],data.index[-1],[],workdir=str(tmp_path),navigation=nav)
    with pytest.raises(NavigationBudgetError):search._icir('rank(close)',data.index[0],data.index[-1])


def test_weak_ic_alone_does_not_change_priority(inputs):
    a=rank_research_plans(build_pool_state(**inputs))
    row=observation(inputs);row['kind']='conditional';row['metrics']={'rankic':0.0001}
    b=rank_research_plans(build_pool_state(**inputs,observations=[row]))
    assert [(p['knowledge_id'],p['priority_key']) for p in a]==[(p['knowledge_id'],p['priority_key']) for p in b]


def test_evolution_receives_state_card_and_checks_plan_before_metrics(inputs,tmp_path):
    from certalpha.llm_evolve import LLMEvolutionSearch
    nav=NavigationSession(build_pool_state(**inputs)); data=panel()
    class Client:
        calls=[]
        def chat(self,system,user):
            self.calls.append(user)
            return '- Final Alpha: rank(-ts_mean(volume,5))\nNAVIGATION_JSON: '+json.dumps({'navigation_plan':nav_params(nav)})
    client=Client()
    search=LLMEvolutionSearch(client,data,data['close'],data.index[10],data.index[-1],[],workdir=str(tmp_path),navigation=nav)
    with pytest.raises(NavigationBudgetError):search._evolve_one('rank(close)','rank(volume)',0)
    assert nav.card['card_hash'] in client.calls[0]
    assert nav.events[-1]['event']=='budget_blocked' and nav.events[-1]['kind']=='evaluations'


def test_snapshot_drift_blocks_before_evolution_call(inputs,tmp_path):
    from certalpha.llm_evolve import LLMEvolutionSearch
    nav=NavigationSession(build_pool_state(**inputs)); data=panel();data.iloc[0,0]=17
    with pytest.raises(ValueError,match='contract changed'):
        LLMEvolutionSearch(ScriptedClient([]),data,data['close'],data.index[10],data.index[-1],[],workdir=str(tmp_path),navigation=nav)


def test_structured_rule_cards_require_evidence_and_cannot_leak_sealed_data(inputs):
    from certalpha.research_navigation import MECHANISM_CARDS
    card=build_pool_state(**inputs); knowledge=copy.deepcopy(MECHANISM_CARDS[:1])
    with pytest.raises(ValueError,match='cite a rule'):rank_research_plans(card,knowledge)
    knowledge[0].update(kind='general_rule',evidence_ids=['kb:verified-rule'])
    assert 'kb:verified-rule' in rank_research_plans(card,knowledge)[0]['evidence_ids']
    knowledge[0]['scope']={'phase':'confirmation'}
    with pytest.raises(ValueError,match='Sealed'):rank_research_plans(card,knowledge)


def test_real_hypothesis_adapter_in_paired_loop_writes_navigation_chain(tmp_path,monkeypatch):
    from test_portfolio_execution_layer import _panel
    from certalpha.contribution_loop import run_loop
    from certalpha.llm_adapter import HypothesisAgent
    from certalpha.evaluation_protocol import load_registry
    scores,data=_panel(65,3); dates=[str(d.date()) for d in data.index]
    registry=load_registry()
    scope=dict(data_start=dates[0],data_end=dates[-1],metric_start=dates[1],metric_end=dates[-1],
        universe='synthetic_fixture',protocol_name='fixture',protocol_version='1',
        protocol_hash=content_hash(registry),data_version='fixture',code_version='fixture',phase='exploration',
        holdout_touched=False,feedback_allowed=True,label_available=dates[-1],data_source='fixture',exploration_cutoff=dates[-1])
    # Use the registry's actual protocol hash, exactly as the production journal does.
    from certalpha.portfolio_execution import run_portfolio_execution
    journal=run_portfolio_execution(scores,data,corporate_actions=[],top_n=1,rebalance_days=5,capital_cny=100000)['trade_journal']
    scope['protocol_hash']=journal['identity']['protocol_hash']
    pool=[dict(factor_id='base',expression='rank(close)',params={},weight=1.,version='fixture',direction=1)]
    class Client:
        calls=[]
        def chat(self,system,user):
            self.calls.append(user)
            response=payload();response['params']['navigation_plan']=nav_params(agent.navigation)
            return json.dumps(response)
    client=Client();agent=HypothesisAgent(client=client)
    monkeypatch.setattr(agent,'_fetch_web_evidence',lambda *a,**kw:[])
    path=tmp_path/'registry.json';path.write_text(json.dumps(registry),encoding='utf-8')
    out=run_loop(tmp_path/'activity',panel=data,baseline_scores=scores,candidate_scores=-scores,pool=pool,
        candidate=dict(factor_id='candidate',expression='rank(-close)',direction=1),scope=scope,actions=[],
        registry_path=path,execution=dict(top_n=1,rebalance_days=5,capital_cny=100000),agent=agent)
    assert out['generation']=='generated_and_formula_checked'
    card=json.loads((tmp_path/'activity/navigation_card.json').read_text(encoding='utf-8'))
    proposal=json.loads((tmp_path/'activity/next_candidate.json').read_text(encoding='utf-8'))
    assert proposal['navigation_card_hash']==card['card_hash']
    assert card['observations'] and len(client.calls)==1
    assert agent.navigation.budget['calls']['remaining']==0 and agent.navigation.budget['candidates']['remaining']==0
