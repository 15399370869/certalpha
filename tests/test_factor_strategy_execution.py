import json

import pytest

from certalpha.factor_forward_accounts import factor_execution
from certalpha.llm_adapter import HypothesisAgent
from certalpha.portfolio_execution import run_portfolio_execution, PortfolioExecutionError
from certalpha.spec import FactorSpec
from certalpha.trading_design import validate_design, identity
from test_portfolio_execution_layer import _panel


def strategy(top=2, hold=3):
    return dict(schema='trading-design/v2', label_horizon_days=5,
                expected_holding_days=hold, rebalance_days=hold, signal_update_days=1,
                smoothing={'method': 'none', 'window': 1}, buffer={'method': 'none'},
                cost_assumption_ref='portfolio_execution@6.0.0',
                selection={'method': 'top_k', 'top_n': top, 'weighting': 'equal'})


def test_strategy_persists_and_controls_execution():
    scores, panel = _panel(30, 8)
    for count, hold in [(2, 3), (5, 7)]:
        design = strategy(count, hold)
        spec = FactorSpec('new', 'hypothesis', 'rationale', 'rank(close)', params={'trading_design': design})
        assert json.loads(spec.to_json())['params']['trading_design'] == design
        result = run_portfolio_execution(scores, panel, corporate_actions=[], trading_design=design)
        journal = result['trade_journal']
        buys = [r for r in journal['orders'] if r['signal_date'] == str(panel.index[0].date())]
        assert len({r['instrument'] for r in buys}) == count
        assert {r['signal_date'] for r in journal['orders']} <= {str(d.date()) for d in panel.index[:-1:hold]}
    with pytest.raises(PortfolioExecutionError, match='top_n'):
        run_portfolio_execution(scores, panel, corporate_actions=[], top_n=30, trading_design=strategy())
    assert identity('rank(close)', strategy(2))['configuration_hash'] != identity('rank(close)', strategy(5))['configuration_hash']


def test_existing_and_new_forward_rules_are_distinct():
    contract = {'execution': {'top_n': 30, 'rebalance_days': 5}}
    old = {'direction': 1}
    assert factor_execution(contract, old) == contract['execution']
    new = {'direction': 1, 'trading_design': strategy(4, 2)}
    assert factor_execution(contract, new)['top_n'] == 4
    assert factor_execution(contract, new)['rebalance_days'] == 2
    broken = strategy()
    broken.pop('selection')
    with pytest.raises(ValueError):
        validate_design(broken)


def test_new_generation_requires_complete_strategy():
    agent = HypothesisAgent(client=None)
    agent._require_trading_design = True
    agent._require_trading_strategy = True
    agent.cost_assumption_ref = 'portfolio_execution@6.0.0'
    payload = {'hypothesis': 'test', 'economic_rationale': 'test', 'expression': 'rank(close)',
               'params': {'trading_design': strategy(), 'direction': 1}}
    assert agent._spec_from_dict(payload, 1, '2026-11-05').params['trading_design']['selection']['top_n'] == 2
    payload['params'].pop('direction')
    with pytest.raises(ValueError, match='explicit direction'):
        agent._spec_from_dict(payload, 1, '2026-11-05')


def test_generation_repairs_invalid_contract_without_filling_parameters(monkeypatch):
    valid = {'hypothesis': 'test', 'economic_rationale': 'test', 'expression': 'rank(close)',
             'params': {'trading_design': strategy(), 'direction': 1}}
    invalid = json.loads(json.dumps(valid))
    invalid['params']['trading_design']['direction'] = invalid['params'].pop('direction')
    class ScriptedClient:
        model = 'test-model'
        temperature = 0
        def __init__(self):
            self.calls = 0
        def chat(self, *args):
            self.calls += 1
            return json.dumps(invalid if self.calls == 1 else valid)
    client = ScriptedClient()
    agent = HypothesisAgent(client=client)
    agent.cost_assumption_ref = 'portfolio_execution@6.0.0'
    agent.principle_gate = False
    monkeypatch.setattr(agent, 'build_context', lambda *args, **kwargs: 'test context')
    spec = agent.propose([], seq=1, data_source='price_volume')
    assert client.calls == 2
    assert spec.params['direction'] == 1
    assert spec.params['trading_design'] == strategy()


def test_principles_repairs_invalid_json_using_same_client():
    from certalpha.principles import explain_principles
    class RepairClient:
        task = {'task_id': 'same-task'}
        def __init__(self):
            self.calls = 0
        def chat(self, *args):
            self.calls += 1
            return '{"math": "invalid \\sigma"}' if self.calls == 1 else json.dumps(
                {'math': 'math explanation', 'econ': 'economic explanation', 'finance': 'finance explanation'})
    client = RepairClient()
    spec = FactorSpec('new', 'hypothesis', 'rationale', 'rank(close)')
    assert explain_principles(spec, client)['source'] == 'llm'
    assert client.calls == 2
    assert client.stage == 'principles_json_repair'
