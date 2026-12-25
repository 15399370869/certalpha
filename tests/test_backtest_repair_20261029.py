from copy import deepcopy
from pathlib import Path
import pandas as pd
import pytest
from certalpha.universe_coverage import replay_membership
from certalpha.strict_execution_inputs import SettlementBook, opening_records, compare_execution_journals
from certalpha.portfolio_execution import run_portfolio_execution, safe_portfolio_execution
from certalpha.trade_journal import validate_journal
from test_portfolio_execution_layer import _panel

REGISTRY = str(Path(__file__).resolve().parents[1] / "profiles/pku_certalpha/evaluation_protocol_registry_opening_v1.json")


def fixture():
    scores, panel = _panel(n_days=12, n_stocks=2)
    panel.attrs['universe_coverage'] = {'membership_complete': True, 'status': 'SYNTHETIC_TEST',
        'daily': [{'date': str(d.date()), 'panel_members': 2} for d in panel.index]}
    rows = []
    for d in panel.index[1:]:
        for code in scores.columns:
            rows.append({'date': str(d.date()), 'instrument': code,
                'source_ref': 'synthetic fixture', 'source_sha256': 'a' * 64,
                'auction_at': f'{d.date()}T09:25:00+08:00',
                'status_known_at': f'{d.date()}T09:00:00+08:00',
                'auction_price_cny': float(panel.at[d, ('open', code)]),
                'auction_volume_shares': 2_000_000, 'listed': True, 'st': False,
                'suspended': False, 'buy_allowed': True, 'sell_allowed': True,
                'at_upper_limit': False, 'at_lower_limit': False})
    return scores, panel, rows


def run(scores, panel, rows, actions=()):
    return run_portfolio_execution(scores, panel, corporate_actions=list(actions), opening_auction_rows=rows,
        protocol_registry_path=REGISTRY, top_n=1, rebalance_days=5, capital_cny=100000)


def event(**kwargs):
    return {'event_id': 'div1', 'instrument': '000001', 'record_date': '2022-01-04',
            'ex_date': '2022-01-05', 'pay_date': '2022-01-10', 'cash_dividend_per_share': 0.1234,
            'split_numerator': 1, 'split_denominator': 1,
            'cash_available_at': '2022-01-10T09:00:00+08:00',
            'cash_tax_basis': 'synthetic net cash', 'source_ref': 'synthetic', **kwargs}


def test_missing_seed_never_infers_from_future_removal():
    ev = pd.DataFrame({'dt': ['2020-01-03'], 'code': ['000001'], 'Chgsmp04': [2]})
    m = replay_membership(pd.date_range('2020-01-01', periods=3), ['000001'], ev, '000300')
    assert not m.any().any()
    assert m.attrs['universe_coverage']['status'] == 'INCOMPLETE'


def test_seed_future_and_bad_cardinality_rejected():
    ev = pd.DataFrame(columns=['dt', 'code', 'Chgsmp04'])
    seed = {'index_code': '000300', 'members': ['000001'], 'effective_date': '2020-01-01', 'available_date': '2020-01-04'}
    with pytest.raises(ValueError, match='available'):
        replay_membership(['2020-01-02'], ['000001'], ev, '000300', seed)
    seed['available_date'] = '2020-01-01'
    with pytest.raises(ValueError, match='complete'):
        replay_membership(['2020-01-02'], ['000001'], ev, '000300', seed)


def test_receivable_survives_sale_and_only_becomes_cash_on_payment():
    b = SettlementBook([event()], '2022-01-03')
    b.after_close('2022-01-04', {'000001': 100})
    actions, sellable = b.before_open('2022-01-05', {'000001': 100})
    assert actions == [] and b.receivable_cents == 1234
    b.after_close('2022-01-05', {})
    actions, _ = b.before_open('2022-01-10', {})
    assert actions[0].cash_amount_cents == 1234 and b.receivable_cents == 0


def test_bonus_shares_locked_until_availability():
    b = SettlementBook([event(cash_dividend_per_share=0, split_numerator=3, split_denominator=2,
                             share_available_date='2022-01-10')], '2022-01-03')
    b.after_close('2022-01-04', {'000001': 200})
    actions, available = b.before_open('2022-01-05', {'000001': 200})
    assert actions[0].share_credit_qty == 100 and available['000001'] == 200
    _, available = b.before_open('2022-01-06', {'000001': 300})
    assert available['000001'] == 200
    _, available = b.before_open('2022-01-10', {'000001': 300})
    assert available['000001'] == 300


def test_unknown_record_holdings_or_payment_date_rejected():
    b = SettlementBook([event()], '2022-01-03')
    with pytest.raises(ValueError, match='record-date'):
        b.before_open('2022-01-05', {})
    with pytest.raises(ValueError, match='payment date'):
        SettlementBook([event(pay_date=None)], '2022-01-03')


def test_strict_opening_rejects_future_status_and_missing_observation():
    s, p, rows = fixture()
    late = deepcopy(rows)
    late[0]['status_known_at'] = late[0]['auction_at']
    with pytest.raises(ValueError, match='submission'):
        opening_records(late, p.index, s.columns)
    with pytest.raises(Exception, match='开盘观测缺失'):
        run(s, p, rows[1:])


def test_strict_fills_invariant_to_execution_day_high_low_volume():
    s, p, rows = fixture()
    a = run(s, p, rows)
    modified = p.copy(deep=True)
    # One-price flags and full-session extrema must never influence auction fills.
    modified.loc[:, 'is_one_price_limit_up'] = False
    modified.loc[:, 'is_one_price_limit_down'] = True
    modified.loc[:, 'high'] = 1000000.
    modified.loc[:, 'low'] = 0.01
    # ADV at previous close affects the cost scenario, so leave historical volume
    # intact; changing future volume cannot change that day's opening fill.
    modified.loc[modified.index[-1], 'volume'] = 1
    modified.loc[modified.index[-1], 'amount'] = 1
    modified.loc[modified.index[-1], 'is_st'] = True
    modified.loc[modified.index[-1], 'is_suspended'] = True
    modified.loc[modified.index[-1], 'is_listed'] = False
    modified.loc[modified.index[-1], 'is_delisted'] = True
    b = run(s, modified, rows)
    assert a['trade_journal']['trades'] == b['trade_journal']['trades']
    assert not a['execution_evidence']['opening_fill_certified']
    validate_journal(a['trade_journal'])


def test_strict_cash_settlement_reconciles_full_journal():
    s, p, rows = fixture()
    a = run(s, p, rows, [event()])
    daily = {r['date']: r for r in a['trade_journal']['daily']}
    assert daily['2022-01-05']['receivable_cents'] > 0
    assert daily['2022-01-05']['corporate_action_cash_cents'] == 0
    assert daily['2022-01-10']['receivable_cents'] == 0
    assert daily['2022-01-10']['corporate_action_cash_cents'] > 0
    validate_journal(a['trade_journal'])
    last = a['trade_journal']['daily'][-1]['equity_cents'] / a['trade_journal']['initial_cash_cents'] - 1
    assert a['summary']['net_return'] == pytest.approx(last)


def test_same_protocol_benchmark_and_mismatch_rejection():
    s, p, rows = fixture()
    a = run(s, p, rows)['trade_journal']
    b = run(-s, p, rows)['trade_journal']
    c = compare_execution_journals(a, b)
    assert c['delta_u'] == pytest.approx(c['candidate_net_return'] - c['baseline_net_return'])
    other = p.copy()
    other.loc[other.index[-1], ('close', '000001')] += 0.01
    changed = run(-s, other, rows)['trade_journal']
    with pytest.raises(ValueError, match='data_hash'):
        compare_execution_journals(a, changed)


def test_source_bound_mode_does_not_silently_fall_back():
    s, p, rows = fixture()
    bad = safe_portfolio_execution(s, p, corporate_actions=[], protocol_registry_path=REGISTRY)
    assert bad['status'] == 'INSUFFICIENT_EXECUTION_EVIDENCE'
    assert bad['summary']['net_return'] is None


def test_date_only_dividend_does_not_fund_payment_day_open():
    b = SettlementBook([event(cash_available_at=None)], '2022-01-03')
    b.after_close('2022-01-04', {'000001': 100})
    b.before_open('2022-01-05', {'000001': 100})
    actions, _ = b.before_open('2022-01-10', {})
    assert actions == [] and b.receivable_cents == 1234
    actions, _ = b.before_open('2022-01-11', {})
    assert actions[0].cash_amount_cents == 1234


def test_shared_sellable_inventory_caps_multiple_orders():
    from test_execution_audit_20261029 import world, order
    from certalpha.execution_schema import Side
    from certalpha.execution_core import run_day
    kw = world(qty=500)
    kw.update(sellable_positions={'A': 300}, prior_orders=(order('s1', Side.SELL, 200), order('s2', Side.SELL, 200)))
    r = run_day(**kw)
    assert sum(f.fill_qty for f in r.fills) == 300
    assert r.positions_end == {'A': 200}


def test_star_minimum_and_step_and_empty_rebalance_exit():
    from test_execution_audit_20261029 import world, SD
    from certalpha.execution_schema import SignalRow
    from certalpha.execution_core import run_day
    kw = world(qty=0)
    kw['signals'] = (SignalRow(date=SD, instrument='A', score=1., model_id='test', fold_id='test', prediction_hash='test'),)
    kw.update(decision_prices={'A': 3000}, order_size_rules={'A': (200, 1)})
    r = run_day(**kw)
    assert r.orders[0].intent_qty == 333
    kw['decision_prices'] = {'A': 10000}
    assert not run_day(**kw).orders  # only 100 shares affordable at frozen size price
    kw = world(qty=500)
    kw.update(force_rebalance=True, sellable_positions={'A': 500})
    assert run_day(**kw).positions_end == {}


def test_order_quantity_does_not_use_future_auction_price():
    from test_execution_audit_20261029 import world, SD, ED
    from certalpha.execution_schema import SignalRow, MarketBar
    from certalpha.execution_core import run_day
    kw = world(qty=0)
    kw.update(signals=(SignalRow(date=SD, instrument='A', score=1., model_id='test', fold_id='test', prediction_hash='test'),),
              decision_prices={'A': 1000})
    a = run_day(**kw)
    kw['bars_exec'] = {'A': MarketBar.from_record(dict(date=ED,instrument='A',open=20.,high=20.,low=20.,close=20.,volume=100000,amount=2000000.))}
    b = run_day(**kw)
    assert a.orders[0].intent_qty == b.orders[0].intent_qty == 1000


def test_journal_rejects_fabricated_receivable_even_with_recomputed_hash():
    from certalpha.evaluation_protocol import content_hash
    s, p, rows = fixture()
    j = run(s, p, rows, [event()])['trade_journal']
    j['settlement']['2022-01-05']['receivables'][0]['cash_cents'] += 100
    j['sha256'] = content_hash({k:v for k,v in j.items() if k != 'sha256'})
    with pytest.raises(ValueError):
        validate_journal(j)


def test_full_window_suspension_does_not_remove_member(monkeypatch):
    from types import SimpleNamespace
    from certalpha import pit_data
    idx = pd.date_range('2022-01-03', periods=3)
    frame = pd.DataFrame({'000001': [10., 10., 10.]}, index=idx)
    bundle = SimpleNamespace(close=frame, open_=frame, high=frame, low=frame, volume=frame,
        amount=frame, row_exists=frame.notna(), codes=['000001'],
        panel=pd.concat({'close': frame}, axis=1))
    members = pd.DataFrame(True, index=idx, columns=['000001', '000002'])
    members.attrs['universe_coverage'] = {'membership_complete': True}
    monkeypatch.setattr(pit_data._csmar, 'load_price_bundle', lambda *args: bundle)
    monkeypatch.setattr(pit_data._csmar, 'universe_mask_from_events', lambda *args, **kwargs: members)
    b, _ = pit_data._load_base_bundle(idx[0], idx[-1], 'hs300')
    assert b.universe_mask['000002'].all()
    assert b.close['000002'].isna().all()
    assert not b.row_exists['000002'].any()
