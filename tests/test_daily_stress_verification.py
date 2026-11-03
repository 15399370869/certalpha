from copy import deepcopy
from decimal import Decimal
import pandas as pd
import pytest
from certalpha.daily_execution_stress import validate_stress, match_constraints
from certalpha.portfolio_execution import run_portfolio_execution
from certalpha.execution_verification import compare_report, prefix_replay, label_available
from certalpha.corporate_action_reconciliation import reconcile_actions
from certalpha.dividend_tax import personal_rate, cash_dividend_liabilities
from certalpha.trade_journal import validate_journal
from test_portfolio_execution_layer import _panel


def stress_panel():
    scores,p=_panel(n_days=15,n_stocks=2)
    for c in scores.columns:
        p['price_limit_up',c]=100.
        p['price_limit_down',c]=1.
        p['opening_reference_price',c]=p['close',c].shift(1)
    return scores,p


def test_real_ticks_enter_cash_and_reconcile():
    s,p=stress_panel()
    base=run_portfolio_execution(s,p,corporate_actions=[],top_n=1,daily_stress={'extra_ticks':0})
    tick=run_portfolio_execution(s,p,corporate_actions=[],top_n=1,daily_stress={'extra_ticks':1})
    validate_journal(tick['trade_journal'])
    a=next(f for d in base['trade_journal']['days'] for f in d['fills'])
    b=next(f for d in tick['trade_journal']['days'] for f in d['fills'])
    assert b['fill_price_cents']==a['fill_price_cents']+1
    assert tick['trade_journal']['identity']['execution_inputs_hash']!=base['trade_journal']['identity']['execution_inputs_hash']
    assert tick['daily_stress']['opening_fill_certified'] is False


def test_open_limit_not_only_whole_day_limit():
    c=validate_stress({})
    assert match_constraints(1100,11.,9.,10.,c)[:2]==(False,True)
    assert match_constraints(900,11.,9.,10.,c)[:2]==(True,False)
    assert match_constraints(1000,None,9.,10.,c)[:2]==(False,False)
    c=validate_stress({'max_buy_gap':.03})
    assert match_constraints(1040,11.,9.,10.,c)[0] is False


def test_market_order_rejected_before_replay():
    with pytest.raises(ValueError,match='LIMIT only'):validate_stress({'order_type':'FOK'})


def test_future_volume_cannot_change_first_fill_capacity():
    s,p=stress_panel()
    p2=p.copy();p2['volume']=p2['volume'].astype(float)
    p2.loc[p2.index[6],pd.IndexSlice['volume',:]]*=5
    p2.loc[p2.index[6],pd.IndexSlice['amount',:]]*=5
    a=run_portfolio_execution(s,p,corporate_actions=[],top_n=1,daily_stress={})
    b=run_portfolio_execution(s,p2,corporate_actions=[],top_n=1,daily_stress={})
    assert a['trade_journal']['days'][5]['fills']
    assert a['trade_journal']['days'][5]['fills']==b['trade_journal']['days'][5]['fills']


def test_recompute_gate_lists_field_mismatch():
    r=compare_report({'cash':100,'fills':[1]}, {'cash':99,'fills':[1,2]})
    assert r['status']=='refuted' and {x['field'] for x in r['mismatches']}=={'/cash','/fills'}
    assert compare_report({'return':.1},{'return':.100000001},atol=1e-8)['status']=='confirmed'


def test_prefix_gate_refutes_future_signal():
    x=pd.DataFrame({'close':[1.,2.,3.,4.]},index=pd.date_range('2022-01-01',periods=4))
    assert prefix_replay(lambda d:d.rolling(2).mean(),x,[x.index[1]])['status']=='confirmed'
    assert prefix_replay(lambda d:d.shift(-1),x,[x.index[1]])['status']=='refuted'


def test_label_theoretical_end_is_not_availability():
    r={'interval_end_at':'2026-10-29T15:00:00+08:00','computed_at':'2026-10-29T18:00:00+08:00',
       'available_at':'2026-10-29T18:01:00+08:00','dependency_available_at':['2026-10-29T17:59:00+08:00']}
    assert not label_available(r,evaluation_at='2026-10-29T15:01:00+08:00')
    assert label_available(r,evaluation_at='2026-10-29T18:02:00+08:00')
    r['computed_at']='2026-10-29T17:00:00+08:00'
    assert not label_available(r,evaluation_at='2026-10-29T18:02:00+08:00')


def test_missing_entitlement_is_not_a_confirmed_price_error():
    r={'event_id':'x','source_ref':'fixture','event_scope_complete':True,
       'raw_previous_close':10,'raw_close':9,'adjusted_previous_close':10,'adjusted_close':10,
       'split_numerator':1,'split_denominator':1,'gross_cash_per_old_share':1}
    assert reconcile_actions([r])['rows'][0]['status']=='consistent'
    assert reconcile_actions([{**r,'gross_cash_per_old_share':None}])['rows'][0]['status']=='missing_evidence'
    assert reconcile_actions([{**r,'adjusted_close':12}])['rows'][0]['status']=='confirmed_identity_mismatch'


@pytest.mark.parametrize('sold,rate',[('2022-02-08','.20'),('2022-02-09','.10'),('2023-01-08','.10'),('2023-01-09','0')])
def test_natural_month_year_tax_boundaries(sold,rate):
    assert personal_rate('2022-01-08',sold)==Decimal(rate)


def test_tax_fifo_partial_sales_and_no_guessed_cash_posting():
    moves=[{'date':'2021-01-08','instrument':'600036','net_quantity':100},
           {'date':'2022-01-08','instrument':'600036','net_quantity':100},
           {'date':'2022-01-25','instrument':'600036','net_quantity':150}]
    moves[-1]['net_quantity']=-150
    events=[{'event_id':'div','instrument':'600036','record_date':'2022-01-20',
             'gross_cash_per_share':1,'split_numerator':1,'split_denominator':1,'source_ref':'fixture'}]
    r=cash_dividend_liabilities(moves,events)
    assert r['tax_liability_cny']=='10.00'
    assert not r['cash_posting_complete']
    assert r['terminal_unresolved_lots'][0]['quantity']==50


def test_unknown_share_tax_and_missing_acquisition_block():
    e={'event_id':'div','instrument':'600036','record_date':'2022-01-20',
       'gross_cash_per_share':1,'split_numerator':2,'split_denominator':1,'source_ref':'fixture'}
    with pytest.raises(ValueError,match='share-credit'):cash_dividend_liabilities([], [e])
    with pytest.raises(ValueError,match='inventory'):cash_dividend_liabilities(
        [{'date':'2022-01-20','instrument':'600036','net_quantity':-100}],[])
