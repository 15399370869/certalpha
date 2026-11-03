"""Independent hand-calculated accounting regressions from 2026-10-29."""
from datetime import date
import pytest
from certalpha import execution_schema as s
from certalpha.execution_core import run_day
from certalpha.execution_metrics import recompute_account
from certalpha.execution_rates import default_stamp_calendar

SD, ED = date(2024, 1, 3), date(2024, 1, 4)


def world(qty=1000, basis=1_000_000, price=10.):
    def bar(day):
        return s.MarketBar.from_record(dict(date=day, instrument='A', open=price,
            high=price, low=price, close=price, volume=100_000, amount=price*100_000))
    policy = s.ExecutionPolicy.from_record({**s.DEFAULT_POLICY_VALUES,
        'slippage_bps': 0., 'impact_k': 0., 'top_percentile': 1.})
    return dict(signal_date=SD, exec_date=ED, signals=(),
        prior=s.PortfolioState(asof_date=SD, cash_cents=1_000_000,
            positions={'A': qty}, cost_basis_cents={'A': basis}),
        bars_signal={'A':bar(SD)}, bars_exec={'A':bar(ED)},
        states_exec={'A':s.InstrumentState.from_record(dict(date=ED,instrument='A',
            listed=True, st=False, suspended=False, board='MAIN',lot_size=100,
            currency='CNY',listing_date=date(2020,1,1)))},
        liquidity={'A':s.LiquiditySnapshot(instrument='A',asof_date=SD,
            adv20_cny=1e8,sigma20=.02,history_days=100)},
        prior_orders=(), actions=(), policy=policy, calendar=default_stamp_calendar())


def order(oid, side, qty):
    return s.Order(order_id=oid,signal_date=date(2024,1,2),exec_date=SD,
        instrument='A',side=side,delta_w=-.1 if side is s.Side.SELL else .1,
        ref_price_cents=1000,intent_qty=qty,fill_qty=0,cancelled_qty=0,
        outstanding_qty=qty,status=s.OrderStatus.OUTSTANDING,
        reason=s.LedgerReason.NONE,attempts=1)


def test_two_sales_reduce_basis_once_per_sold_share():
    kw=world()
    kw['prior_orders']=(order('sell1',s.Side.SELL,100),order('sell2',s.Side.SELL,100))
    result=run_day(**kw)
    assert len(result.fills)==2
    assert result.positions_end=={'A':800}
    assert result.cost_basis_end=={'A':800_000}


def test_sell_then_buy_uses_pre_sale_inventory_for_basis():
    kw=world(basis=800_000)
    kw['prior_orders']=(order('sell',s.Side.SELL,200),order('buy',s.Side.BUY,100))
    result=run_day(**kw)
    assert [f.side for f in result.fills]==[s.Side.SELL,s.Side.BUY]
    assert result.positions_end=={'A':900}
    # 800000 * 800/1000 + 100 shares * 1000 cents.
    assert result.cost_basis_end=={'A':740_000}


def test_sell_all_then_rebuy_does_not_retain_old_basis():
    kw=world(basis=800_000)
    kw['prior_orders']=(order('sell',s.Side.SELL,1000),order('buy',s.Side.BUY,100))
    result=run_day(**kw)
    assert result.positions_end=={'A':100}
    assert result.cost_basis_end=={'A':100_000}


def test_multiple_sales_cannot_hide_short_by_later_buys():
    kw=world(qty=100,basis=100_000)
    kw['prior_orders']=(order('sell1',s.Side.SELL,100),order('sell2',s.Side.SELL,100),
                        order('buy',s.Side.BUY,100))
    with pytest.raises(s.ExecutionInputError,match='E014'):
        run_day(**kw)


@pytest.mark.parametrize('dividend_cents',[0,25])
def test_split_cash_in_lieu_replay_with_optional_dividend(dividend_cents):
    kw=world(qty=101,basis=101_000,price=20.)
    actions=[s.CorporateAction.from_record(dict(ex_date=ED,instrument='A',kind='SPLIT',
        split_num=1,split_den=2,fractional_policy='cash_in_lieu',
        cash_in_lieu_price_cents=2000,source_ref='hand-calculated-test'))]
    if dividend_cents:
        actions.append(s.CorporateAction.from_record(dict(ex_date=ED,instrument='A',
            kind='CASH_DIVIDEND',per_share_cents=dividend_cents)))
    kw['actions']=tuple(actions)
    result=run_day(**kw)
    expected_cash=1_000_000+1000+101*dividend_cents
    assert result.cash_row.end_cents==expected_cash
    assert result.positions_end=={'A':50}
    account=recompute_account([result],1_000_000,{'A':101},
        {ED.isoformat():{'A':2000}},initial_val_prices={'A':1000},initial_asof=SD)
    assert account['cash_series'][-1]['cash_cents']==expected_cash
    assert account['equity_series'][-1]['equity_cents']==expected_cash+100_000
