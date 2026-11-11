from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from certalpha.multifactor_portfolio import (CombinationProtocol, PortfolioConstraints,
    CombinationError, combine_walk_forward, optimize_portfolio)
from certalpha.backtest_data_guard import BacktestDataGapError


def data():
    rng=np.random.default_rng(17)
    dates=pd.date_range('2020-01-01',periods=110,freq='D')
    codes=pd.Index([f'{i:06d}' for i in range(1,41)])
    f={str(j):pd.DataFrame(rng.normal(size=(110,40)),index=dates,columns=codes) for j in range(3)}
    y=sum(f.values())*.01+pd.DataFrame(rng.normal(size=(110,40))*.01,index=dates,columns=codes)
    active=pd.DataFrame(True,index=dates,columns=codes)
    p=CombinationProtocol(min_train=30,lookback=40,horizon=3,min_factors=2,max_factor_weight=.7,max_factor_change=1.,residual_ic_min=0.)
    return f,y,active,p


@pytest.mark.parametrize('method',['equal','icir','risk_parity'])
def test_future_label_changes_cannot_change_earlier_decisions(method):
    f,y,m,p=data(); p=replace(p,weighting=method)
    a,ra=combine_walk_forward(f,y,m,start=y.index[50],protocol=p,directions={k:1 for k in f})
    changed=y.copy(); changed.iloc[70:]*=-20
    # Only run through the causality boundary so later deliberate IC failure is irrelevant.
    end=74
    b,rb=combine_walk_forward({k:v.iloc[:end] for k,v in f.items()},changed.iloc[:end],m.iloc[:end],start=y.index[50],protocol=p,directions={k:1 for k in f})
    pd.testing.assert_frame_equal(a.iloc[:20],b.iloc[:20])
    assert all(r['latest_label_date']<r['date'] for r in ra['refits'])
    assert all(abs(sum(r['factor_weights'].values())-1)<1e-8 for r in ra['refits'])


def test_duplicate_removed_and_residuals_conditioned():
    f,y,m,p=data(); f['duplicate']=f['0'].copy()
    _,r=combine_walk_forward(f,y,m,start=y.index[50],protocol=p,directions={k:1 for k in f})
    assert all(any(e.get('reason')=='redundant_zero_residual' for e in row['events']) for row in r['refits'])
    assert max(row['condition_number'] for row in r['refits'])<1.00001


def test_gap_aborts_instead_of_dropping_security():
    f,y,m,p=data(); f['0'].iloc[62,2]=np.nan
    with pytest.raises(BacktestDataGapError,match='000003'):
        combine_walk_forward(f,y,m,start=y.index[50],protocol=p,directions={k:1 for k in f})


def opt_inputs():
    n=10
    a=np.linspace(-.002,.002,n); b=np.ones(n)/n
    cov=np.eye(n)*.04
    ind=np.eye(2)[np.arange(n)%2]; styles=np.linspace(-1,1,n)[:,None]
    c=PortfolioConstraints(max_weight=.2,max_active_weight=.1,tracking_error=.04,
                           industry_deviation=.02,style_deviation=.1,turnover=.15)
    return a,b,cov,ind,styles,c


def test_optimizer_enforces_all_constraints_on_actual_holdings():
    a,b,cov,ind,sty,c=opt_inputs()
    w,r=optimize_portfolio(a,b,b,cov,ind,sty,constraints=c)
    assert abs(w.sum()-1)<1e-7
    assert w.max()<=c.max_weight+1e-7
    assert abs(w-b).max()<=c.max_active_weight+1e-7
    assert r['tracking_error']<=c.tracking_error+1e-7
    assert r['turnover']<=c.turnover+1e-7
    assert max(abs(np.array(r['industry_active'])))<=c.industry_deviation+1e-7
    assert max(abs(np.array(r['style_active'])))<=c.style_deviation+1e-7
    assert not r['constraints_relaxed']


def test_initial_cash_turnover_and_infeasibility():
    a,b,cov,ind,sty,c=opt_inputs()
    _,r=optimize_portfolio(a,b,np.zeros(10),cov,ind,sty,constraints=c,initial=True)
    assert r['turnover']==pytest.approx(1.)
    with pytest.raises(CombinationError,match='infeasible'):
        optimize_portfolio(a,b,np.zeros(10),cov,ind,sty,constraints=c,initial=False)
    with pytest.raises(CombinationError,match='limits infeasible'):
        optimize_portfolio(a,b,b,cov,ind,sty,constraints=replace(c,max_weight=.015))


def test_missing_risk_data_is_fatal():
    a,b,cov,ind,sty,c=opt_inputs(); cov[0,0]=np.nan
    with pytest.raises(BacktestDataGapError):
        optimize_portfolio(a,b,b,cov,ind,sty,constraints=c)


def test_executor_consumes_optimizer_weights_not_top_n():
    from test_portfolio_execution_layer import _panel
    from certalpha.portfolio_execution import run_portfolio_execution
    scores,panel=_panel(n_days=12)
    seen=[]
    def allocate(**kw):
        seen.append(kw)
        return {'000002':.75,'000003':.25},{'test':True}
    result=run_portfolio_execution(scores,panel,corporate_actions=[],top_n=1,rebalance_days=5,
             target_allocator=allocate,allocation_identity={'protocol_hash':'fixture'})
    targets=result['trade_journal']['days'][0]['targets']
    assert {r['instrument']:r['weight'] for r in targets}=={'000002':.75,'000003':.25}
    assert len(seen)==3 and seen[0]['initial'] is True
    assert '000002' in seen[1]['previous']
    assert result['allocation']['method']=='constrained_optimizer'


def test_allocator_identity_required():
    from test_portfolio_execution_layer import _panel
    from certalpha.portfolio_execution import run_portfolio_execution,PortfolioExecutionError
    scores,panel=_panel(n_days=3)
    with pytest.raises(PortfolioExecutionError,match='同时提供'):
        run_portfolio_execution(scores,panel,corporate_actions=[],target_allocator=lambda **kw:({},{}))


def test_directional_forecasts_lock_holdings_and_limit_buys():
    a,b,cov,ind,sty,c=opt_inputs()
    buy=np.ones(10); sell=np.ones(10)
    buy[0]=sell[0]=0.
    buy[-1]=.001
    w,r=optimize_portfolio(a,b,b,cov,ind,sty,constraints=c,
                           buy_capacity=buy,sell_capacity=sell)
    assert w[0]==pytest.approx(b[0],abs=1e-8)
    assert w[-1]<=b[-1]+.001+1e-8
    mask=np.ones(10,dtype=bool); mask[0]=False
    w,_=optimize_portfolio(a,b,b,cov,ind,sty,constraints=c,eligible=mask,
                           buy_capacity=buy,sell_capacity=sell)
    assert w[0]==pytest.approx(b[0],abs=1e-8)
    assert r['linear_feasibility']=='verified'


def test_cost_forecast_reduces_trading_and_rejects_missing_values():
    a,b,cov,ind,sty,c=opt_inputs()
    cheap,_=optimize_portfolio(a,b,b,cov,ind,sty,constraints=c,linear_cost=np.zeros(10))
    costly,r=optimize_portfolio(a,b,b,cov,ind,sty,constraints=c,linear_cost=np.ones(10)*.1)
    assert abs(costly-b).sum()<abs(cheap-b).sum()
    assert r['estimated_linear_cost']==pytest.approx(.1*abs(costly-b).sum())
    with pytest.raises(CombinationError,match='invalid execution forecast'):
        optimize_portfolio(a,b,b,cov,ind,sty,constraints=c,buy_capacity=np.full(10,np.nan))


def test_linear_infeasibility_has_separate_diagnostic():
    a,b,cov,ind,sty,c=opt_inputs()
    with pytest.raises(CombinationError) as error:
        optimize_portfolio(a,b,np.zeros(10),cov,ind,sty,constraints=c)
    assert error.value.details['failure_kind']=='linear_infeasible'


def test_execution_preserves_existing_target_after_universe_exit():
    from test_portfolio_execution_layer import _panel
    from certalpha.portfolio_execution import run_portfolio_execution
    scores,panel=_panel(n_days=32)
    history=panel.iloc[:20].copy()
    scores,panel=scores.iloc[20:],panel.iloc[20:].copy()
    panel.loc[panel.index[5]:,('universe_member','000002')]=False
    def allocate(**kw):
        weight=min(.75,kw['previous'].get('000002',0.)) if not kw['initial'] else .75
        return {'000002':weight,'000003':1-weight},{'test':True}
    result=run_portfolio_execution(scores,panel,corporate_actions=[],rebalance_days=5,
             history_panel=history,capital_cny=1000000,
             target_allocator=allocate,allocation_identity={'protocol_hash':'fixture'})
    decisions=result['allocation']['decisions']
    assert decisions[1]['weights']['000002']>0
    targets=result['trade_journal']['days'][5]['targets']
    assert any(row['instrument']=='000002' and row['weight']>0 for row in targets)


def test_te_conflict_has_numerical_lower_bound():
    a,b,cov,ind,sty,c=opt_inputs()
    old=b.copy();old[0]=.2;old[1]=0.
    capacity=np.ones(10);capacity[:2]=0.
    c=replace(c,tracking_error=.01,industry_deviation=1.,style_deviation=1.,turnover=1.)
    with pytest.raises(CombinationError) as error:
        optimize_portfolio(a,b,old,cov,ind,sty,constraints=c,
                           buy_capacity=capacity,sell_capacity=capacity)
    assert error.value.details['failure_kind']=='tracking_error_infeasible'
    assert error.value.details['tracking_error_lower_bound']>.01
    assert error.value.details['tracking_error_lower_bound']<=np.sqrt(.0008)+1e-7


def test_te_feasible_restricted_start_is_repaired():
    a,b,cov,ind,sty,c=opt_inputs()
    old=np.full(10,.8/9);old[0]=.2
    capacity=np.ones(10);capacity[0]=0.
    c=replace(c,tracking_error=.025,industry_deviation=1.,style_deviation=1.,turnover=1.)
    w,r=optimize_portfolio(a,b,old,cov,ind,sty,constraints=c,
                           buy_capacity=capacity,sell_capacity=capacity)
    assert w[0]==pytest.approx(.2)
    assert np.sqrt((w-b)@cov@(w-b))<=.025+1e-7
    assert r['tracking_error_feasibility']=='verified_after_risk_minimization'


def test_quadratic_cost_dampens_actual_weight_change():
    a,b,cov,ind,sty,c=opt_inputs()
    plain,_=optimize_portfolio(a,b,b,cov,ind,sty,constraints=c,linear_cost=np.zeros(10))
    costly,r=optimize_portfolio(a,b,b,cov,ind,sty,constraints=c,linear_cost=np.zeros(10),quadratic_cost=np.ones(10))
    assert np.linalg.norm(costly-b)<np.linalg.norm(plain-b)
    assert r['estimated_quadratic_cost']==pytest.approx(np.sum((costly-b)**2))
