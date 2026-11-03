from copy import deepcopy
import io
import json
import math

import numpy as np
import pandas as pd
import pytest

from certalpha.portfolio_evaluation import (
    EvaluationPolicy, performance, closed_round_trips, evaluate_portfolio, evaluate_snapshot,
)
from certalpha.portfolio_execution import run_portfolio_execution
from test_portfolio_execution_layer import _panel


def nav(returns):
    return np.r_[100.,100*np.cumprod(1+np.array(returns))]


def test_cumulative_calendar_cagr_and_initial_loss_drawdown():
    g,_=performance([1000000.,1625300.],['2020-01-01','2021-01-01'])
    assert g['returns']['cumulative_return']['value']==pytest.approx(.6253)
    assert g['returns']['annualized_return']['value']==pytest.approx(1.6253**(365.2425/366)-1)
    g,_=performance([100.,80.,120.],pd.date_range('2025-01-01',periods=3))
    assert g['risk']['max_drawdown']['value']==pytest.approx(.2)


def test_ratios_use_arithmetic_daily_excess_and_downside_target():
    r=np.array([.01,-.02,.03,-.01])
    policy=EvaluationPolicy(risk_free_annual=.04,target_annual=.02)
    g,_=performance(nav(r),pd.bdate_range('2024-01-01',periods=5),policy)
    rf=1.04**(1/252)-1; target=1.02**(1/252)-1
    sd=np.std(r,ddof=1); down=np.sqrt(np.mean(np.minimum(r-target,0)**2))
    assert g['risk_adjusted']['sharpe']['value']==pytest.approx(np.mean(r-rf)/sd*np.sqrt(252))
    assert g['risk_adjusted']['sortino']['value']==pytest.approx(np.mean(r-target)/down*np.sqrt(252))
    assert g['risk']['annualized_volatility']['value']==pytest.approx(sd*np.sqrt(252))
    assert g['risk']['downside_volatility']['value']==pytest.approx(down*np.sqrt(252))


def test_constant_nav_no_losses_and_zero_denominators_do_not_create_zero_ratios():
    g,_=performance([100.]*5,pd.bdate_range('2024-01-01',periods=5))
    assert g['returns']['cumulative_return']['value']==0
    for key in ('sharpe','sortino','calmar'): assert g['risk_adjusted'][key]['value'] is None
    assert g['trading']['daily_win_rate']['value']==0
    assert g['trading']['daily_profit_factor']['value'] is None


def test_var_es_fractional_tail_and_insufficient_tail_flag():
    r=np.array([-.2,-.1]+[.01]*28)
    g,_=performance(nav(r),pd.bdate_range('2024-01-01',periods=31))
    assert g['risk']['historical_var']['value']==pytest.approx(.1)
    assert g['risk']['historical_cvar']['value']==pytest.approx((.2+.5*.1)/1.5)
    assert g['risk']['historical_cvar']['status']=='limited'
    # Loss quantiles can be negative when even tail observations are profitable.
    g,_=performance(nav([.01]*100),pd.bdate_range('2024-01-01',periods=101))
    assert g['risk']['historical_var']['value']==pytest.approx(-.01)


@pytest.mark.parametrize('values',[[100,np.nan,110],[100,np.inf,110],[100,-1,110],[100,0,110]])
def test_bad_nav_is_rejected_without_dropping_dates(values):
    with pytest.raises(ValueError): performance(values,pd.bdate_range('2024-01-01',periods=3))


def test_terminal_bankruptcy_is_minus_one_not_overflow():
    g,_=performance([100.,90.,0.],pd.bdate_range('2024-01-01',periods=3))
    assert g['returns']['annualized_return']['value']==-1
    assert g['risk']['max_drawdown']['value']==1


def test_round_trip_partial_sell_dividend_split_and_open_position():
    def fill(side,qty,price,ident):
        return {'side':side,'instrument':'A','fill_qty':qty,'fill_price_cents':price,'order_id':ident}
    def day(n,fills=(),actions=()):
        return {'exec_date':f'2024-01-{n:02d}','fills':list(fills),'fees':[
            {'order_id':f['order_id'],'commission_cents':10,'stamp_tax_cents':0} for f in fills],
            'corp_actions_applied':list(actions)}
    j={'days':[day(1,[fill('BUY',10,100,'b')]),
        day(2,actions=[{'kind':'CASH_DIVIDEND','instrument':'A','cash_cents':100}]),
        day(3,actions=[{'kind':'SPLIT','instrument':'A','qty':20,'cash_cents':0}]),
        day(4,[fill('SELL',10,60,'s1')]),day(5,[fill('SELL',10,60,'s2')]),
        day(6,[fill('BUY',10,100,'open')])]}
    metrics,trips=closed_round_trips(j)
    assert len(trips)==1 and trips[0]['cash_cents']==270
    assert metrics['trade_win_rate']['value']==1
    assert metrics['trade_payoff_ratio']['value'] is None
    assert metrics['open_round_trip_count']['value']==1


def test_delisting_writeoff_is_a_loss_round_trip():
    j={'days':[{'exec_date':'2024-01-01','corp_actions_applied':[],
        'fills':[{'side':'BUY','instrument':'A','fill_qty':10,'fill_price_cents':100,'order_id':'b'}],
        'fees':[{'order_id':'b','commission_cents':10,'stamp_tax_cents':0}]},
        {'exec_date':'2024-01-02','fills':[],'fees':[],
         'corp_actions_applied':[{'kind':'DELISTING_WRITEOFF','instrument':'A','cash_cents':0}]}]}
    metrics,closed=closed_round_trips(j)
    assert metrics['trade_win_rate']['value']==0
    assert closed[0]['cash_cents']==-1010


@pytest.fixture(scope='module')
def portfolio():
    s,p=_panel(90); s.iloc[20:40]=-s.iloc[20:40]
    return run_portfolio_execution(s,p,corporate_actions=[],top_n=2,capital_cny=100000)


def test_journal_evaluation_does_not_change_legacy_or_independence(portfolio):
    result=evaluate_portfolio(portfolio)
    assert result['groups']['returns']['cumulative_return']['value']==pytest.approx(portfolio['summary']['net_return'])
    assert result['journal_sha256']==portfolio['trade_journal']['sha256']
    assert result['independent_confirmation']=='not_established'
    assert result['statistics']['net_mean_hac']['status']=='computed'
    assert result['groups']['trading']['turnover']['value']>0
    assert result['groups']['returns']['excess_return']['value'] is None
    json.dumps(result,allow_nan=False)


def test_benchmark_excess_relative_ir_and_date_mismatch(portfolio):
    dates=portfolio['trade_journal']['dates']; b=np.linspace(-.002,.001,len(dates))
    benchmark={'name':'测试基准','source':'synthetic fixture','return_basis':'total_return',
        'returns':[{'date':d,'return':float(v)} for d,v in zip(dates,b)]}
    result=evaluate_portfolio(portfolio,benchmark=benchmark)
    s=portfolio['summary']['net_return']; total=np.prod(1+b)-1
    assert result['groups']['returns']['excess_return']['value']==pytest.approx(s-total)
    assert result['groups']['returns']['relative_return']['value']==pytest.approx((1+s)/(1+total)-1)
    active=np.array(portfolio['trade_journal']['daily'])  # pair actual complete dates
    r=np.array([d['net_return'] for d in active])-b
    assert result['groups']['risk_adjusted']['information_ratio']['value']==pytest.approx(r.mean()/r.std(ddof=1)*np.sqrt(252))
    benchmark['returns'][0]['date']='2000-01-01'
    with pytest.raises(ValueError,match='基准须'): evaluate_portfolio(portfolio,benchmark=benchmark)


def test_partial_or_tampered_journal_is_not_reported_as_full_result(portfolio):
    bad=deepcopy(portfolio); bad['trade_journal']['daily'][0]['net_return']=.99
    with pytest.raises(ValueError): evaluate_portfolio(bad)
    bad=deepcopy(portfolio); bad['trade_journal']['complete']=False
    assert evaluate_portfolio(bad)['status']=='insufficient'


def test_missing_parameter_cases_and_duplicate_cost_scenarios_not_accepted(portfolio):
    snapshot={'portfolio_execution':portfolio,'evaluation_inputs':{'parameter_cases':
        {'expected_case_ids':['a','b','c'],'cases':[{'case_id':'a','status':'COMPUTED','portfolio':portfolio}]}}}
    out=evaluate_snapshot(snapshot)
    assert out['groups']['robustness']['parameter_stability']['value'] is None
    snapshot['evaluation_inputs']={'cost_stress':{k:portfolio for k in ('base','high','stress')}}
    with pytest.raises(ValueError,match='不同协议'): evaluate_snapshot(snapshot)


def test_evaluation_api_derives_from_snapshot_and_rejects_corruption(tmp_path,monkeypatch,portfolio):
    from scripts import workspace_server as server
    monkeypatch.setattr(server,'WORKDIR',tmp_path)
    folder=tmp_path/'metric-test'; folder.mkdir()
    path=folder/'report_snapshot.json'; original=json.dumps({'portfolio_execution':portfolio})
    path.write_text(original,encoding='utf-8')
    class Request:
        path='/api/workspace/runs/metric-test/evaluation'
        wfile=io.BytesIO()
        def _json(self,obj,code=200): self.payload,self.code=obj,code
        def send_response(self,code): self.code=code
        def send_header(self,*args): pass
        def end_headers(self): pass
    req=Request(); server.Handler._api_get(req,req.path,'')
    assert req.code==200 and req.payload['status']=='computed'
    assert path.read_text(encoding='utf-8')==original
    req.path+='?format=json'; server.Handler._api_get(req,req.path.split('?')[0],'format=json')
    assert json.loads(req.wfile.getvalue())['schema']=='certalpha.portfolio-evaluation/v1'
    bad=deepcopy(portfolio); bad['trade_journal']['daily'][0]['net_return']=.99
    path.write_text(json.dumps({'portfolio_execution':bad}),encoding='utf-8')
    server.Handler._api_get(req,req.path.split('?')[0],'')
    assert req.code==422
