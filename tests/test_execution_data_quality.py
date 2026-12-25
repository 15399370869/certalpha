import numpy as np
import pandas as pd
import pytest
from certalpha.execution_data_quality import inspect_execution_panel,require_execution_panel
from certalpha.corporate_action_quality import prepare_diagnostic_events

def panel():
    dates=pd.date_range('2022-01-03',periods=2)
    values={'universe_member':True,'is_listed':True,'is_delisted':False,'is_suspended':False,'is_st':False,
            'limit_status_known':True,'is_limit_up':False,'is_limit_down':False,
            'open':10.,'high':11.,'low':9.,'close':10.,'adjustment_factor':1.,'volume':100.,'amount':1000.}
    return pd.concat({k:pd.DataFrame(v,index=dates,columns=['000001']) for k,v in values.items()},axis=1)

def test_observed_pass_never_claims_full_coverage():
    r=require_execution_panel(panel())
    assert r['status']=='OBSERVED_CELLS_PASS' and not r['full_market_coverage_proven']

def test_adjustment_roundoff_is_not_an_ohlc_violation():
    p=panel();p[('low','000001')]=np.nextafter(10.,np.inf)
    assert not require_execution_panel(p)['problems']

@pytest.mark.parametrize('field,value',[('is_st',np.nan),('is_suspended','False'),('is_delisted',True),('open',np.inf),('volume',-1),('universe_member',np.nan),('high',8.)])
def test_mutated_inputs_rejected_even_with_forged_pass(field,value):
    p=panel();p.attrs['execution_data_quality']={'status':'PASS'};p[(field,'000001')]=value
    with pytest.raises(ValueError):require_execution_panel(p)

def test_nonmembers_do_not_require_quotes_but_membership_is_checked():
    p=panel();p[('universe_member','000001')]=False;p[('open','000001')]=np.nan
    assert not inspect_execution_panel(p)['problems']

def test_missing_limit_fields_are_blocked_and_not_treated_as_unlimited():
    p=panel().drop(columns=['limit_status_known','is_limit_up','is_limit_down'],level=0)
    with pytest.raises(ValueError,match='production_anomalies'):require_execution_panel(p)

def event():return dict(code='000001',ex_date='2022-01-05',Finyear=2021,Disye=1,Rank=1,Perspt=0.,Pertran=0.,Btperdiv=.1,Atperdiv=.08)

def test_duplicate_is_not_a_second_dividend():
    x,q=prepare_diagnostic_events(pd.DataFrame([event(),event()]))
    assert len(x)==1 and q['exact_duplicate_rows_removed']==1

@pytest.mark.parametrize('change',[{'Btperdiv':.2},{'Rank':2},{'Btperdiv':None,'Atperdiv':None},{'Perspt':-1}])
def test_conflicting_and_unknown_entitlements_fail_closed(change):
    b={**event(),**change}
    rows=[event(),b] if 'Rank' in change or change=={'Btperdiv':.2} else [b]
    with pytest.raises(ValueError):prepare_diagnostic_events(pd.DataFrame(rows))

def test_dated_execution_entry_rechecks_actual_panel(monkeypatch):
    from test_portfolio_execution_layer import _panel
    from certalpha import portfolio_execution as execution
    original=execution.execution_campaign_identity
    def identity(*args,**kwargs):
        result=original(*args,**kwargs)
        result['protocol']={**result['protocol'],'dated_settlement_required':True}
        return result
    monkeypatch.setattr(execution,'execution_campaign_identity',identity)
    scores,p=_panel();p[('is_st','000001')]=np.nan
    p.attrs['execution_data_quality']={'status':'PASS'}
    with pytest.raises(execution.PortfolioExecutionError,match='data quality blocked'):
        execution.run_portfolio_execution(scores,p,corporate_actions=[])
