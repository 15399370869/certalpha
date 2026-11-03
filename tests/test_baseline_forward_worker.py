from copy import deepcopy
import numpy as np
import pandas as pd
import pytest

from certalpha.baseline_validation import adjudicate, paired_ledger_delta, screening_policy, aligned_rank_ic
from certalpha.forward_worker import final_window, validate_signal_panel, adjudicate_forward_records


def record(seed=7):
    rng=np.random.default_rng(seed)
    return {'status':'computed','direction':1,'journal_complete':True,
            'ic_series':rng.normal(.08,.02,100).tolist(),
            'net_returns':rng.normal(.002,.0005,100).tolist()}


def test_positive_controls_only_screen_never_formally_accept():
    result=adjudicate(['a','b'],{'a':record(),'b':record(8)})
    assert all(x['status']=='screen_pass' for x in result['candidates'].values())
    assert result['accepted_factor_ids']==[]
    assert not any(x['formal_acceptance'] for x in result['candidates'].values())


def test_missing_trial_cannot_be_removed_or_treated_as_valid_p_value():
    with pytest.raises(ValueError,match='complete'):
        adjudicate(['a','b'],{'a':record()})
    result=adjudicate(['a','b'],{'a':record(),'b':{'status':'failed','direction':1}})
    assert result['untestable']==['b']
    assert result['candidates']['a']['status']=='insufficient'
    assert result['candidates']['b']['two_sided_p']==1


def test_direction_is_frozen_and_cannot_rescue_negative_ic():
    r=record(); r['direction']=-1
    out=adjudicate(['a'],{'a':r})['candidates']['a']
    assert out['ic_hac']['mean']<0
    assert out['status']=='failed'


def test_sixty_days_cannot_pass_twenty_day_block_requirement():
    r=record(); r['ic_series']=r['ic_series'][:60]; r['net_returns']=r['net_returns'][:60]
    out=adjudicate(['a'],{'a':r})['candidates']['a']
    assert out['status']=='insufficient'
    assert out['net_mean_bootstrap']['status']=='insufficient'


def test_fixed_window_never_extends_to_replace_missing_signals():
    method={'first_signal_date':'2026-10-26','signal_session_count':80,'label_horizon_sessions':5}
    dates=pd.bdate_range('2026-10-26',periods=100)
    assert final_window(dates[:84],method)['status']=='waiting'
    mature=final_window(dates,method)
    assert mature['signal_dates']==dates[:80].strftime('%Y-%m-%d').tolist()
    assert mature['last_label_date']==dates[84].strftime('%Y-%m-%d')
    method.update(candidate_ids=['a'],screening_policy=screening_policy())
    report=adjudicate_forward_records(method,{'a':record()},signal_dates=mature['signal_dates'],
                                      receipt_dates=mature['signal_dates'][1:]+[str(dates[80].date())])
    assert report['status']=='insufficient'
    assert report['accepted_factor_ids']==[]


def panel():
    dates=pd.bdate_range('2026-09-01',periods=30)
    codes=[f'{i:06d}' for i in range(300)]
    values=pd.DataFrame(np.arange(30)[:,None]+10+np.arange(300)[None,:]/300,index=dates,columns=codes)
    p=pd.concat({k:values if k not in ('universe_member','has_market_row') else values>0
                 for k in ['close','high','low','volume','universe_member','has_market_row']},axis=1)
    return p


@pytest.mark.parametrize('corruption',['stale','missing_member','missing_market','future_date'])
def test_signal_source_gaps_fail_closed(corruption):
    p=panel(); day=str(p.index[-1].date())
    if corruption=='stale': p=p.iloc[:-1]
    if corruption=='missing_member': p.loc[p.index[-1],('universe_member','000000')]=False
    if corruption=='missing_market': p.loc[p.index[-1],('has_market_row','000000')]=False
    if corruption=='future_date': day=str(p.index[-2].date())
    with pytest.raises(ValueError):
        validate_signal_panel(p,day=day,candidates=[],method={'expected_hs300_members':300,'minimum_candidate_coverage':.8})


def test_signals_use_frozen_direction_and_pit_membership():
    p=panel(); c={'candidate_id':'reverse','expression':'close/delay(close,5)-1',
                   'hypothesis':'test','economic_rationale':'test','direction':-1}
    scores,coverage=validate_signal_panel(p,day=str(p.index[-1].date()),candidates=[c],
                                        method={'expected_hs300_members':300,'minimum_candidate_coverage':.8})
    assert coverage['reverse']==1
    assert all(v<0 for v in scores['reverse'].values())


def test_delta_rejects_different_execution_costs_before_computation():
    b={'complete':True,'dates':['2024-01-03'],'initial_date':'2024-01-02',
       'initial_cash_cents':100000,'identity':{'cost_hash':'one','factor_hash':'baseline'}}
    a=deepcopy(b); a['identity']={'cost_hash':'two','factor_hash':'augmented'}
    with pytest.raises(ValueError,match='identity mismatch'): paired_ledger_delta(b,a)


def test_missing_ic_days_keep_calendar_slots_and_terminal_immature_labels():
    rng=np.random.default_rng(7)
    dates=pd.bdate_range('2024-01-02',periods=20)
    scores=pd.DataFrame(rng.normal(size=(20,40)),index=dates)
    labels=scores.copy()
    labels.iloc[5]=np.nan
    labels.iloc[-5:]=np.nan
    result=aligned_rank_ic(scores,labels,dates)
    assert result.index.equals(dates)
    assert result.iloc[5:6].isna().all()
    assert result.iloc[-5:].isna().all()
    assert (result.dropna()>.999).all()
