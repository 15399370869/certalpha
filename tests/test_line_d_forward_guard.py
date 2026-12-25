import importlib.util,json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import pytest
from certalpha.daily_sim_campaign import verified

spec=importlib.util.spec_from_file_location('line_d_guard',Path(__file__).resolve().parents[1]/'scripts/line_d_forward_guard.py')
guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)

def fixture(n=12,limit=126):
    ix=pd.bdate_range('2026-01-05',periods=n)
    codes=['000001','000002'];data={}
    for code in codes:
        for field in ['open','high','low','close']:
            data[field,code]=10+np.arange(n)*.1+( .2 if field=='high' else -.2 if field=='low' else 0)
        for field in ['volume','amount']:data[field,code]=np.repeat(100.,n)
        data['adjustment_factor',code]=np.ones(n)
    panel=pd.DataFrame(data,index=ix);panel.columns.names=['field','code']
    c={'sha256':'synthetic-contract','first_signal_date':str(ix[0].date()),
       'baseline':{'id':'baseline','kind':'reversal','window':1},
       'candidates':[{'id':'candidate','kind':'low_volatility','window':2}],
       'forward':{'signal_sessions':limit,'label_horizon_sessions':5}}
    cal={'sessions':ix.strftime('%Y-%m-%d').tolist(),'coverage_start':str(ix[0].date()),'coverage_end':str(ix[-1].date())}
    return panel,c,cal,codes

def now(day,time='16:00:00'):return datetime.fromisoformat(str(pd.Timestamp(day).date())+'T'+time+'+08:00')
def observe(p,c,cal,codes,path,time):return guard.observe(p,codes,c,cal,path,time,expected_members=2)

def test_prestart_and_weekend_cannot_write_signals(tmp_path):
    p,c,cal,codes=fixture();c['first_signal_date']='2026-01-10'
    r=observe(p.iloc[:5],c,cal,codes,tmp_path,now('2026-01-09'))
    assert r['status']=='BEFORE_REGISTERED_START'
    r=observe(p.iloc[:5],c,cal,codes,tmp_path,now('2026-01-10'))
    assert r['status']=='CLOSED_SESSION'
    assert not list((tmp_path/'signals').glob('*.json'))

@pytest.mark.parametrize('time,expected',[('14:59:00','WAITING_AFTER_CLOSE'),('15:29:59','WAITING_AFTER_CLOSE'),('15:30:00','SAVED_CURRENT_DAY')])
def test_actual_close_boundary(tmp_path,time,expected):
    p,c,cal,codes=fixture();r=observe(p.iloc[:4],c,cal,codes,tmp_path,now(p.index[3],time))
    assert r['status']==expected

def test_stale_input_and_future_input(tmp_path):
    p,c,cal,codes=fixture()
    assert observe(p.iloc[:4],c,cal,codes,tmp_path,now(p.index[4]))['status']=='STALE_INPUT'
    with pytest.raises(ValueError,match='future'):observe(p.iloc[:5],c,cal,codes,tmp_path,now(p.index[3]))

def test_calendar_gap_or_exhaustion_cannot_mature_by_row_count(tmp_path):
    p,c,cal,codes=fixture()
    with pytest.raises(ValueError,match='skips'):observe(p.iloc[:7].drop(p.index[4]),c,cal,codes,tmp_path,now(p.index[6]))
    with pytest.raises(ValueError,match='exhausted'):observe(p,c,cal,codes,tmp_path,now('2026-02-01'))

def test_duplicate_and_unknown_source_identity_rejected(tmp_path):
    p,c,cal,codes=fixture()
    with pytest.raises(ValueError,match='date axis'):observe(pd.concat([p.iloc[:3],p.iloc[2:4]]),c,cal,codes,tmp_path,now(p.index[3]))
    with pytest.raises(ValueError,match='set mismatch'):observe(p.iloc[:4],c,cal,['000001','000003'],tmp_path,now(p.index[3]))

def test_repeat_same_source_is_idempotent_and_revision_does_not_rewrite(tmp_path):
    p,c,cal,codes=fixture();q=p.iloc[:4]
    observe(q,c,cal,codes,tmp_path,now(p.index[3]));signal=tmp_path/'signals'/cal['sessions'][3];signal=signal.with_suffix('.json')
    original=signal.read_bytes()
    assert observe(q,c,cal,codes,tmp_path,now(p.index[3]))['new_signal_sessions']==0
    revised=q.copy();revised.loc[revised.index[-1],('close','000001')]+=.01
    r=observe(revised,c,cal,codes,tmp_path,now(p.index[3]))
    assert 'REVISION' in r['status'] and signal.read_bytes()==original
    assert len(list((tmp_path/'input_revisions').glob('*.json')))==1

def test_five_verified_sessions_and_actual_arrival(tmp_path):
    p,c,cal,codes=fixture()
    observe(p.iloc[:4],c,cal,codes,tmp_path,now(p.index[3]))
    assert observe(p.iloc[:8],c,cal,codes,tmp_path,now(p.index[7]))['new_label_receipts']==0
    mature=observe(p.iloc[:9],c,cal,codes,tmp_path,now(p.index[8]))
    assert mature['new_label_receipts']==4
    row=verified(next((tmp_path/'label_receipts').glob('*.json')))
    assert row['available_at']==now(p.index[8]).isoformat()
    assert row['interval_end_at'].startswith(cal['sessions'][8])
    assert row['backdated'] is False
    assert observe(p.iloc[:9],c,cal,codes,tmp_path,now(p.index[8]))['new_label_receipts']==0

def test_fixed_126_window_is_not_replaced_and_tail_labels_collected(tmp_path):
    p,c,cal,codes=fixture(135)
    observe(p.iloc[:126],c,cal,codes,tmp_path,now(p.index[125]))
    r=observe(p.iloc[:131],c,cal,codes,tmp_path,now(p.index[130]))
    assert r['status']=='SIGNAL_WINDOW_CLOSED_LABELS_ONLY'
    assert r['signals_total']==1 and len(r['missing_signal_sessions'])==125
    assert r['new_label_receipts']==4

def test_missing_price_is_missing_label_and_true_zero_preserved(tmp_path):
    p,c,cal,codes=fixture();observe(p.iloc[:4],c,cal,codes,tmp_path,now(p.index[3]))
    q=p.iloc[:9].copy();q.loc[q.index[-1],('close','000001')]=np.nan
    for code in codes:q['has_market_row',code]=True
    q.loc[q.index[-1],('close','000002')]=q.loc[q.index[4],('open','000002')]
    # No same-day new signal on this input; coverage check would rightly fail.
    r=observe(q,c,cal,codes,tmp_path,now(p.index[9]))
    rows=[verified(x) for x in (tmp_path/'label_receipts').glob('*.json')]
    assert r['new_label_receipts']==4
    assert all(x['label'] is None and x['value_status']=='missing' for x in rows if x['sample_id'].endswith('000001'))
    assert all(x['label']==0 and x['value_status']=='valid' for x in rows if x['sample_id'].endswith('000002'))

def test_snapshot_and_signal_hash_tampering_rejected(tmp_path):
    p,c,cal,codes=fixture();observe(p.iloc[:4],c,cal,codes,tmp_path,now(p.index[3]))
    signal=verified(next((tmp_path/'signals').glob('*.json')))
    Path(signal['source_snapshot']).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='snapshot changed'):observe(p.iloc[:9],c,cal,codes,tmp_path,now(p.index[8]))

def test_infinity_fails_finite_feature_coverage(tmp_path):
    p,c,cal,codes=fixture();q=p.iloc[:4].copy();q.loc[q.index[-1],('close','000001')]=np.inf
    with pytest.raises(ValueError,match='finite'):observe(q,c,cal,codes,tmp_path,now(p.index[3]))

def test_exited_security_label_stays_pending_without_crashing(tmp_path):
    p,c,cal,codes=fixture();observe(p.iloc[:4],c,cal,codes,tmp_path,now(p.index[3]))
    q=p.iloc[:9].copy();q.columns=pd.MultiIndex.from_tuples([(f,'000003' if code=='000001' else code) for f,code in q.columns])
    r=observe(q,c,cal,['000003','000002'],tmp_path,now(p.index[9]))
    assert r['dependency_missing_codes']==['000001']
    assert r['new_label_receipts']==2
    assert all('000002' in verified(x)['sample_id'] for x in (tmp_path/'label_receipts').glob('*.json'))

def test_unobserved_price_row_is_pending_not_a_missing_label(tmp_path):
    p,c,cal,codes=fixture();observe(p.iloc[:4],c,cal,codes,tmp_path,now(p.index[3]))
    q=p.iloc[:9].copy();q.loc[q.index[-1],('close','000001')]=np.nan
    r=observe(q,c,cal,codes,tmp_path,now(p.index[9]))
    assert r['dependency_missing_codes']==['000001'] and r['new_label_receipts']==2

def test_exclusive_lock_fails_closed_on_concurrent_invocation(tmp_path):
    lock=guard.exclusive_lock(tmp_path)
    try:
        with pytest.raises(ValueError,match='already running'):guard.exclusive_lock(tmp_path)
    finally:lock.unlink()
    guard.exclusive_lock(tmp_path).unlink()
