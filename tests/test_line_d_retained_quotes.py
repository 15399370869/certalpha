import importlib.util
from pathlib import Path
from datetime import datetime
import pandas as pd
import pytest
from certalpha.daily_sim_campaign import verified,sha
from test_line_d_forward_guard import fixture,now,observe,guard

spec=importlib.util.spec_from_file_location('retained_quotes',Path(__file__).resolve().parents[1]/'scripts/line_a_retained_quotes.py')
retained=importlib.util.module_from_spec(spec);spec.loader.exec_module(retained)

def test_signal_position_order_and_previous_watchlist_are_all_retained():
    signals=[{'scores':{'candidate':{'000001':1.}}}]
    journals=[{'positions':[{'instrument':'000002','quantity':100}],
               'days':[{'positions_end':{'000003':20}}],
               'orders':[{'instrument':'000004','status':'PARTIAL'},
                         {'instrument':'000005','status':'FILLED'}],
               'pending_orders':[{'instrument':'000006'}]}]
    result=retained.watchlist(signals,journals,['000007'])
    assert set(result)=={'000001','000002','000003','000004','000006','000007'}
    assert 'frozen_signal' in result['000001']
    assert 'inventory' in result['000002']
    assert 'pending_or_unresolved_order' in result['000004']
    assert 'previous_retained_watchlist' in result['000007']

def test_watchlist_never_drops_code_on_pool_reentry_or_later_flat_state():
    first=retained.watchlist([{'scores':{'candidate':{'000001':1}}}],[],[])
    later=retained.watchlist([],[],first)
    assert list(later)==['000001']

def test_no_signal_or_account_records_means_true_empty_watchlist():
    assert retained.watchlist([],[],[])=={}

def test_account_snapshot_dictionary_inventory_is_retained():
    assert '000001' in retained.watchlist([], [{'positions':{'000001':100,'000002':0}}], [])

def test_retained_prices_complete_old_label_without_reentering_signal_pool(tmp_path):
    p,c,cal,codes=fixture();observe(p.iloc[:4],c,cal,codes,tmp_path,now(p.index[3]))
    q=p.iloc[:9].copy();q.columns=pd.MultiIndex.from_tuples([(field,'000003' if code=='000001' else code) for field,code in q.columns])
    raw=pd.DataFrame({'instrument':'000001','date':p.index[:9],
        'open':p['open','000001'].iloc[:9].to_numpy(),'close':p['close','000001'].iloc[:9].to_numpy(),
        'adjustment_factor':1.})
    source=tmp_path/'retained.parquet';raw.to_parquet(source,index=False)
    r=guard.observe(q,['000003','000002'],c,cal,tmp_path,now(p.index[8]),expected_members=2,
        retained=raw,retained_source_refs={'available_at':now(p.index[8]).isoformat(),'files_sha256':{str(source):sha(source)}})
    assert r['new_label_receipts']==4 and r['dependency_missing_codes']==[]
    signal=verified(tmp_path/'signals'/(cal['sessions'][8]+'.json'))
    assert all(set(v)=={'000003','000002'} for v in signal['scores'].values())
    rows=[verified(x) for x in (tmp_path/'label_receipts').glob('*.json')]
    assert all(str(source) in x['source_files_sha256'] for x in rows if x['sample_id'].endswith('000001'))

def test_no_quote_after_delisting_is_pending_not_zero_return(tmp_path):
    p,c,cal,codes=fixture();observe(p.iloc[:4],c,cal,codes,tmp_path,now(p.index[3]))
    q=p.iloc[:9].copy();q.columns=pd.MultiIndex.from_tuples([(field,'000003' if code=='000001' else code) for field,code in q.columns])
    raw=pd.DataFrame({'instrument':['000001'],'date':[p.index[4]],'open':[10.],'close':[10.],'adjustment_factor':[1.]})
    r=guard.observe(q,['000003','000002'],c,cal,tmp_path,now(p.index[9]),expected_members=2,retained=raw)
    assert r['dependency_missing_codes']==['000001']
    assert r['new_label_receipts']==2

def test_retained_duplicate_identity_rejected(tmp_path):
    p,c,cal,codes=fixture()
    raw=pd.DataFrame({'instrument':['000001']*2,'date':[p.index[0]]*2,'open':[10.]*2,'close':[10.]*2,'adjustment_factor':[1.]*2})
    with pytest.raises(ValueError,match='duplicate retained'):
        guard.observe(p.iloc[:4],codes,c,cal,tmp_path,now(p.index[3]),expected_members=2,retained=raw)
