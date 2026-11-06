import numpy as np
from certalpha.d2_research_ledger import replay

def test_suspended_holding_carries_then_sells_on_reopen():
    a=np.array([[10.],[10.],[np.nan],[12.],[12.]])
    scores=np.array([[1.],[np.nan],[np.nan],[np.nan],[np.nan]])
    susp=np.array([[False],[False],[True],[False],[False]])
    r=replay(list('abcde'),['x'],scores,a,a,~susp,susp,np.zeros_like(susp),top_k=1,cost_bps=0)
    assert r['summary']['status']=='COMPLETED_RESEARCH_LEDGER'
    assert [f['date'] for f in r['fills']]==['b','d']
    assert r['positions'][1]['mark_source']=='CONFIRMED_SUSPENSION_CARRY'
    assert abs(r['summary']['net_return']-.2)<1e-10

def test_delist_without_settlement_blocks_return():
    a=np.array([[10.],[10.],[np.nan]])
    s=np.zeros_like(a,dtype=bool);d=s.copy();d[-1]=True
    r=replay(list('abc'),['x'],np.ones_like(a),a,a,~d,s,d,top_k=1)
    assert r['summary']['net_return'] is None
    assert r['summary']['status']=='BLOCKED_UNRESOLVED_VALUATION'
    assert r['summary']['mean_two_way_turnover'] is None
