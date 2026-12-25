import numpy as np
import pandas as pd
import pytest
from certalpha.mf_opt import BufferAllocator, financial_scores, neutral, paired_replays


def alloc(rule, prev, n=55):
    scores = pd.Series(np.arange(n,0,-1),index=[str(i) for i in range(n)])
    return rule(date="test",scores=scores,previous=prev,eligible=set(scores.index),initial=not prev)


def test_buffer_edges_and_exit():
    base = {"44":.03,"45":.035,"99":.04}
    w, d = alloc(BufferAllocator(), base)
    assert "44" in w and "45" not in w and "99" not in w
    assert len(w)==30 and d["outside_top"]==1 and sum(w.values())==pytest.approx(1)
    assert "44" not in alloc(BufferAllocator(30,0),base)[0]


def test_hard_threshold_with_funding():
    prev={"0":1/30-.005,"1":1/30+.00499}
    w,d = alloc(BufferAllocator(),prev)
    assert d["locked"]==["1"] and w["1"]==prev["1"]
    assert w["0"]!=prev["0"]
    assert sum(w.values())==pytest.approx(1)


def test_infeasible_freeze_is_logged():
    prev={str(k):.03 for k in range(30)}
    w,d=alloc(BufferAllocator(),prev)
    assert d["released"] and sum(w.values())==pytest.approx(1)
    assert max(w.values()) <= .05+1e-10
    assert all(w[k]==prev[k] for k in d["locked"])


def test_invalid_universe_and_bounds():
    with pytest.raises(ValueError):
        BufferAllocator(keep=20)
    with pytest.raises(ValueError):
        alloc(BufferAllocator(),{},n=29)
    with pytest.raises(ValueError):
        alloc(BufferAllocator(),{"1":float("nan")})


def test_same_industry_demeaning():
    x=pd.DataFrame([[2,4,1,3],[4,0,1,1]])
    g=pd.DataFrame([["A","A","B","B"],["A","B","A","B"]])
    y=neutral(x,g)
    np.testing.assert_allclose(y,[[-1,1,-1,1],[1.5,-.5,-1.5,.5]])
    with pytest.raises(ValueError):
        neutral(x,g.iloc[1:])


def test_same_support_and_no_future_shift():
    x=pd.DataFrame(np.arange(96,dtype=float).reshape(3,32)+1)
    p=pd.concat({"total_mv":x.iloc[::-1].reset_index(drop=True)+2},axis=1)
    fin=pd.concat({k:x for k in ("roe","equity_parent","ocf")},axis=1)
    fin.loc[0,("ocf",1)]=np.nan
    s=financial_scores(x,p,fin)
    assert all(v.iloc[0].isna().sum()==1 and np.isnan(v.iloc[0,1]) for v in s.values())
    fin.loc[2,("roe",2)]=1e9
    changed=financial_scores(x,p,fin)
    for k in s:
        pd.testing.assert_frame_equal(s[k].iloc[:2],changed[k].iloc[:2])


def test_paired_nav_strict_end():
    x=pd.DataFrame({"a":np.ones(251),"b":np.linspace(1,1.1,251)})
    r=paired_replays(x,[("b","a")],10)
    assert r.net_periods[0]==25 and r.delta[0]==pytest.approx(.1)
    with pytest.raises(ValueError):
        paired_replays(x.iloc[:-1],[("b","a")],10)
