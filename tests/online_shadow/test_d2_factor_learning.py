import json
import numpy as np
import pytest
from certalpha import d2_factor_learning as m


def fixture_arrays():
    rng=np.random.default_rng(31)
    x=rng.normal(size=(260,25,4)).astype('float32')
    y=(x[:,:,0]*.3+rng.normal(size=x.shape[:2])*.2).astype('float32')
    r=(y*.01+rng.normal(size=y.shape)*.005).astype('float32')
    eligible=np.ones(y.shape,bool);states=rng.normal(size=(260,4)).astype('float32')
    return x,y,r,eligible,states


def test_future_missing_prices_never_change_target_selection():
    score=np.tile(np.arange(25,dtype=float),(22,1));ret=np.full_like(score,.001)
    a=m.research_returns(score,ret,top_k=20)
    ret[5,-1]=np.nan;b=m.research_returns(score,ret,top_k=20)
    np.testing.assert_array_equal(a['weights'],b['weights'])
    assert b['missing_return_days']==1 and np.isnan(b['net'][5])
    result,_,_=m.metrics(score,score,ret)
    assert result['diagnostic_net_sharpe'] is None and m.reward(result) is None


def test_cash_shortfall_not_concentration():
    score=np.array([[3.,2.,np.nan]])
    p=m.research_returns(score,np.zeros_like(score),top_k=20)
    assert p['weights'].sum()==pytest.approx(.1)
    assert p['weights'].max()<=.05


def test_reward_does_not_label_undefined_metrics_as_failure():
    assert m.reward({'rankic':None,'icir':None,'diagnostic_net_sharpe':None}) is None
    bad={'rankic':-.1,'icir':-.4,'diagnostic_net_sharpe':-1.,'valid_ic_days':20,'mean_two_way_turnover':.5}
    assert m.reward(bad)<0


def test_training_future_perturbation_and_prefix_invariance():
    x,y,r,e,s=fixture_arrays();cfg={'horizon':5,'embargo':5,'epochs':1,'episode_sessions':20,'top_k':20,'cost_bps':20.}
    a=m.fit_fold(x,y,r,e,s,220,3,7,cfg)
    xx=x.copy();yy=y.copy();rr=r.copy();ss=s.copy();xx[220:]=1e6;yy[220:]=-1e6;rr[220:]=1e5;ss[220:]=99
    b=m.fit_fold(xx,yy,rr,e,ss,220,3,7,cfg)
    c=m.fit_fold(x[:220],y[:220],r[:220],e[:220],s[:220],220,3,7,cfg)
    assert json.dumps(a,sort_keys=True)==json.dumps(b,sort_keys=True)==json.dumps(c,sort_keys=True)
    for ep in a['episodes']:assert ep['fit_end_exclusive']-1+5<ep['inner_start']
    pred,actions=m.predict_fold(a,x[220:],e[220:],s[220:])
    assert set(pred)==set(m.METHODS)
    assert all(np.isfinite(v).all() for v in pred.values())
    assert all(sum(z['recipe'])==pytest.approx(1.) for z in actions)


def test_training_failure_memory_preserves_nonperformance():
    x,y,r,e,s=fixture_arrays();x[:,:,3]=np.nan
    a=m.fit_experts(x[:120],y[:120],e[:120],3,7,1)
    assert a['failure_memory'][3]['status']=='INSUFFICIENT'
    assert a['failure_memory'][3]['reward_update'] is False
    assert a['reliability'][3]==0


def test_policy_can_learn_negative_reward_avoidance():
    states=np.zeros((20,4),np.float32);rewards=np.full((20,6),-.1,np.float32);rewards[:,2]=.1
    fit=m.fit_policy(states,rewards,7,steps=200)
    import torch
    with torch.no_grad():p=m.restore(m.policy(),fit['state_dict'])(torch.zeros(4)).softmax(-1)
    assert int(p.argmax())==2 and float(p[2])>.8


def test_policy_refuses_missing_reward_rows():
    with pytest.raises(ValueError,match='too few'):m.fit_policy(np.zeros((20,4)),np.full((20,6),np.nan),7)
