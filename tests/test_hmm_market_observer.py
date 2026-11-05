import numpy as np
import pandas as pd
import pytest
from certalpha.hmm_market_observer import observations, observe, _mapping

def test_calendar_gap_blocks(tmp_path):
    dates=pd.bdate_range('2020-01-01',periods=35).strftime('%Y-%m-%d')
    pd.DataFrame({'date':dates}).to_csv(tmp_path/'calendar.csv',index=False)
    pd.DataFrame({'date':dates.delete(22),'close':np.arange(34)+100}).to_csv(tmp_path/'market.csv',index=False)
    with pytest.raises(ValueError,match='缺口'):
        observations(tmp_path/'market.csv',tmp_path/'calendar.csv',dates[0],dates[-1])

def test_mapping_rejects_ambiguous_and_is_permutation_invariant():
    means=np.array([[.1,1,.8],[.1,1,.2],[-.1,1,-.2],[-.1,1,-.8]])
    a=_mapping(means); order=[2,0,3,1]; b=_mapping(means[order])
    assert [a[i] for i in order]==[b[i] for i in range(4)]
    assert _mapping(np.ones((4,3))) is None

def test_prefix_causality():
    rng=np.random.default_rng(4); x=rng.normal(size=(145,3)); dates=np.array([str(i) for i in range(len(x))])
    a=observe(dates,x,train_window=100,refit_every=10)
    x[130:]+=100
    b=observe(dates,x,train_window=100,refit_every=10)
    assert a[:30]==b[:30]

def test_missing_feature_fails():
    x=np.random.default_rng(7).normal(size=(120,3));x[105,1]=np.nan
    with pytest.raises(ValueError,match='缺口'):
        observe(np.arange(120),x,train_window=100)
