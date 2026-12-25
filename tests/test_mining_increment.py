import numpy as np
import pandas as pd
import pytest

from certalpha.mining_increment import arms, conditional, bound
from certalpha.mining_signals import Signals, peers
from certalpha.mining_proposals import FAMILIES, menu
from certalpha.statistical_validation import InferencePolicy


def sample():
    rng = np.random.default_rng(273)
    x = pd.DataFrame(rng.normal(0,.01,(95,60)))
    ind = pd.DataFrame(np.tile(np.arange(60)%4,(95,1)))
    panel = pd.concat(dict(universe_member=x.notna(), close=100*(1+x).cumprod(),
                           volume=x.abs()+1, amount=1+x),axis=1)
    return panel,ind


def test_specific():
    p,ind = sample()
    s = Signals(p,ind)
    peers_ = peers(s.r,ind)
    assert peers_.iloc[-1,0] == pytest.approx(s.r.iloc[-1,4::4].mean())
    y = s.r.iloc[-60:,0].values
    a = np.column_stack([np.ones(60),s.market.iloc[-60:,0],peers_.iloc[-60:,0]])
    residual = y-a@np.linalg.lstsq(a,y,rcond=None)[0]
    assert s.build('specific(60)')[0].iloc[-1,0] == pytest.approx(-residual.std())


@pytest.mark.parametrize('family', FAMILIES)
def test_cutoff(family):
    p,g = sample()
    s,t = Signals(p,g),Signals(p.iloc[:-7],g.iloc[:-7])
    for expr in menu(family):
        x = s.build(expr)[0]
        assert x.iloc[-1].notna().sum() > 45
        pd.testing.assert_frame_equal(x.iloc[:-7],t.build(expr)[0])


def test_common():
    p,ind = sample()
    s = Signals(p,ind)
    candidate = s.r.copy()
    candidate.iloc[-1,0] = np.nan
    alt = s.r.copy()
    alt.iloc[-1,1] = np.nan
    a = arms([s.close],candidate,alt,s.members)
    assert a['original'].iloc[-1].count()==60
    for k in ('baseline','augmented','substitute'):
        assert a[k].iloc[-1].count()==58
    with pytest.raises(ValueError,match='完全解释'):
        conditional(s.close,[s.close],ind,s.r)


def test_intervals():
    policy = InferencePolicy(alpha=.05/252)
    y = np.random.default_rng(45).normal(size=120)
    assert bound(y+3,policy)['decision']=='通过'
    assert bound(y-3,policy)['decision']=='未通过'
    assert bound(y-y.mean(),policy)['decision']=='证据不足'
    assert bound(y*0,policy)['decision']=='无变化'
    with pytest.raises(ValueError):
        bound(y[:16],policy)


def test_four_arm_with_actual_execution(tmp_path):
    from test_portfolio_execution_layer import _panel
    from scripts.validation_study import increment
    _,panel = _panel(92,40)
    panel.attrs['universe_coverage'] = dict(membership_complete=True,source='SYNTHETIC_TEST_ONLY')
    idx = panel.index[20:]
    cols = panel['close'].columns
    rng = np.random.default_rng(123)
    def signal():
        return pd.DataFrame(rng.normal(size=(len(idx),len(cols))),index=idx,columns=cols)
    a,x,alt = signal(),signal(),signal()
    ind = pd.DataFrame(np.tile(np.arange(40)%4,(len(idx),1)),index=idx,columns=cols)
    rules = dict(lag=5,alpha=.05,comparisons=252,min_rankic=0,min_bp=0,
                 max_extra_turnover=0,max_extra_drawdown=0)
    plan = dict(horizon=5,top_n=10,cash_warmup=True,test_start=str(idx[0].date()),
                end=str(idx[-1].date()),costs='portfolio_execution@6.0.0',increment_rules=rules)
    row = increment(plan,panel,[],[a],dict(run='synth'),tmp_path,research=(x,alt,[a],ind))
    assert len(row['files'])==4
    assert row['audit']['scope']['decision']=='无变化'
    assert row['audit']['net']==row['audit']['total']
    assert row['audit']['residual']['n']==len(idx)-5
