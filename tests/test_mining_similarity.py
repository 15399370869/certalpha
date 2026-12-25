"""Only development input scores are compared. No provider calls or return labels."""
import json

import numpy as np
import pandas as pd
import pytest

from certalpha import mining_workbench as mw, proposal_review
from scripts import mining_campaign as campaign
from test_mining_workbench import sandbox


def frame(days=30,stocks=80):
    return pd.DataFrame(np.tile(np.arange(stocks,dtype=float),(days,1)),
        index=pd.bdate_range('2022-01-03',periods=days),columns=[f'{i:06}' for i in range(stocks)])


def test_same_opposite_and_sign_changes():
    from certalpha.mining_similarity import measure
    a=frame()
    for b,flag,mean,overlap in [(a**3,'same',1.,1.),(-a,'inverse',-1.,0.)]:
        s=measure(a,b[b.columns[::-1]],30,5)
        assert s['flag']==flag and s['mean']==pytest.approx(mean)
        assert s['absolute']==pytest.approx(1.) and s['overlap']==overlap
        assert s['rank_days']==30 and s['rebalance_days']==6
    mixed=a.copy()
    mixed.iloc[::2]*=-1
    x=measure(a,mixed,30,5)
    assert x['flag']=='mixed' and x['mean']==pytest.approx(0.) and x['absolute']==pytest.approx(1.)


def test_insufficient_missing_constant_ties_and_rebalance_calendar():
    from certalpha.mining_similarity import measure
    a=frame()
    for b in (a*0, a.iloc[:19], a.iloc[:,:29]):
        s=measure(a,b,30,5)
        assert s['flag']=='insufficient' and s['overlap'] is None and s['mean'] is None
        json.dumps(s,allow_nan=False)
    tie=a.copy()
    tie.iloc[:,49]=50
    s=measure(a,tie,30,5)
    assert s['rank_days']==30 and s['tied_days']==6 and s['overlap'] is None
    thin=measure(a,a.iloc[:,:40],30,5)
    assert thin['flag']=='same' and thin['overlap'] is None
    b=a.copy()
    b.iloc[::5]=np.nan
    b.iloc[:,0]=np.inf
    s=measure(a,b,30,5)
    assert s['rank_days']==24 and s['rebalance_days']==0 and s['overlap'] is None


def test_preview_bound_to_actual_registration_and_blind_scope(sandbox,monkeypatch):
    monkeypatch.setattr(campaign.v,'labels',lambda *_:pytest.fail('read labels'))
    body=dict(sandbox,hypothesis='downside(20) 与 downside(10) 预测价值')
    check=mw.register(body,preview=True)
    assert not campaign.HOME.exists()
    signal=check['similarity']
    assert set(signal['rows'])=={'downside(10)','downside(20)'}
    first=signal['rows']['downside(10)']
    assert first['peer']['expression']=='downside(20)' and first['history']==[]
    assert first['pool']['expression']=='rank(-(close/delay(close,21)-1))'
    assert first['simple']['expression']=='普通低波动(10)'
    assert signal['end']<'2022-12-30' and signal['start']>='2022-01-01'
    assert first['pool']['overlap'] is None
    run=mw.register(body)
    folder=mw.directory(run['id'])
    job,=mw.catalog()['jobs']
    assert job['review']['similarity']==signal
    mw.verify(folder,job['sha'])
    assert 'similarity' not in proposal_review.batch_prompt(campaign.mp.SYSTEM,check['families']['downside'])
    blind=mw.register(dict(body,research_mode='blind'),preview=True)
    assert blind['similarity']['status']=='blind' and not blind['similarity']['rows']
    assert blind['budget']['slots']==check['budget']['slots']==2


def test_prior_scores_only_self_excluded_and_cross_family_kept(sandbox,monkeypatch):
    from certalpha import mining_similarity as sim
    from certalpha.next_hypotheses import digest
    plan=mw.read(mw.directory(mw.register(sandbox)['id'])/'registration.json')
    p,i,_,_=campaign.development_inputs(mw.RUNS/plan['inputs'])
    def source(name,ok=True):
        return [dict(study='prior',sha='a'*64,attempts=[dict(ref=name,scored=ok,role='主实验')])]
    history={'downside(10)':source('self'),'market_resid(60)':source('other'),
             'downside(20)':source('failed',False),'invalid(30)':source('bad')}
    review=dict(budget=dict(mode='guided'),families={'downside':dict(task=dict(
        allowed=['downside(10)'],focus=['downside(10)']))})
    first=sim.report(plan,review,history,p,i)
    row=first['rows']['downside(10)']
    assert row['tested']==row['comparable']==1
    assert row['history'][0]['expression']=='market_resid(60)'
    assert row['history'][0]['evidence'][0]['ref']=='other'
    assert first['fingerprint']==digest({k:v for k,v in first.items() if k!='fingerprint'})
    # Change the later evaluation period, then force a cold rebuild. Never read a return label.
    p.loc['2023':,'close']=0.0
    i.loc['2023':]=0
    monkeypatch.setattr(sim,'_cache',None)
    assert first==sim.report(plan,review,history,p,i)
    # Provenance is rebuilt even on a cache hit.
    history['market_resid(60)']=source('new')
    second=sim.report(plan,review,history,p,i)
    assert first['fingerprint']!=second['fingerprint']


def test_eligible_universe_and_same_sign_not_confused_with_inverse():
    from certalpha.mining_similarity import measure
    a=frame()
    b=a.copy()
    b.iloc[:,60:]=-10000
    a.iloc[:,60:]=np.nan
    out=measure(a,b,30,5)
    assert out['min_common']==60 and out['mean']==out['overlap']==1
    with pytest.raises(ValueError):
        measure(a,b.sort_index(ascending=False),30,5)


def test_cached_average_ranks_agree_with_independent_daily_reference():
    from certalpha.mining_similarity import Ranked,measure
    from certalpha.factor_diversity import daily_cross_section_similarity
    rng=np.random.default_rng(92)
    a=frame(110,130)
    b=a.copy()
    for scores in (a,b):
        values=rng.normal(size=scores.shape).round(2)
        values[rng.random(scores.shape)<.12]=np.nan
        scores.iloc[:,:]=values
    cached=Ranked(a)
    out=measure(cached,Ranked(b),30,5)
    reference=daily_cross_section_similarity(a,b)
    daily=[x['rank_corr'] for x in reference['daily']]
    assert out['mean']==pytest.approx(np.mean(daily),abs=1e-8)
    assert out['absolute']==pytest.approx(np.mean(np.abs(daily)),abs=1e-8)
    observed=[]
    for d in a.index[::5]:
        table=pd.concat([a.loc[d],b.loc[d]],axis=1).dropna()
        top=[x.nlargest(30,keep='all').index for _,x in table.items()]
        if len(table)>=60 and all(len(ix)==30 for ix in top):
            observed.append(len(top[0].intersection(top[1]))/30)
    assert out['rebalance_days']==len(observed)
    assert out['overlap']==pytest.approx(np.mean(observed),abs=1e-8)
    assert measure(cached,cached,30,5)['mean']==1.0


def test_changed_comparison_rechecked_before_sending(sandbox,monkeypatch):
    from certalpha import mining_similarity as sim
    run=mw.register(dict(sandbox,hypothesis='downside(30) 复核独立预测'))
    job,=mw.catalog()['jobs']
    monkeypatch.setattr(sim,'report',lambda *_:dict(status='blind',rows={}))
    monkeypatch.setattr(campaign,'propose',lambda *_:pytest.fail('unexpected provider call'))
    with pytest.raises(ValueError,match='证据发生变化'):
        mw.work(run['id'],job['sha'])
