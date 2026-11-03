import hashlib,json,sqlite3
import numpy as np
import pandas as pd
import pytest
import certalpha.online_shadow as m
from certalpha.factor_search.candidate import similarity_cluster_for

@pytest.fixture
def prices():
    rng=np.random.default_rng(17)
    return pd.DataFrame(100*np.exp(np.cumsum(rng.normal(0,.01,(100,5)),axis=0)),index=pd.bdate_range('2020-01-01',periods=100),columns=list('ABCDE'))

@pytest.fixture
def service(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'now',lambda:'2020-01-01T20:00:00+08:00')
    s=m.ShadowService(tmp_path/'test.sqlite')
    calendar=tmp_path/'calendar.json';calendar.write_text(json.dumps({'source':'SYNTHETIC_TEST_CALENDAR','dates':list(pd.bdate_range('2020-01-01',periods=300).strftime('%Y-%m-%d'))}))
    s.freeze('c',{'scope':'SHADOW_ONLY','daily_market_assumption':'AKSHARE_DAILY_AVAILABLE','calendar_status':'VERIFIED_INPUT','calendar_file':str(calendar),'calendar_sha256':hashlib.sha256(calendar.read_bytes()).hexdigest(),'outcome_horizon_sessions':20,'minimum_training_candidates':100,'outcome_thresholds':{'rankic_min':.01,'worst_block_ic_min':0.,'turnover_max':1.}})
    return s

def proposal():
    return dict(candidate_id='p',expression='rank(close)',similarity_cluster=similarity_cluster_for('rank(close)'),parent_candidates=[],generation_method='LLM',economic_hypothesis_id='h',evaluation_sessions=list(pd.bdate_range('2020-01-03',periods=20).strftime('%Y-%m-%d')))

def test_training_truncation_and_future_perturbation(prices):
    cutoff=str(prices.index[79].date());a=m.fit_stock(prices,cutoff)
    changed=prices.copy();changed.iloc[80:]=99999
    b=m.fit_stock(changed,cutoff);c=m.fit_stock(prices.iloc[:80],cutoff)
    for k in ('coef','mean','scale','intercept','training_rows','training_data_sha256','last_training_signal'):assert a[k]==b[k]==c[k]
    assert pd.Timestamp(a['last_training_signal'])<=prices.index[74]

def test_feature_prefix(prices):
    a=m.features(prices);b=m.features(prices.iloc[:70])
    for key in a:pd.testing.assert_frame_equal(a[key].iloc[:70],b[key])

def test_history_revision_refused(prices):
    model=m.fit_stock(prices,str(prices.index[79].date()));prices.iloc[0,0]*=2
    with pytest.raises(ValueError,match='revised'):m.stock_predict(model,prices)

def test_daily_idempotent_and_catchup(service,prices,monkeypatch):
    monkeypatch.setattr(m,'now',lambda:'2026-10-30T20:00:00+08:00')
    service.register_model('m',m.fit_stock(prices,str(prices.index[79].date())))
    a=service.daily('c','m',prices,available_at=m.now());service.daily('c','m',prices,available_at=m.now())
    assert a['mode']=='HISTORICAL_CATCHUP' and len(service.all('prediction'))==1
    prices.iloc[-1,0]*=1.1
    with pytest.raises(ValueError,match='conflicting'):service.daily('c','m',prices,available_at=m.now())

@pytest.mark.parametrize('change',[{'future_ic':.4},{'similarity_cluster':'fake'}])
def test_future_metrics_and_forged_cluster_refused(service,change):
    with pytest.raises(ValueError):service.propose('c',{**proposal(),**change})

def test_immature_and_engineering_outcome(service,tmp_path,monkeypatch):
    p=proposal();service.propose('c',p)
    body={'status':'ENGINEERING_REJECTED','daily_rankic':{},'turnover':None,'label_available_at':'2020-02-10T20:00:00+08:00'}
    f=tmp_path/'e.json';f.write_text(json.dumps(body));r={**body,'evidence_file':str(f),'evidence_sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
    with pytest.raises(ValueError,match='immature'):service.outcome('c','p',r)
    monkeypatch.setattr(m,'now',lambda:'2020-02-11T20:00:00+08:00')
    assert service.outcome('c','p',r)['label'] is None
    assert service.train_candidate('c','m')['eligible_unique_clusters']==0

def test_missing_and_forged_economic_evidence(service,tmp_path,monkeypatch):
    service.propose('c',proposal());monkeypatch.setattr(m,'now',lambda:'2020-02-11T20:00:00+08:00')
    body={'status':'ECONOMIC_EVALUATED','daily_rankic':{},'turnover':.5,'label_available_at':'2020-02-10T20:00:00+08:00'}
    f=tmp_path/'e.json';f.write_text(json.dumps(body));r={**body,'evidence_file':str(f),'evidence_sha256':'0'*64}
    with pytest.raises(ValueError,match='changed'):service.outcome('c','p',r)
    r['evidence_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='missing'):service.outcome('c','p',r)

def test_backup_and_immutability(service,tmp_path):
    service.propose('c',proposal());assert service.backup(tmp_path/'backup.sqlite')==service.verify()
    with service.db() as db,pytest.raises(sqlite3.IntegrityError):db.execute('DELETE FROM facts')

def test_unproven_promotion_refused(service,prices):
    service.register_model('m',m.fit_stock(prices,str(prices.index[79].date())))
    with pytest.raises(ValueError,match='not passed'):service.release('c','m',action='PROMOTE',reviewer='test')
    service.release('c','m',action='SHADOW_START',reviewer='test')
    with pytest.raises(ValueError,match='already selected'):service.release('c','m',action='SHADOW_START',reviewer='test')
    assert service.release('c','m',action='ROLLBACK',reviewer='test')['production_use_allowed'] is False

def test_tamper_detected(service):
    with service.db() as db:
        db.execute('DROP TRIGGER immutable_fact_update');db.execute("UPDATE facts SET body='{}'")
    with pytest.raises(ValueError,match='integrity'):service.verify()

def test_candidate_train_score_and_paired_batch(service,tmp_path,monkeypatch):
    # Artificial names/labels exercise plumbing, never evidence of model quality.
    for i in range(100):
        p=proposal();p.update(candidate_id='train'+str(i),expression='x'+str(i)+'+close')
        p['similarity_cluster']=similarity_cluster_for(p['expression']);service.propose('c',p)
    monkeypatch.setattr(m,'now',lambda:'2020-02-11T20:00:00+08:00')
    for i in range(100):
        p=proposal();body={'status':'ECONOMIC_EVALUATED','daily_rankic':{d:(.03 if i%2 else -.03) for d in p['evaluation_sessions']},'turnover':.5,'label_available_at':'2020-02-10T20:00:00+08:00'}
        f=tmp_path/(str(i)+'.json');f.write_text(json.dumps(body))
        service.outcome('c','train'+str(i),{**body,'evidence_file':str(f),'evidence_sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
    assert service.train_candidate('c','candidate1')['status']=='CHALLENGER_CREATED'
    monkeypatch.setattr(m,'now',lambda:'2020-02-12T20:00:00+08:00')
    for i in range(4):
        p=proposal();p.update(candidate_id='new'+str(i),expression='new'+str(i)+'+close',evaluation_sessions=list(pd.bdate_range('2020-03-02',periods=20).strftime('%Y-%m-%d')))
        p['similarity_cluster']=similarity_cluster_for(p['expression']);service.propose('c',p)
        assert 0<=service.score('c',p['candidate_id'],'candidate1')['probability']<=1
    batch=service.freeze_batch('c','b','candidate1',['new0','new1','new2','new3'],2)
    assert all(len(x)==2 for x in batch['selection'].values())
    assert service.evaluate_batches('c','candidate1')['status']=='INSUFFICIENT_OR_FAILED'
    with pytest.raises(ValueError,match='reused|overlap'):service.freeze_batch('c','duplicate','candidate1',['new0','new1','new2','new3'],2)
    child=proposal();child.update(candidate_id='child',expression='novel+close',parent_candidates=['train0'],evaluation_sessions=list(pd.bdate_range('2020-03-02',periods=20).strftime('%Y-%m-%d')))
    child['similarity_cluster']=similarity_cluster_for(child['expression']);service.propose('c',child)
    with pytest.raises(ValueError,match='ancestry'):service.score('c','child','candidate1')

def test_verified_calendar_cannot_skip_sessions(service):
    p=proposal();p['evaluation_sessions']=list(pd.bdate_range('2020-01-03',periods=21).strftime('%Y-%m-%d'))
    p['evaluation_sessions'].pop(2)
    with pytest.raises(ValueError,match='consecutive'):service.propose('c',p)
