import hashlib
import json
import numpy as np
import pandas as pd
import pytest
from certalpha.online_shadow import fit_stock, digest, frame_hash, now
from certalpha.production_candidate import CandidateRuntime


@pytest.fixture
def candidate(tmp_path):
    rng=np.random.default_rng(20261031)
    panel=pd.DataFrame(100*np.exp(rng.normal(0,.01,(201,5)).cumsum(axis=0)),
                       index=pd.bdate_range('2018-01-01',periods=201),columns=list('ABCDE'))
    model=fit_stock(panel,str(panel.index[-2].date()))
    rt=CandidateRuntime(tmp_path/'account.sqlite3')
    rt.service.freeze('c',{'scope':'SHADOW_ONLY','daily_market_assumption':'AKSHARE_DAILY_AVAILABLE',
        'outcome_horizon_sessions':20,'calendar_status':'DEMO_UNVERIFIED','minimum_training_candidates':100,
        'outcome_thresholds':{'rankic_min':.01,'worst_block_ic_min':0.,'turnover_max':1.}})
    rt.service.register_model('m',model)
    cfg={'mode':'HISTORICAL_REPLAY','execution_protocol':'shadow_top5_equal_intents_v1',
         'model_id':'m','model_sha256':digest(model),'contract_id':'c','stocks':list(panel.columns),'timeout_seconds':60}
    rt.release('r1',cfg,role='release_operator')
    path=tmp_path/'close.parquet';panel.to_parquet(path)
    job={'close_parquet':str(path),'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
         'prefix_sha256':frame_hash(panel),'expected_session':str(panel.index[-1].date()),
         'data_quality':'REGISTERED_REPLAY_CLOSE_ONLY','available_at':now()}
    return rt,cfg,job,panel


def test_cached_result_tamper_refused(candidate):
    rt,_,job,_=candidate;rt.tick(job)
    with rt.service.db() as db:db.execute("UPDATE runtime_jobs SET result='{}'")
    with pytest.raises(ValueError,match='cached result'):rt.tick(job)


def test_audit_fact_tamper_refused_before_cached_replay(candidate):
    rt,_,job,_=candidate;rt.tick(job)
    with rt.service.db() as db:
        # Simulate an out-of-band administrator bypass, confined to the test DB.
        db.execute('DROP TRIGGER immutable_fact_update')
        db.execute("UPDATE facts SET body='{}' WHERE kind='runtime_decision'")
    with pytest.raises(ValueError,match='integrity'):rt.tick(job)


@pytest.mark.parametrize('event',['release_switch','lease_expiry'])
def test_inflight_invalidation_prevents_commit(candidate,monkeypatch,event):
    rt,cfg,job,_=candidate;original=rt.service.daily
    def invalidate(*args,**kwargs):
        result=original(*args,**kwargs)
        if event=='release_switch':rt.release('r2',cfg,role='release_operator')
        else:
            with rt.service.db() as db:db.execute('UPDATE runtime_jobs SET lease=0')
        return result
    monkeypatch.setattr(rt.service,'daily',invalidate)
    with pytest.raises(RuntimeError,match='release changed|lease expired'):rt.tick(job)
    assert not rt.service.all('runtime_decision')
    assert rt.health()['jobs'][0]['state']=='FAILED'


def test_parser_uses_verified_bytes_even_if_path_changes(candidate,monkeypatch):
    rt,_,job,panel=candidate;original=pd.read_parquet
    def replace_path_then_parse(source,*args,**kwargs):
        assert hasattr(source,'read')
        changed=panel*2;changed.to_parquet(job['close_parquet'])
        return original(source,*args,**kwargs)
    monkeypatch.setattr(pd,'read_parquet',replace_path_then_parse)
    result=rt.tick(job)
    assert result['input_prefix_sha256']==frame_hash(panel)


def test_watchdog_detects_missing_database(tmp_path):
    from scripts.candidate_watchdog import check
    config=tmp_path/'config.json'
    config.write_text(json.dumps({'accounts':[{'id':'missing','runtime_controller':'production_candidate_v1',
                                              'db':str(tmp_path/'absent.sqlite')}]}))
    result=check(config,tmp_path/'monitor')
    assert result['status']=='ALERT'
    assert not (tmp_path/'absent.sqlite').exists()
    assert (tmp_path/'monitor'/'alerts.jsonl').is_file()


def test_watchdog_detects_input_drift(candidate,tmp_path):
    from scripts.candidate_watchdog import check
    rt,_,job,_=candidate
    jobpath=tmp_path/'job.json';jobpath.write_text(json.dumps(job))
    config=tmp_path/'config.json';config.write_text(json.dumps({'accounts':[{'id':'drift',
        'runtime_controller':'production_candidate_v1','db':str(rt.service.path),'job':str(jobpath)}]}))
    from pathlib import Path
    Path(job['close_parquet']).write_bytes(b'corrupted')
    result=check(config,tmp_path/'monitor')
    assert any(x['reason']=='INPUT_HASH_CHANGED' for x in result['issues'])

def test_historical_candidate_discloses_unknown_state_and_blocks_execution(candidate):
    rt,_,job,_=candidate
    result=rt.tick(job)
    assert result['production_anomalies']['status']=='BLOCKED'
    assert result['execution_status']=='BLOCKED_STATE_ACTIONS_NOT_ACCEPTED'
    assert result['production_use_allowed'] is False

def test_forward_candidate_persists_unified_anomaly_report(candidate,monkeypatch):
    from certalpha import production_candidate as module
    from certalpha.production_anomalies import ProductionDataBlocked
    rt,cfg,job,_=candidate
    cfg={**cfg,'mode':'FORWARD_SHADOW','max_age_seconds':3600}
    rt.release('forward',cfg,role='release_operator')
    at=job['expected_session']+'T16:00:00+08:00'
    monkeypatch.setattr(module,'now',lambda:at)
    job={**job,'available_at':at}
    with pytest.raises(ProductionDataBlocked):rt.tick(job)
    assert rt.health()['jobs'][0]['state']=='FAILED'
    assert rt.health()['alerts'][0]['detail']['production_anomalies']['status']=='BLOCKED'

def test_changed_policy_rejects_cached_candidate_decision(candidate,monkeypatch):
    from certalpha import production_candidate as module
    rt,_,job,_=candidate;rt.tick(job)
    monkeypatch.setattr(module,'policy_hash',lambda:'f'*64)
    with pytest.raises(ValueError,match='policy changed'):rt.tick(job)

