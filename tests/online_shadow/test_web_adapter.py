import json
import threading
from types import SimpleNamespace

import pytest
from certalpha import online_shadow_web as web
from certalpha.online_shadow import ShadowService


@pytest.fixture
def registered(tmp_path, monkeypatch):
    monkeypatch.setattr(web, 'ROOT', tmp_path)
    monkeypatch.setattr(web, 'ACTIVE', {})
    out = tmp_path / 'certalpha_runs/demo'
    out.mkdir(parents=True)
    db = out / 'db.sqlite3'
    ShadowService(db)
    job = out / 'job.json'
    job.write_text(json.dumps(dict(db=str(db), close_parquet=str(out/'close.parquet'), evidence_directory=str(out/'evidence'))))
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'accounts':[dict(id='demo',name='Demo',mode='DEVELOPMENT_REPLAY',db=str(db),job=str(job),receipt_dir=str(out))]}))
    return config, out


def test_paths_and_unknown_accounts_fail_closed(registered):
    config, out = registered
    with pytest.raises(ValueError): web.local_path('../outside')
    with pytest.raises(ValueError): web.account('../demo', config)
    with pytest.raises(ValueError): web.account('unknown', config)
    with pytest.raises(ValueError): web.service({'db':str(out/'missing.sqlite3')})
    assert not (out/'missing.sqlite3').exists()


def test_orphan_receipt_is_interrupted_without_overwriting(registered):
    config, out = registered
    receipt = out/'web_orphan.json'
    receipt.write_text(json.dumps({'run_id':'web_orphan','status':'RUNNING'}))
    detail = web.detail('demo',config)
    assert detail['runs'][0]['status'] == 'INTERRUPTED'
    assert json.loads(receipt.read_text())['status'] == 'RUNNING'
    assert detail['production_use_allowed'] is False
    assert web.overview(config)['accounts'][0]['status']['forward_predictions']==0


def test_job_database_mismatch_refused(registered):
    config, out = registered
    p=out/'job.json';job=json.loads(p.read_text());job['db']=str(out/'other.sqlite3');p.write_text(json.dumps(job))
    with pytest.raises(ValueError, match='mismatch'):web.enqueue('demo',config)


@pytest.mark.parametrize('returncode,status',[(0,'PREDICTED'),(2,'WAITING_DATA'),(1,'FAILED')])
def test_worker_receipts_and_duplicate_submission(registered,monkeypatch,returncode,status):
    config,out=registered
    entered=threading.Event();release=threading.Event()
    def worker(*args,**kwargs):
        entered.set();assert release.wait(5)
        return SimpleNamespace(returncode=returncode,stdout=json.dumps({'status':status}),stderr='')
    monkeypatch.setattr(web.subprocess,'run',worker)
    first=web.enqueue('demo',config)
    assert entered.wait(5)
    assert web.enqueue('demo',config)['run_id']==first['run_id']
    release.set()
    # Queue barrier: the single worker completes the task before this future.
    web.POOL.submit(lambda:None).result(timeout=5)
    result=web.detail('demo',config)
    assert result['running'] is None
    assert result['runs'][0]['status']==status
    assert len(list(out.glob('web_*.json')))==1


def test_failed_worker_cannot_claim_prediction(registered,monkeypatch):
    config,out=registered
    monkeypatch.setattr(web.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=1,stdout='{"status":"PREDICTED"}',stderr='failure'))
    web.enqueue('demo',config);web.POOL.submit(lambda:None).result(timeout=5)
    assert web.detail('demo',config)['runs'][0]['status']=='FAILED'
