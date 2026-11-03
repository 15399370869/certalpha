from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from pathlib import Path
import sqlite3

import pandas as pd
import pytest

from certalpha.evaluation_access import EvaluationAccessLedger, EvaluationAccessError
from certalpha import tsfresh_execution_guard as guard


def registered(tmp_path):
    ledger=EvaluationAccessLedger(tmp_path/'central'/'access.sqlite3',create=True)
    ledger.register('contract','bundle')
    return ledger


def test_repeat_preflight_never_claims_execution(tmp_path):
    ledger=registered(tmp_path)
    for _ in range(3): ledger.note('contract','PREFLIGHT_WAITING',{'no_scores':True})
    state=ledger.state('contract')
    assert state['state']=='REGISTERED' and state['attempt'] is None


def test_central_claim_survives_empty_or_alternate_output_directory(tmp_path):
    ledger=registered(tmp_path); ledger.bind_snapshot('contract','bundle','input')
    first=ledger.claim('contract','bundle','input')
    (tmp_path/'alternate_output').mkdir()
    same_ledger=EvaluationAccessLedger(ledger.path)
    with pytest.raises(EvaluationAccessError,match='already claimed'):
        same_ledger.claim('contract','bundle','input')
    assert same_ledger.state('contract')['attempt']==first


def test_atomic_claim_only_one_competitor_wins(tmp_path):
    ledger=registered(tmp_path); ledger.bind_snapshot('contract','bundle','input')
    def contender(_):
        try: return EvaluationAccessLedger(ledger.path).claim('contract','bundle','input')
        except EvaluationAccessError: return None
    with ThreadPoolExecutor(max_workers=2) as pool: results=list(pool.map(contender,range(2)))
    assert sum(x is not None for x in results)==1


def test_post_access_technical_recovery_keeps_exact_attempt_inputs_and_model(tmp_path):
    ledger=registered(tmp_path); ledger.bind_snapshot('contract','bundle','input')
    attempt=ledger.claim('contract','bundle','input')
    ledger.transition('contract','OPEN_INPUTS')
    ledger.transition('contract','TECHNICAL_FAILURE',details={'error':'disk transient'})
    for bundle,snapshot in [('changed-model','input'),('bundle','new-input')]:
        with pytest.raises(EvaluationAccessError,match='identical'):
            ledger.claim('contract',bundle,snapshot,recover=True)
    assert ledger.claim('contract','bundle','input',recover=True)==attempt
    ledger.transition('contract','OPEN_INPUTS')
    ledger.transition('contract','RESULT_GENERATED',result_sha256='result')
    with pytest.raises(EvaluationAccessError,match='result exists'):
        ledger.claim('contract','bundle','input',recover=True)
    ledger.transition('contract','SEAL',result_sha256='result')
    with pytest.raises(EvaluationAccessError,match='already sealed'):
        ledger.claim('contract','bundle','input',recover=True)


def test_alive_owner_cannot_be_stolen(tmp_path):
    ledger=registered(tmp_path); ledger.bind_snapshot('contract','bundle','input')
    ledger.claim('contract','bundle','input')
    with pytest.raises(EvaluationAccessError,match='still running'):
        ledger.claim('contract','bundle','input',recover=True)


def test_missing_ledger_does_not_silently_reset(tmp_path):
    with pytest.raises(EvaluationAccessError,match='refuse to recreate'):
        EvaluationAccessLedger(tmp_path/'nonexistent.sqlite3')


@pytest.mark.parametrize('sql',[
    "UPDATE campaigns SET state='READY'",
    "UPDATE campaigns SET bundle='replacement'",
    "UPDATE events SET hash='invalid'",
])
def test_access_log_or_state_tampering_blocks_execution(tmp_path,sql):
    ledger=registered(tmp_path)
    with sqlite3.connect(ledger.path) as db: db.execute(sql)
    with pytest.raises(EvaluationAccessError): ledger.state('contract')


def test_126_sessions_without_label_tail_are_not_mature():
    calendar=pd.bdate_range('2026-10-26',periods=131)
    assert not guard.preflight_calendar(calendar[:126],today=date(2027,10,1))['ready']
    assert guard.preflight_calendar(calendar,today=date(2027,10,1))['ready']


def test_preflight_after_start_with_immature_source_has_no_claim_or_price_read(tmp_path,monkeypatch):
    ledger=registered(tmp_path)
    source=tmp_path/'source'/'TRD_Dalyr'; source.mkdir(parents=True)
    pd.DataFrame({'Trddt':pd.bdate_range('2026-10-26',periods=10)}).to_parquet(source/'2026_p000.parquet')
    manifest={'contract_sha256':'contract','sha256':'bundle','minimum_free_bytes':0}
    monkeypatch.setattr(guard,'verify_bundle',lambda _: (manifest,ledger))
    from certalpha import csmar_loader,pit_data
    monkeypatch.setattr(csmar_loader,'CSMAR_DIR',source.parent)
    def forbidden(*args,**kwargs): raise AssertionError('price panel must not be read')
    monkeypatch.setattr(pit_data,'get_panel',forbidden)
    result=guard.preflight(bundle_dir=tmp_path,today=date(2026,11,15))
    assert result['status']=='WAITING_MATURE_DATA'
    assert ledger.state('contract')['state']=='REGISTERED'
    assert not (tmp_path/'input_snapshot').exists()


@pytest.mark.parametrize('target',['pool','protocol','dsl','package'])
def test_full_bundle_rejects_runtime_identity_drift_before_access(tmp_path,monkeypatch,target):
    for name in ['pool','protocol']: (tmp_path/name).write_text(name)
    assets={name:{'relative':name,'original':str(tmp_path/name),'sha256':guard.sha(tmp_path/name)} for name in ['pool','protocol']}
    inventory={'sha256':'source'}; env={'sha256':'packages'}
    doc=guard.write_new(tmp_path/'manifest.json',{'registered_at_utc':'2026-10-25T00:00:00+00:00',
        'contract_sha256':'c','assets':assets,'source_inventory':inventory,'environment':env,
        'central_ledger_path':str(tmp_path/'db.sqlite3')})
    ledger=EvaluationAccessLedger(tmp_path/'db.sqlite3',create=True); ledger.register('c',doc['sha256'])
    monkeypatch.setattr(guard,'code_inventory',lambda _: {'sha256':'changed'} if target=='dsl' else inventory)
    monkeypatch.setattr(guard,'environment_inventory',lambda: {'sha256':'changed'} if target=='package' else env)
    if target in ('pool','protocol'): (tmp_path/target).write_text('modified')
    with pytest.raises(EvaluationAccessError,match='drift'): guard.verify_bundle(tmp_path)
    assert ledger.state('c')['state']=='REGISTERED'


def test_generated_checkpoint_is_published_once_without_replacement(tmp_path):
    out=tmp_path/'checkpoint.json'
    first=guard.write_checkpoint(out,{'result':'first'})
    with pytest.raises(FileExistsError): guard.write_checkpoint(out,{'result':'replacement'})
    assert guard.verified(out)==first


def test_checkpoint_disk_failure_recovers_same_computation_only(tmp_path,monkeypatch):
    ledger=registered(tmp_path); ledger.bind_snapshot('contract','bundle','input')
    manifest={'contract_sha256':'contract','sha256':'bundle'}; snapshot={'sha256':'input'}
    monkeypatch.setattr(guard,'preflight',lambda **_: {'status':'READY_BOUND_SNAPSHOT'})
    monkeypatch.setattr(guard,'verify_bundle',lambda _: (manifest,ledger))
    monkeypatch.setattr(guard,'_verify_snapshot',lambda *_: snapshot)
    actual_write=guard.write_checkpoint
    def disk_error(*args): raise OSError('injected disk failure')
    monkeypatch.setattr(guard,'write_checkpoint',disk_error)
    with pytest.raises(OSError): guard.execute(lambda *_:{'status':'PASS','score':1},bundle_dir=tmp_path)
    assert ledger.state('contract')['state']=='TECHNICAL_FAILED'
    assert ledger.computation_digest('contract')
    monkeypatch.setattr(guard,'write_checkpoint',actual_write)
    with pytest.raises(EvaluationAccessError,match='differs'):
        guard.execute(lambda *_:{'status':'PASS','score':2},recover=True,bundle_dir=tmp_path)
    recovered=guard.execute(lambda *_:{'status':'PASS','score':1},recover=True,bundle_dir=tmp_path)
    assert recovered['status']=='SEALED'
    def forbidden(*args): raise AssertionError('sealed evaluation must never recompute')
    assert guard.execute(forbidden,bundle_dir=tmp_path)['status']=='ALREADY_SEALED'
