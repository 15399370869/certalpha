import json
from datetime import datetime,timezone
import pytest
from certalpha.local_publication import write,read,publish,recover
from scripts.candidate_watchdog import update_health

def test_successful_two_pointer_publication(tmp_path):
    a,b,j=[tmp_path/n for n in ['account.json','latest.json','journal.json']]
    write(a,{'old':1});publish(j,[(a,{'new':2}),(b,{'run':'next'})])
    assert read(a)=={'new':2} and read(b)=={'run':'next'} and read(j)['state']=='COMMITTED'

def test_stale_config_snapshot_does_not_drop_operator_change(tmp_path):
    path=tmp_path/'account.json';write(path,{'operator_added_account':True})
    with pytest.raises(RuntimeError,match='BEFORE_PREPARE'):
        publish(tmp_path/'journal.json',[(path,{'replacement':True})],expected_before={path:{'old':True}})
    assert read(path)=={'operator_added_account':True} and not (tmp_path/'journal.json').exists()

def test_mid_publication_exception_rolls_back(tmp_path):
    a,b,j=[tmp_path/n for n in ['account.json','latest.json','journal.json']]
    write(a,{'old':1})
    def fail(index):raise OSError('injected disk error')
    with pytest.raises(OSError):publish(j,[(a,{'new':2}),(b,{'run':'next'})],fault=fail)
    assert read(a)=={'old':1} and not b.exists() and read(j)['state']=='ROLLED_BACK'

def test_process_interruption_recovers_on_next_start(tmp_path):
    a,b,j=[tmp_path/n for n in ['account.json','latest.json','journal.json']]
    write(a,{'old':1});write(b,{'old':2})
    def crash(index):raise SystemExit(73)
    with pytest.raises(SystemExit):publish(j,[(a,{'new':1}),(b,{'new':2})],fault=crash)
    assert read(j)['state']=='PREPARED'
    assert recover(j) and read(a)=={'old':1} and read(b)=={'old':2}

def test_external_edit_not_overwritten_during_recovery(tmp_path):
    a,b,j=[tmp_path/n for n in ['account.json','latest.json','journal.json']]
    write(a,{'old':1});write(b,{'old':2})
    def crash(index):raise SystemExit(73)
    with pytest.raises(SystemExit):publish(j,[(a,{'new':1}),(b,{'new':2})],fault=crash)
    write(b,{'operator':'edit'})
    with pytest.raises(RuntimeError,match='CONCURRENT_EDIT'):recover(j)
    assert read(b)=={'operator':'edit'} and read(a)=={'new':1}

def test_update_failures_detected_with_valid_old_data(tmp_path):
    write(tmp_path/'latest.json',{'run':'unused','ended_at':'2026-10-30T10:00:00+00:00'})
    write(tmp_path/'last_failure.json',{'at':'2026-10-31T10:00:00+00:00','error':'network timeout'})
    at=datetime(2026,10,31,13,tzinfo=timezone.utc)
    issues=update_health(tmp_path,[],at)
    assert {r['reason'] for r in issues}=={'DAILY_UPDATE_FAILED','DAILY_UPDATE_HEARTBEAT_STALE'}
    write(tmp_path/'last_attempt.json',{'at':'2026-10-31T12:00:00+00:00','status':'ALREADY_COMPLETED'})
    assert update_health(tmp_path,[],at)==[]

def test_pending_publication_and_pointer_mismatch_alert(tmp_path):
    write(tmp_path/'latest.json',{'run':str(tmp_path/'new'),'ended_at':'2026-10-31T10:00:00+00:00'})
    write(tmp_path/'publication.json',{'state':'PREPARED'})
    issues=update_health(tmp_path,[{'id':'three_source_raw_inference','job':str(tmp_path/'old/job.json')}],datetime(2026,10,31,11,tzinfo=timezone.utc))
    assert {r['reason'] for r in issues}=={'PUBLICATION_POINTER_MISMATCH','PUBLICATION_RECOVERY_REQUIRED'}
