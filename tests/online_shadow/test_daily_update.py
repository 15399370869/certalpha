import hashlib,json,msvcrt
from pathlib import Path
import pytest
from scripts import three_source_daily_update as m

@pytest.fixture
def isolated(tmp_path,monkeypatch):
    seed=tmp_path/'seed';seed.mkdir();base=tmp_path/'runs';base.mkdir()
    calendar=tmp_path/'calendar.json';calendar.write_text(json.dumps({'sessions':['2026-06-01','2026-10-30','2026-12-31']}))
    (seed/'source_admission.json').write_text(json.dumps({'sessions':['2026-06-01'],'file_sha256':{str(calendar):hashlib.sha256(calendar.read_bytes()).hexdigest()}}))
    monkeypatch.setattr(m,'BASE',base);monkeypatch.setattr(m,'SEED',seed);monkeypatch.setattr(m,'CAL',calendar)
    return base

def test_concurrent_worker_returns_busy(isolated):
    path=isolated/'update.lock';path.write_bytes(b'1')
    with path.open('r+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:assert m.tick()=={'status':'BUSY'}
        finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)

def test_collection_failure_preserves_previous_publication(isolated,monkeypatch):
    pointer=isolated/'latest.json';previous={'session':'2026-06-01','run':'previous'};pointer.write_text(json.dumps(previous))
    class Failed:
        returncode=1;stdout='';stderr='injected source timeout'
    monkeypatch.setattr(m.subprocess,'run',lambda *a,**k:Failed())
    with pytest.raises(RuntimeError,match='akshare failed'):m.tick(refresh=True)
    assert json.loads(pointer.read_text())==previous
    assert (isolated/'alerts.jsonl').is_file()

def test_calendar_drift_blocks_before_fetch(isolated,monkeypatch):
    m.CAL.write_text('{}')
    monkeypatch.setattr(m.subprocess,'run',lambda *a,**k:pytest.fail('must not fetch'))
    with pytest.raises(ValueError,match='CALENDAR_CHANGED'):m.tick()
