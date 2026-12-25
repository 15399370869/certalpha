import importlib.util
from datetime import datetime,timezone
from pathlib import Path
import json
import pandas as pd
import pytest

spec=importlib.util.spec_from_file_location('fractional_collection',Path(__file__).resolve().parents[1]/'scripts/collect_fractional_forward.py')
collector=importlib.util.module_from_spec(spec);spec.loader.exec_module(collector)

@pytest.mark.parametrize('now,latest,expected',[
    ('2026-10-30T10:00:00+00:00','2026-10-30','BEFORE_REGISTERED_START'),
    ('2026-10-31T10:00:00+00:00','2026-10-30','CLOSED_OR_UNVERIFIED_SESSION'),
    ('2026-11-02T06:00:00+00:00','2026-11-02','WAITING_FOR_AFTER_CLOSE'),
    ('2026-11-02T10:00:00+00:00','2026-09-11','STALE_MARKET_DATA'),
    ('2026-11-02T10:00:00+00:00','2026-11-02','ELIGIBLE_FOR_INPUT_VALIDATION'),
    ('2027-01-04T10:00:00+00:00','2027-01-04','CLOSED_OR_UNVERIFIED_SESSION'),
])
def test_no_stale_weekend_or_prefreeze_signal(now,latest,expected):
    assert collector.eligibility(datetime.fromisoformat(now),latest,'2026-10-31',['2026-11-02'])==expected

def test_arrival_is_first_observation_and_new_bytes_get_new_version(tmp_path,monkeypatch):
    monkeypatch.setattr(collector,'OPS',tmp_path/'ops')
    p=tmp_path/'source.parquet';p.write_bytes(b'version1')
    a=collector.snapshot(p);b=collector.snapshot(p)
    assert a['first_observed_at_utc']==b['first_observed_at_utc']
    assert len(list((tmp_path/'ops/arrivals').glob('*.json')))==1
    p.write_bytes(b'version2');c=collector.snapshot(p)
    assert a['sha256']!=c['sha256']
    assert Path(a['snapshot']).read_bytes()==b'version1'
    receipt=json.loads(next((tmp_path/'ops/arrivals').glob('*.json')).read_text(encoding='utf8'))
    assert receipt['source_mtime_used_as_arrival'] is False

@pytest.mark.parametrize('last_value,expected',[(11.,.1),(float('nan'),None)])
def test_final_labels_use_verified_session_horizon_and_keep_missing(tmp_path,monkeypatch,last_value,expected):
    from certalpha.daily_sim_campaign import save_new,sha
    monkeypatch.setattr(collector,'OPS',tmp_path/'ops');monkeypatch.setattr(collector,'FORWARD',tmp_path/'forward')
    sessions=pd.bdate_range('2026-01-05',periods=6).strftime('%Y-%m-%d').tolist()
    panel=pd.DataFrame({('open','000001'):[10.]*6,('close','000001'):[11.]*6},index=pd.to_datetime(sessions))
    panel.iloc[-1,panel.columns.get_loc(('close','000001'))]=last_value
    source=tmp_path/'source.parquet';panel.to_parquet(source)
    c={'sha256':'contract','forward':{'label_horizon_sessions':5}}
    save_new(tmp_path/'forward/signals/2026-01-05.json',{'contract_sha256':'contract','signal_date':sessions[0],
        'source_snapshot':str(source),'source_sha256':sha(source),'recorded_at_utc':'2026-01-05T08:00:00+00:00',
        'scores':{'candidate':{'000001':1}}})
    assert collector.labels_after_window(panel,source,c,{'sessions':sessions})==1
    assert collector.labels_after_window(panel,source,c,{'sessions':sessions})==0
    row=json.loads(next((tmp_path/'forward/label_receipts').glob('*.json')).read_text(encoding='utf8'))
    assert row['interval_end_at'].startswith(sessions[5])
    assert row['label'] is None if expected is None else row['label']==pytest.approx(expected)
    assert row['value_status']==('missing' if expected is None else 'valid')
    assert row['backdated'] is False
