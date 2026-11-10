from datetime import datetime,timezone
from zoneinfo import ZoneInfo
import json
import pytest
from certalpha.forward_signal_timing import deadline,market_day,seal_allowed,collection_allowed
from certalpha.forward_daily_service import session_state
from certalpha import factor_forward_accounts as f
from test_factor_forward_accounts import bundle


def contract():
    return {'sessions':['2026-11-06','2026-11-09','2026-11-10','2026-11-11'],
            'first_signal_date':'2026-11-09','signal_seal_policy':{'kind':'next_session_preauction'}}


def test_next_session_deadline_midnight_and_exact_cutoff():
    c=contract();stamp=datetime.fromisoformat('2026-11-10T08:59:00+08:00')
    assert market_day(c,stamp)=='2026-11-09'
    assert session_state(c,stamp)=='READY'
    assert seal_allowed(c,'2026-11-09',stamp)
    assert not seal_allowed(c,'2026-11-09',datetime.fromisoformat('2026-11-10T09:15:00+08:00'))
    assert deadline(c,'2026-11-06').isoformat()=='2026-11-09T09:15:00+08:00'
    legacy={k:v for k,v in c.items() if k!='signal_seal_policy'}
    assert not seal_allowed(legacy,'2026-11-09',stamp)
    assert collection_allowed('2026-11-09',stamp,c)
    assert not collection_allowed('2026-11-09',stamp,legacy)
    assert not collection_allowed('2026-11-09',datetime.fromisoformat('2026-11-10T09:15:00+08:00'),c)
    with pytest.raises(ValueError,match='timezone'):
        collection_allowed('2026-11-09',datetime(2026,11,9,16),c)


def test_real_capture_records_actual_next_day_time_and_settlement_accepts_it(tmp_path,monkeypatch):
    stamp=[datetime.fromisoformat('2026-11-10T00:10:00+08:00')]
    monkeypatch.setattr(f,'clock',lambda:stamp[0].astimezone(timezone.utc))
    m=tmp_path/'manifest.json';m.write_text(json.dumps({'features':[{'feature_id':'f','expression':'rank(close)'}],
        'feature_contract':{'feature_ids':['f']}}))
    cal=tmp_path/'calendar.json';cal.write_text(json.dumps({'sessions':contract()['sessions']}))
    root=tmp_path/'account'
    c=f.register(root,m,cal,top_n=2,first_signal_date='2026-11-09',history_window_sessions=90,seal_next_session=True)
    assert c['first_signal_date']=='2026-11-09'
    f.capture(root,bundle(tmp_path,'2026-11-09',90))
    with f.connection(root) as db:
        s=json.loads(db.execute('SELECT body FROM signals').fetchone()[0])
        assert s['day']=='2026-11-09'
        assert datetime.fromisoformat(s['sealed_at_utc']).astimezone(ZoneInfo('Asia/Shanghai')).date().isoformat()=='2026-11-10'
    stamp[0]=datetime.fromisoformat('2026-11-10T16:00:00+08:00')
    f.capture(root,bundle(tmp_path,'2026-11-10',91))
    assert f.settle(root)['status']=='SETTLED'
    stamp[0]=datetime.fromisoformat('2026-11-10T09:15:00+08:00')
    with pytest.raises(ValueError,match='current-session'):
        f.validate_bundle(tmp_path/'2026-11-09/bundle.json',c)
