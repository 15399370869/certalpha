import sqlite3
import pandas as pd
import pytest
from certalpha.paper_trading import PaperTrading
from test_portfolio_execution_layer import _panel

def account(tmp_path,monkeypatch):
    monkeypatch.setattr('certalpha.paper_trading.fingerprint',lambda:'frozen')
    _,p=_panel(85,5)
    s=PaperTrading(tmp_path/'paper.sqlite3')
    d=s.create({'name':'test','top_n':2,'factors':[{'expression':'rank(close)'}]},p.iloc[:80],[])
    return s,d['contract']['id'],p

def test_daily_append_idempotent_and_no_future_fills(tmp_path,monkeypatch):
    s,i,p=account(tmp_path,monkeypatch)
    assert s.advance(i,p.iloc[:81],[])['advanced']==1
    first=s.detail(i)['last']; assert first['journal']['trades']
    assert {t['date'] for t in first['journal']['trades']}=={str(p.index[80].date())}
    s.advance(i,p.iloc[:82],[])
    assert s.detail(i)['events'][1]==first
    assert s.advance(i,p.iloc[:82],[])['advanced']==0
    assert s.detail(i)['forward_days']==0  # all data was already historical

def test_future_current_close_cannot_change_prior_open_target(tmp_path,monkeypatch):
    s,i,p=account(tmp_path,monkeypatch)
    s.advance(i,p.iloc[:81],[])
    first=s.detail(i)['last']; assert first['mode']=='HISTORICAL_CATCHUP'
    assert len(s.detail(i)['events'])==2
    other=PaperTrading(tmp_path/'other.sqlite3')
    d=other.create({'top_n':2,'factors':[{'expression':'rank(close)'}]},p.iloc[:80],[])
    modified=p.iloc[:81].copy()
    for code in p['close'].columns:
        modified.loc[p.index[80],('close',code)]=modified.loc[p.index[80],('open',code)]
    other.advance(d['contract']['id'],modified,[])
    assert other.detail(d['contract']['id'])['last']['journal']['trades']==first['journal']['trades']

def test_revision_is_rejected_without_overwrite(tmp_path,monkeypatch):
    s,i,p=account(tmp_path,monkeypatch); bad=p.copy(); bad.loc[p.index[10],('close','000001')]=999
    with pytest.raises(AssertionError): s.advance(i,bad.iloc[:81],[])
    assert len(s.detail(i)['events'])==1

def test_drift_is_rejected(tmp_path,monkeypatch):
    s,i,p=account(tmp_path,monkeypatch)
    monkeypatch.setattr('certalpha.paper_trading.fingerprint',lambda:'changed')
    with pytest.raises(ValueError,match='代码'): s.advance(i,p.iloc[:81],[])

def test_sql_contract_and_events_immutable(tmp_path,monkeypatch):
    s,i,p=account(tmp_path,monkeypatch)
    with pytest.raises(sqlite3.IntegrityError),s.db() as db: db.execute('DELETE FROM events WHERE account=?',(i,))
    with pytest.raises(sqlite3.IntegrityError),s.db() as db: db.execute("UPDATE accounts SET contract='{}' WHERE id=?",(i,))

def test_hash_tampering_detected(tmp_path,monkeypatch):
    s,i,p=account(tmp_path,monkeypatch)
    with s.db() as db:
        db.execute('DROP TRIGGER no_event_update'); db.execute("UPDATE events SET body=replace(body,'INITIALIZED','TAMPERED') WHERE account=?",(i,))
    with pytest.raises(ValueError,match='哈希'): s.detail(i)

def test_missing_data_atomic_rollback(tmp_path,monkeypatch):
    s,i,p=account(tmp_path,monkeypatch)
    bad=p.iloc[:82].drop(index=p.index[20])
    with pytest.raises(ValueError,match='日期缺失'): s.advance(i,bad,[])
    assert len(s.detail(i)['events'])==1

def test_true_daily_clock_and_batch_catchup(tmp_path,monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    _,p=_panel(85,5)
    monkeypatch.setattr('certalpha.paper_trading.fingerprint',lambda:'fixed')
    monkeypatch.setattr('certalpha.paper_trading.now',lambda:datetime.combine(p.index[79].date(),datetime.min.time(),ZoneInfo('Asia/Shanghai')).replace(hour=19))
    s=PaperTrading(tmp_path/'clock.sqlite3'); d=s.create({'top_n':2,'factors':[{'expression':'rank(close)'}]},p.iloc[:80],[])
    monkeypatch.setattr('certalpha.paper_trading.now',lambda:datetime.combine(p.index[84].date(),datetime.min.time(),ZoneInfo('Asia/Shanghai')).replace(hour=19))
    s.advance(d['contract']['id'],p,[])
    result=s.detail(d['contract']['id'])
    assert result['forward_days']==1
    assert sum(e['mode']=='HISTORICAL_CATCHUP' for e in result['events'])==4
