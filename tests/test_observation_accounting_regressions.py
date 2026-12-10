"""Regressions for the read-side status, session windows and saved-report comparisons."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

from certalpha import strategy_agent as agent
from certalpha.forward_daily_service import ledger_status
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/simulation_dashboard'))
from review import fact, finish, forward_review
from review_store import compare


def test_three_cumulative_ledgers_multiple_accounts_partial_and_sides(tmp_path):
    buy={'side':'BUY','qty':20,'order':'p','status':'PARTIAL'}
    sell={'side':'SELL','qty':10}
    with sqlite3.connect(tmp_path/'accounts.sqlite3') as db:
        for t in ('accounts','inputs'): db.execute(f'CREATE TABLE {t}(id TEXT)')
        for t in ('signals','settlements'): db.execute(f'CREATE TABLE {t}(day TEXT,account TEXT,body TEXT,PRIMARY KEY(day,account))')
        db.execute('CREATE TABLE audit(seq INTEGER,at TEXT,status TEXT,body TEXT)')
        for d,a,tr in [('01','a',[buy]),('02','a',[buy,sell]),('03','a',[buy,sell,buy]),('01','b',[buy])]:
            db.execute('INSERT INTO settlements VALUES(?,?,?)',(d,a,json.dumps({'journal':{'trades':tr}})))
        for d,a,status in [('01','a','INSUFFICIENT_SIGNALS'),('02','a','FACTOR_ERROR')]:
            db.execute('INSERT INTO signals VALUES(?,?,?)',(d,a,json.dumps({'status':status})))
    ledger=ledger_status(tmp_path)
    assert (ledger['buys'],ledger['sells'])==(3,1)
    assert (ledger['signals'],ledger['sealed_signals'],ledger['failed_signals'],ledger['first_sealed_day'])==(2,0,2,None)
    snap=dict(day='2026-11-11',running=False,campaign=str(tmp_path),contract_sha256='c',first_signal_date='2026-11-01',ledger=ledger)
    assert forward_review(snap)['state']=='NO_SEALED_SIGNAL'
    with sqlite3.connect(tmp_path/'accounts.sqlite3') as db:
        db.execute("INSERT INTO signals VALUES('03','b',?)",(json.dumps({'status':'SIGNAL_SEALED'}),))
    ledger=ledger_status(tmp_path)
    assert (ledger['signals'],ledger['sealed_signals'],ledger['failed_signals'],ledger['first_sealed_day'])==(3,1,2,'03')
    assert forward_review(dict(snap,ledger=dict(ledger,settlements=0)))['state']=='AWAITING_SETTLEMENT'


def strategy(panel, day, key):
    t=agent.bind_task(dict(stocks=['600000'],signal_date=day,as_of=day+'T16:30:00+08:00',horizon_sessions=5,strategies=[key]))
    return agent.assess(t,lambda:(panel,{'source':'test'}))


def price_frame():
    # BaoStock calendar includes the October closure; build independently via civil dates.
    dates=pd.bdate_range('2026-06-01','2026-11-20').difference(pd.to_datetime(
        ['2026-06-19','2026-09-25','2026-10-01','2026-10-02','2026-10-05','2026-10-06','2026-10-07']))
    return pd.DataFrame({('close','600000'):np.arange(len(dates))+10.,
        ('available_at','600000'):[d.date().isoformat()+'T16:00:00+08:00' for d in dates],
        ('is_suspended','600000'):False,('has_market_row','600000'):True},index=dates)


@pytest.mark.parametrize('key',list(agent.CATALOG))
def test_missing_day_with_extra_rows(key):
    frame=price_frame()
    assert strategy(frame,'2026-11-20',key)['status']=='observed'
    bad=strategy(frame.drop(pd.Timestamp('2026-11-18')),'2026-11-20',key)
    assert bad['status']=='data_insufficient' and '2026-11-18' in str(bad['observations'])
    assert '历史价格窗口完整' not in str(bad['observations'])


def test_closure_and_explicit_suspension():
    frame=price_frame()
    assert '休市' in str(strategy(frame,'2026-10-05','trend_ma20'))
    frame.at[pd.Timestamp('2026-11-19'),('is_suspended','600000')]=True
    hist=strategy(frame,'2026-11-20','trend_ma20')
    assert hist['status']=='data_insufficient' and '停牌' in str(hist['observations'])
    assert strategy(frame,'2026-11-19','trend_ma20')['observations'][0]['status']=='trade_blocked'


def report(day,pairs,market=''):
    import hashlib
    scope=dict(dataset='d',account='a',valuation_day=day,benchmark='b')
    evidence=[]
    if market:
        scope['attribution_inputs']={'market':hashlib.sha256(market.encode()).hexdigest()}
        evidence=[dict(id='attribution_input',csv_inputs={'market':market})]
    facts=[dict(fact(f'gain_{rank}',f'个股正贡献第{rank} · {code}',value,day,['journal']),unit='return') for rank,(code,value) in enumerate(pairs,1)]
    return finish(dict(kind='historical_replay',scope=scope,facts=facts,state_label='观察',evidence=evidence,model_commentary=None))


def test_stock_identity_and_ranks():
    old=report('2026-11-04',[('600001',.01),('600002',.005)])
    new=report('2026-11-05',[('600002',.02),('600003',.01)])
    rows=compare(old,new)['rows']
    b=next(r for r in rows if '600002' in r['事实'])
    assert b['变化']=='+1.50 个百分点' and '升' in b['排名变化']
    assert {r['排名变化'] for r in rows} >= {'新进','退出'}


def test_append_vs_revision():
    old='date,benchmark_return\n2026-11-04,0.01\n'
    new=old+'2026-11-05,0.02\n'
    a=report('2026-11-04',[],old)
    assert compare(a,report('2026-11-05',[],new))['compatible']
    revised=compare(a,report('2026-11-05',[],new.replace(',0.01',',0.03')))
    assert not revised['compatible'] and '2026-11-04' in revised['message']

def test_window_crosses_year_and_ignores_future_rows():
    from certalpha.strategy_calendar import expected_sessions
    first,proof = expected_sessions('2026-01-05',20)
    assert len(first)==20 and first[-2:]==['2025-12-31','2026-01-05']
    assert set(proof)=={'2025','2026'}
    df=price_frame()
    late='2026-11-21T16:00:00+08:00'
    df.at[pd.Timestamp('2026-11-17'),('available_at','600000')]=late
    assert strategy(df,'2026-11-20','trend_ma20')['status']=='data_insufficient'


def test_holiday_with_false_market_row_and_missing_per_stock():
    df=price_frame()
    df.loc[pd.Timestamp('2026-10-06')]=df.loc[pd.Timestamp('2026-10-08')]
    df=df.sort_index()
    assert '休市日出现行情记录' in str(strategy(df,'2026-10-12','trend_ma20'))
    df.at[pd.Timestamp('2026-10-06'),('has_market_row','600000')]=False
    assert strategy(df,'2026-10-12','trend_ma20')['status']=='observed'
    df.at[pd.Timestamp('2026-10-09'),('has_market_row','600000')]=False
    assert strategy(df,'2026-10-12','trend_ma20')['observations'][0]['missing_sessions']==['2026-10-09']


def test_calendar_tamper_and_missing_signal_date(tmp_path,monkeypatch):
    from certalpha import strategy_calendar as cal
    df=price_frame().drop(pd.to_datetime(['2026-11-17','2026-11-20']))
    obs=strategy(df,'2026-11-20','trend_ma20')['observations'][0]
    assert obs['missing_sessions']==['2026-11-17','2026-11-20']
    manifest=Path(cal.__file__).with_name('strategy_calendars')/'manifest.json'
    (tmp_path/'manifest.json').write_bytes(manifest.read_bytes())
    (tmp_path/'calendar_2026.json').write_bytes(b'{}')
    monkeypatch.setenv('CERTALPHA_AGENT_CALENDAR_MANIFEST',str(tmp_path/'manifest.json'))
    assert '指纹不一致' in str(strategy(price_frame(),'2026-11-20','trend_ma20'))


def test_benchmark_identity_and_missing_historical_evidence():
    old='date,benchmark_return\n2026-11-03,0.010\n2026-11-04,0.02\n'
    new='date,benchmark_return\n2026-11-05,-0.01\n2026-11-04,0.02\n2026-11-03,0.01\n'
    a,b=report('2026-11-04',[],old),report('2026-11-05',[],new)
    assert compare(a,b)['compatible']
    miss=report('2026-11-05',[],new.replace('2026-11-03,0.01\n',''))
    assert '2026-11-03' in compare(a,miss)['message']
    b['scope']['benchmark']='different';b.pop('report_sha256')
    assert not compare(a,finish(b))['compatible']
    a['evidence']=[];a.pop('report_sha256')
    assert not compare(finish(a),miss)['compatible']


def test_moved_security_between_gain_and_loss():
    a=report('2026-11-04',[('600001',.01)])
    b=report('2026-11-05',[('600001',-.01)])
    b['facts'][0].update(id='loss_1',label='个股负贡献第1 · 600001',instrument='600001')
    b.pop('report_sha256')
    row=compare(a,finish(b))['rows'][0]
    assert row['变化']=='-2.00 个百分点' and '正贡献榜第1 → 负贡献榜第1'==row['排名变化']

def test_archived_benchmark_compares_by_code_and_source_not_filename():
    csv='date,benchmark_return\n2026-11-04,0.01\n'
    a,b=report('2026-11-04',[],csv),report('2026-11-05',[],csv+'2026-11-05,0.02\n')
    for r,run in [(a,'yesterday'),(b,'today')]:
        r['scope']['benchmark_source']=dict(code='000300.SH',source='index feed',run=run,file=run+'.csv',
                                              previous_close_day='2026-11-03',csv_sha256=r['scope']['attribution_inputs']['market'])
        r.pop('report_sha256');finish(r)
    assert compare(a,b)['compatible']
    b['scope']['benchmark_source']['code']='000905.SH';b.pop('report_sha256');finish(b)
    assert not compare(a,b)['compatible']


def test_second_snapshot_adds_only_one_sale(tmp_path):
    with sqlite3.connect(tmp_path/'accounts.sqlite3') as db:
        db.executescript("""
            CREATE TABLE accounts(id); CREATE TABLE inputs(id);
            CREATE TABLE signals(day,account,body); CREATE TABLE settlements(day,account,body);
            CREATE TABLE audit(seq,at,status,body);
        """)
        fill={'date':'2026-11-02','side':'BUY','qty':100}
        sale={'date':'2026-11-03','side':'SELL','qty':100}
        for day,trades in [('2026-11-02',[fill]),('2026-11-03',[fill,sale])]:
            db.execute('INSERT INTO settlements VALUES(?,?,?)',(day,'A',json.dumps({'journal':{'trades':trades}})))
    counts=ledger_status(tmp_path)
    assert (counts['buys'],counts['sells'])==(1,1)
