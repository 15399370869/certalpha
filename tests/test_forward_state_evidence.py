"""Synthetic fixtures test admission semantics; they are not market evidence."""
from datetime import datetime
import json
from pathlib import Path

import pandas as pd
import pytest

from certalpha.forward_financial_snapshots import save,sha
from certalpha.forward_state_evidence import derive_state,build_states,verified_states
from certalpha.forward_state_bundle import assemble_state_bundle
from certalpha import factor_forward_accounts as accounts
from test_factor_forward_accounts import bundle

DAY='2026-11-03'
STAMP=DAY+'T08:30:00+00:00'
SESSIONS=['2026-11-02',DAY,'2026-11-04']
BAR=dict(date=DAY,open=10.,high=10.5,low=9.5,close=10.,volume=20000.,amount=200000.)
STOCK=dict(code='000001',name='示例',exchange='SZ',listed_date='1991-04-03',roster_asof=DAY,source='sz',scope='CURRENT_SHSZ_A_EXCLUDING_DELISTING')
QUOTE=dict(**{k:v for k,v in BAR.items() if k!='date'},preclose=10.,name='示例')


def state(**overrides):
    args=dict(ak=QUOTE,ths=QUOTE,dated=[BAR],events=[],st_member=False,sessions=SESSIONS)
    args.update(overrides)
    return derive_state(STOCK,DAY,**args)


def test_absent_suspension_is_not_positive_trading_evidence():
    row=state(dated=[])
    assert row['is_suspended'] is None and row['status']=='BLOCKED'


def event(kind):return {'停牌时间':DAY,'停牌截止时间':None,'停牌期限':kind}


def test_all_day_halt_has_known_state_without_fake_quotes():
    row=state(dated=[],events=[event('停牌一天')],ak={},ths={})
    assert row['status']=='STATE_READY' and row['is_suspended']
    assert not row['has_market_row'] and row['limit_basis']=='NOT_APPLICABLE_FULL_DAY_SUSPENSION'
    assert row['limit_up'] is None


def test_intraday_event_does_not_erase_real_trading():
    row=state(events=[event('盘中停牌')])
    assert row['status']=='STATE_READY' and not row['is_suspended']
    assert row['intraday_suspension']


def test_expected_resumption_requires_confirmed_trading_after_finished_halt():
    finished={'停牌时间':'2026-11-02','停牌截止时间':'2026-11-02',
              '停牌期限':'停牌一天','预计复牌时间':DAY}
    row=state(events=[finished])
    assert row['status']=='STATE_READY' and row['state_kind']=='DATED_TRADING'
    assert state(events=[finished],dated=[])['status']=='BLOCKED'
    assert state(events=[{**finished,'预计复牌时间':'2026-11-04'}])['status']=='BLOCKED'


@pytest.mark.parametrize('overrides,reason',[
    ({'events':[event('连续停牌')]},'FULL_DAY_SUSPENSION_BUT_DATED_TRADES'),
    ({'st_member':True},'ST_SOURCE_CONFLICT'),
    ({'ak':{**QUOTE,'close':12}},'SNAPSHOT_CONFLICT:close'),
    ({'dated':[{**BAR,'close':10.1}]},'DATED_BAR_CONFLICT:close'),
    ({'dated':[BAR,BAR]},'DUPLICATE_DATED_BAR'),
    ({'events':[event('未知状态')]},'UNSUPPORTED_OR_DUPLICATE_SUSPENSION_EVENT'),
    ({'events':[{**event('连续停牌'),'停牌截止时间':'unknown'}]},'SUSPENSION_EVENT_DATE_CONFLICT'),
    ({'ths':{**QUOTE,'preclose':None}},'UNKNOWN_LIMIT_REFERENCE_OR_REGIME'),
])
def test_conflicts_cannot_pass(overrides,reason):
    row=state(**overrides)
    assert row['status']=='BLOCKED' and reason in row['problems']


def source(folder,body):
    save(folder/'data.json',body)
    save(folder/'success.json',{'data_sha256':sha(folder/'data.json')})


def seal(folder):
    save(folder/'success.json',{'day':DAY,'roster_sha256':sha(folder.parents[1]/'daily/current_roster.json'),
        'files':{p.name:sha(p) for p in folder.iterdir() if p.is_file()}})


def evidence(tmp_path):
    root=tmp_path/'evidence';daily=root/'daily';run=root/'fallback'
    stocks=[STOCK,{**STOCK,'code':'000002'}]
    for name in ('sh_main','sh_star','sz'):
        cols=['A股代码','A股简称','A股上市日期'] if name=='sz' else ['证券代码','证券简称','上市日期']
        rows=[[r['code'],r['name'],r['listed_date']] for r in stocks] if name=='sz' else []
        source(daily/name,dict(retrieved_at=STAMP,table=dict(columns=cols,data=rows)))
    save(daily/'current_roster.json',dict(day=DAY,roster=stocks,sources={n:sha(daily/n/'data.json') for n in ('sh_main','sh_star','sz')}))
    for name in ('st','suspension','limit_up','limit_down'):
        source(daily/name,dict(retrieved_at=STAMP,parameters=dict(date=DAY.replace('-','')),table=dict(columns=['代码'],data=[])))
    rawak=[{'代码':r['code'],'名称':r['name'],'今开':10,'最高':10.5,'最低':9.5,'最新价':10,'昨收':10,'成交量':200,'成交额':200000} for r in stocks]
    rawths=[{'ticker':r['code'],'thscode':r['code']+'.SZ','open_price':10,'high_price':10.5,'low_price':9.5,'last_price':10,'prev_price':10,'volume':20000,'turnover':200000} for r in stocks]
    for name,raw in [('akshare',rawak),('hithink',rawths)]:
        folder=run/name
        save(folder/'response.json',{'records':raw})
        save(folder/'normalized.json',{'observed_at_utc':STAMP,'rows':[{'code':r['code']} for r in stocks]})
        if name=='akshare':save(folder/'wire_1.body',{'data':{'diff':[{'f12':r['code'],'f13':0} for r in stocks]}})
        else:save(folder/'catalog_0.json',{'structuredContent':{'code':0,'data':{'item':[{'ticker':r['code'],'exchange':'SZ','thscode':r['code']+'.SZ'} for r in stocks]}}})
        seal(folder)
    save(root/'fallback.json',{'day':DAY,'run_path':str(run)})
    selected={}
    for stock in stocks:
        code=stock['code'];folder=root/'dated'/code;symbol=code+'.SZ'
        start=int(pd.Timestamp('2026-09-04',tz='Asia/Shanghai').timestamp()*1000)
        end=int((pd.Timestamp(DAY,tz='Asia/Shanghai')+pd.Timedelta(hours=23,minutes=59,seconds=59)).timestamp()*1000)
        item=dict(date_ms=int(pd.Timestamp(DAY,tz='Asia/Shanghai').timestamp()*1000),open_price=10,high_price=10.5,low_price=9.5,close_price=10,volume=20000,turnover=200000)
        save(folder/'response.json',dict(request=dict(thscode=symbol,adjust='none',interval='1d',start=start,end=end),observed_at_utc=STAMP,
            response={'structuredContent':{'code':0,'data':dict(thscode=symbol,adjust='none',interval='1d',item=[item])}}))
        save(folder/'success.json',dict(day=DAY,thscode=symbol,files={'response.json':sha(folder/'response.json')}))
        selected[code]=str(folder)
    save(root/'dated.json',dict(day=DAY,start='2026-09-04',roster_sha256=sha(daily/'current_roster.json'),selected=selected))
    return dict(roster_path=daily/'current_roster.json',fallback_path=root/'fallback.json',dated_report_path=root/'dated.json',sessions=SESSIONS)


def test_raw_replay_and_state_tampering(tmp_path):
    inputs=evidence(tmp_path);states=build_states(**inputs)
    assert states['ready']==2 and states['blocked']==0
    path=tmp_path/'states.json';save(path,states)
    assert verified_states(path)==states
    states['rows'][0]['is_suspended']=True;path.write_text(json.dumps(states),encoding='utf-8')
    with pytest.raises(ValueError,match='derivation changed'):verified_states(path)


def test_primary_catalog_checked_without_ak_risk_board(tmp_path):
    from certalpha.st_sources import auxiliary_board, current_members
    args=evidence(tmp_path)
    folder=args['roster_path'].parent
    (folder/'st'/'success.json').unlink()
    roster=json.loads(args['roster_path'].read_text(encoding='utf8'))['roster']
    items=[dict(ticker=r['code'],thscode=r['code']+'.SZ',exchange='SZ',name=r['name']) for r in roster]
    page=dict(structuredContent=dict(code=0,data=dict(timestamp=int(pd.Timestamp(STAMP).timestamp()*1000),item=items)))
    doc=dict(source='HITHINK_MCP/get_meta_tickers_list',day=DAY,observed_at=STAMP,pages=[page])
    path=folder/'st_hithink_catalog.json';save(path,doc)
    states=build_states(**args,st_catalog_path=path)
    assert states['ready']==2 and states['replay']['st_catalog_path']==str(path)
    sealed=tmp_path/'sealed.json';save(sealed,states)
    assert verified_states(sealed)==states
    assert auxiliary_board(folder/'st',roster,DAY,set())['status']=='UNAVAILABLE'
    items[0]['name']='*ST示例'
    with pytest.raises(ValueError,match='ST_SOURCE_CONFLICT'):current_members(doc,roster,DAY)
    items.pop(0)
    with pytest.raises(ValueError,match='coverage mismatch'):current_members(doc,roster,DAY)


def test_baostock_missing_is_unknown_and_wrong_code_is_rejected():
    from certalpha.st_sources import historical_entries
    rows=[dict(code='sz.000001',date=DAY,isST='1',tradestatus='1')]
    assert list(historical_entries(rows,'sz.000001',[DAY,'2026-11-04']))==[(DAY,True,False),('2026-11-04',None,None)]
    with pytest.raises(ValueError,match='identity'):list(historical_entries(rows,'sh.000001',[DAY]))


@pytest.mark.parametrize('mutation',['wrong_exchange','wrong_date','changed_bytes'])
def test_raw_identity_dates_and_hashes_are_required(tmp_path,mutation):
    inputs=evidence(tmp_path);path=tmp_path/'evidence/dated/000001/response.json'
    body=json.loads(path.read_text(encoding='utf-8'))
    if mutation=='wrong_exchange':body['response']['structuredContent']['data']['thscode']='000001.SH'
    else:body['observed_at_utc']='2026-11-02T08:30:00+00:00'
    path.write_text(json.dumps(body),encoding='utf-8')
    if mutation!='changed_bytes':
        receipt=json.loads(path.with_name('success.json').read_text());receipt['files']['response.json']=sha(path);path.with_name('success.json').write_text(json.dumps(receipt),encoding='utf-8')
    with pytest.raises(ValueError):build_states(**inputs)


def test_state_bundle_original_account_and_identical_replay(tmp_path,monkeypatch):
    inputs=evidence(tmp_path);states=build_states(**inputs);path=tmp_path/'states.json';save(path,states)
    b=bundle(tmp_path,DAY,mutate=matching_panel)
    result=assemble_state_bundle(b,path,tmp_path/'assembled')
    assert result['status']=='STATE_BOUND_BUNDLE_READY_FOR_FROZEN_VALIDATION'
    monkeypatch.setattr(accounts,'clock',lambda:datetime.fromisoformat('2026-11-02T08:00:00+00:00'))
    save(tmp_path/'manifest.json',{'features':[{'feature_id':'test','library':'qlib','expression':'$close'}],
        'feature_contract':{'feature_ids':['test']}})
    save(tmp_path/'calendar.json',{'sessions':SESSIONS})
    campaign=tmp_path/'account';accounts.register(campaign,tmp_path/'manifest.json',tmp_path/'calendar.json',top_n=2)
    monkeypatch.setattr(accounts,'clock',lambda:datetime.fromisoformat(STAMP))
    panel,_,_=accounts.validate_bundle(result['bundle'],accounts.verified(campaign))
    assert len(panel)==270
    assert accounts.capture(campaign,result['bundle'])['accounts']==1
    assert accounts.capture(campaign,result['bundle'])['status']=='IDENTICAL_REPLAY'
    with accounts.connection(campaign) as db:
        assert db.execute('SELECT COUNT(*) FROM inputs').fetchone()[0]==1
        assert db.execute('SELECT COUNT(*) FROM signals').fetchone()[0]==1


def matching_panel(panel):
    panel=panel.loc[:,panel.columns.get_level_values(1).isin(['000001','000002'])].copy()
    for code in ['000001','000002']:
        for field,value in {**QUOTE,'adjustment_factor':1}.items():
            if field not in ('name','preclose'):panel.loc[panel.index[-1],(field,code)]=value
    return panel


def test_known_states_cannot_certify_a_different_price_panel(tmp_path):
    path=tmp_path/'states.json';save(path,build_states(**evidence(tmp_path)))
    b=bundle(tmp_path,DAY,mutate=lambda p:p.loc[:,p.columns.get_level_values(1).isin(['000001','000002'])])
    with pytest.raises(ValueError,match='raw bar conflict'):assemble_state_bundle(b,path,tmp_path/'assembled')


def test_published_bundle_replay_preserves_original_path(tmp_path):
    from scripts.assemble_forward_state_bundle import existing_bundle
    path=tmp_path/'states.json';save(path,build_states(**evidence(tmp_path)))
    b=bundle(tmp_path,DAY,mutate=matching_panel)
    result=assemble_state_bundle(b,path,tmp_path/'assembled')
    stable=tmp_path/'campaign/inbox'/DAY/'bundle.json';stable.parent.mkdir(parents=True)
    stable.write_bytes(Path(result['bundle']).read_bytes())
    for _ in range(2):assert existing_bundle(tmp_path/'campaign',DAY)['bundle']==str(stable)


def test_missing_history_bundle_blocks_known_states(tmp_path):
    path=tmp_path/'states.json';save(path,build_states(**evidence(tmp_path)))
    result=assemble_state_bundle(None,path,tmp_path/'assembled')
    assert result['state_ready']==2 and result['status']=='BLOCKED'
    assert result['frozen_validation']=='NOT_RUN_NO_COMPLETE_INPUT'
    assert not (tmp_path/'assembled/bundle.json').exists()


def test_failed_retry_does_not_hide_verified_same_day_snapshot(tmp_path):
    from certalpha.forward_state_evidence import select_fallback
    inputs=evidence(tmp_path);archive=tmp_path/'archive'
    good=archive/'attempt_1/result.json';save(good,json.loads(inputs['fallback_path'].read_text(encoding='utf-8')))
    save(archive/'attempt_2/result.json',{'day':DAY,'run_path':str(tmp_path/'failed')})
    chosen,rejected=select_fallback(archive,inputs['roster_path'])
    assert chosen==good and len(rejected)==1


def test_dropping_a_security_cannot_create_false_full_coverage(tmp_path):
    inputs=evidence(tmp_path);path=inputs['roster_path'];body=json.loads(path.read_text(encoding='utf-8'))
    body['roster'].pop();path.write_text(json.dumps(body),encoding='utf-8')
    with pytest.raises(ValueError,match='complete exchange-defined'):build_states(**inputs)


def test_process_success_without_exact_ledger_rows_is_not_capture(tmp_path):
    import sqlite3
    from scripts.assemble_forward_state_bundle import capture_recorded
    path=tmp_path/'bundle.json';save(path,{'fixture':'SYNTHETIC_ONLY'})
    with sqlite3.connect(tmp_path/'accounts.sqlite3') as db:
        db.execute('CREATE TABLE inputs(day TEXT,receipt TEXT)')
        db.execute('CREATE TABLE signals(day TEXT)')
        db.execute('INSERT INTO inputs VALUES(?,?)',(DAY,json.dumps({'bundle_sha256':sha(path)})))
    assert not capture_recorded(tmp_path,DAY,path,2)
    with sqlite3.connect(tmp_path/'accounts.sqlite3') as db:
        db.executemany('INSERT INTO signals VALUES(?)',[(DAY,),(DAY,)])
    assert capture_recorded(tmp_path,DAY,path,2)
    path.write_text('{}')
    assert not capture_recorded(tmp_path,DAY,path,2)
