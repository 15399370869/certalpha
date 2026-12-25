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


@pytest.mark.parametrize("single",[False,True])
def test_state_bundle_original_account_and_identical_replay(tmp_path,monkeypatch,single):
    inputs=single_evidence(tmp_path) if single else evidence(tmp_path)
    states=build_states(**inputs);path=tmp_path/'states.json';save(path,states)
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


def single_evidence(tmp_path):
    """An actual one-provider capture, including the THS batch and its receipt."""
    args=evidence(tmp_path)
    root=args['fallback_path'].parent
    run=root/'fallback'
    (run/'akshare').rename(root/'akshare_not_in_attempt')
    report={'day':DAY,'run_path':str(run),'results':{'akshare':{'status':'FAILED'},'hithink':{'source':'hithink'}}}
    args['fallback_path'].write_text(json.dumps(report),encoding='utf-8')
    ths=run/'hithink'
    raw=json.loads((ths/'response.json').read_text(encoding='utf-8'))
    raw['endpoint']='HITHINK_MCP/get_a_share_prices_snapshot'
    (ths/'response.json').write_text(json.dumps(raw),encoding='utf-8')
    data=dict(timestamp=int(pd.Timestamp(STAMP).timestamp()*1000),item=raw['records'])
    save(ths/'page_0.json',dict(request={'thscodes':'000001.SZ,000002.SZ'},
         response={'structuredContent':dict(code=0,data=data)}))
    (ths/'success.json').unlink()
    seal(ths)
    return args


def test_hithink_only_qualified_replay_and_reference_binding(tmp_path):
    from certalpha.forward_state_evidence import select_fallback
    from certalpha.forward_mixed_inputs import bound_snapshot_precloses
    from certalpha.forward_reference_evidence import apply_references
    from scripts.assemble_forward_state_bundle import existing_bundle
    args=single_evidence(tmp_path)
    attempt=tmp_path/'archive/attempt_1/result.json'
    save(attempt,json.loads(args['fallback_path'].read_text(encoding='utf-8')))
    assert select_fallback(tmp_path/'archive',args['roster_path'])==(attempt,[])
    states=build_states(**args)
    assert states['source_mode']=='hithink_only' and states['execution_qualified'] is True
    assert states['ready']==2 and states['blocked']==0
    path=tmp_path/'new.json';save(path,states)
    assert verified_states(path)==states
    bindings={}
    quotes,paths=bound_snapshot_precloses(states,args['roster_path'],bindings)
    assert len(paths)==1 and paths[0] in bindings and set(quotes)=={'hithink'}
    current=[quotes['hithink']['000001']]
    row=dict(BAR,tradestatus='1',field_sources={})
    observed={DAY:dict(BAR,preclose=10.)}
    assert apply_references([row],observed,'dated',today=DAY,current_quotes=[8.])==([],[])
    added,conflicts=apply_references([row],observed,'dated',today=DAY,current_quotes=current)
    assert added and not conflicts and row['preclose']==10.
    blocked=assemble_state_bundle(None,path,tmp_path/'missing_prices')
    assert blocked['status']=='BLOCKED' and not (tmp_path/'missing_prices/bundle.json').exists()
    b=bundle(tmp_path,DAY,mutate=matching_panel)
    result=assemble_state_bundle(b,path,tmp_path/'assembled')
    stable=tmp_path/'inbox'/DAY/'bundle.json'
    stable.parent.mkdir(parents=True)
    stable.write_bytes(Path(result['bundle']).read_bytes())
    assert existing_bundle(tmp_path,DAY)['state_ready']==2
    # Removing a policy marker does not turn an old refused observation into a new admission.
    states.pop('source_policy')
    states['execution_qualified']=False
    old=tmp_path/'old.json';save(old,states)
    assert verified_states(old)['execution_qualified'] is False
    result=assemble_state_bundle(b,old,tmp_path/'old_assembled')
    assert result['status']=='BLOCKED'
    with pytest.raises(ValueError,match='single-source'):
        bound_snapshot_precloses(verified_states(old),args['roster_path'],{})
    states['execution_qualified']=True
    tampered=tmp_path/'tampered.json';save(tampered,states)
    with pytest.raises(ValueError,match='derivation changed'):
        verified_states(tampered)


@pytest.mark.parametrize('problem',['missing_ths','tampered_raw','omitted_hash','wrong_batch',
                                    'stale_page','duplicate_row','wrong_source','dropped_second_receipt'])
def test_single_snapshot_integrity_required(tmp_path,problem):
    from certalpha.forward_state_evidence import select_fallback
    args=single_evidence(tmp_path)
    root=args['fallback_path'].parent
    ths=root/'fallback'/'hithink'
    if problem=='missing_ths':
        (ths/'success.json').unlink()
    elif problem=='tampered_raw':
        (ths/'response.json').write_text('{}',encoding='utf-8')
    elif problem=='omitted_hash':
        receipt=ths/'success.json';body=json.loads(receipt.read_text(encoding='utf-8'))
        del body['files']['response.json']
        receipt.write_text(json.dumps(body),encoding='utf-8')
    elif problem=='dropped_second_receipt':
        report=json.loads(args['fallback_path'].read_text(encoding='utf-8'))
        report['results']['akshare']={'source':'akshare','captured':2}
        args['fallback_path'].write_text(json.dumps(report),encoding='utf-8')
    else:
        target=ths/('page_0.json' if problem in ('wrong_batch','stale_page') else 'normalized.json')
        body=json.loads(target.read_text(encoding='utf-8'))
        if problem=='wrong_batch':body['request']['thscodes']='000001.SZ,000003.SZ'
        if problem=='stale_page':body['response']['structuredContent']['data']['timestamp']-=86400000
        if problem=='duplicate_row':body['rows'].append(body['rows'][0])
        if problem=='wrong_source':body['source']='akshare'
        target.write_text(json.dumps(body),encoding='utf-8')
        (ths/'success.json').unlink();seal(ths)
    save(tmp_path/'archive/attempt_1/result.json',json.loads(args['fallback_path'].read_text(encoding='utf-8')))
    with pytest.raises((ValueError,FileNotFoundError)):build_states(**args)
    with pytest.raises(ValueError,match='no complete'):select_fallback(tmp_path/'archive',args['roster_path'])


def test_single_source_unknown_and_conflict_fail_closed(tmp_path):
    assert state(ak=None,ths={**QUOTE,'preclose':None})['status']=='BLOCKED'
    assert state(ak=None,ths={**QUOTE,'close':7})['status']=='BLOCKED'
    assert state(ak=None,st_member=True)['status']=='BLOCKED'
    assert state(ak=None,dated=[])['status']=='BLOCKED'
    args=single_evidence(tmp_path)
    dated=args['dated_report_path']
    doc=json.loads(dated.read_text(encoding='utf-8'));del doc['selected']['000001']
    dated.write_text(json.dumps(doc),encoding='utf-8')
    states=build_states(**args)
    assert states['blocked']==1 and states['execution_qualified'] is False
    path=tmp_path/'partial.json';save(path,states)
    assert assemble_state_bundle(None,path,tmp_path/'partial')['status']=='BLOCKED'


def test_conflicting_dual_receipt_cannot_be_downgraded(tmp_path):
    from certalpha.forward_state_evidence import select_fallback
    args=evidence(tmp_path/'dual')
    ak=args['fallback_path'].parent/'fallback/akshare'
    path=ak/'response.json';doc=json.loads(path.read_text(encoding='utf-8'))
    doc['records'][0]['昨收']=8
    path.write_text(json.dumps(doc,ensure_ascii=False),encoding='utf-8')
    (ak/'success.json').unlink();seal(ak)
    single=single_evidence(tmp_path/'one')
    archive=tmp_path/'archive'
    for i,x in enumerate([args,single]):
        save(archive/f'attempt_{i}/result.json',json.loads(x['fallback_path'].read_text(encoding='utf-8')))
    picked,_=select_fallback(archive,args['roster_path'])
    assert picked==archive/'attempt_0/result.json'
    assert build_states(**args)['blocked']==1


def synthetic_event():
    return dict(event_id='000001/cash',instrument='000001',record_date='2026-11-02',
                ex_date=DAY,cash_dividend_per_share=0.1,split_numerator=11,split_denominator=10,
                pay_date=DAY,share_available_date='2026-11-04',source_ref='synthetic-action')


def replace_actions(b,events,omit_coverage=False):
    doc=json.loads(b.read_bytes())
    actions=b.parent/doc['actions']['path']
    coverage=b.parent/doc['action_coverage']['path']
    cov=json.loads(coverage.read_bytes())
    actions.write_text(json.dumps(events),encoding='utf-8')
    cov['action_sha256']=doc['actions']['sha256']=sha(actions)
    if omit_coverage:cov['queried_codes'].pop()
    coverage.write_text(json.dumps(cov),encoding='utf-8')
    doc['action_coverage']['sha256']=sha(coverage)
    b.write_text(json.dumps(doc),encoding='utf-8')


@pytest.mark.parametrize('problem',['pay_date','share_available_date','record_date','source_ref',
                                    'invalid_date','duplicate','coverage','nonfinite'])
def test_rehashed_action_gaps_cannot_qualify_single_source(tmp_path,problem):
    path=tmp_path/'states.json';save(path,build_states(**single_evidence(tmp_path)))
    b=bundle(tmp_path,DAY,mutate=matching_panel)
    event=synthetic_event()
    if problem=='invalid_date':event['pay_date']='2026-02-30'
    elif problem=='nonfinite':event['cash_dividend_per_share']='NaN'
    elif problem in event:del event[problem]
    replace_actions(b,[event,event] if problem=='duplicate' else [event],problem=='coverage')
    with pytest.raises(ValueError,match='corporate-action'):
        assemble_state_bundle(b,path,tmp_path/'bad')
    assert not (tmp_path/'bad/bundle.json').exists()


def test_existing_bundle_rechecks_settlement_terms(tmp_path):
    from scripts.assemble_forward_state_bundle import existing_bundle
    path=tmp_path/'states.json';save(path,build_states(**single_evidence(tmp_path)))
    b=bundle(tmp_path,DAY,mutate=matching_panel)
    event=synthetic_event()
    replace_actions(b,[event])
    target=tmp_path/'inbox'/DAY
    result=assemble_state_bundle(b,path,target)
    assert existing_bundle(tmp_path,DAY)['bundle']==result['bundle']
    # Rehash a broken file and its coverage, preserving the valid state evidence.
    del event['share_available_date']
    replace_actions(target/'bundle.json',[event])
    with pytest.raises(ValueError,match='corporate-action'):
        existing_bundle(tmp_path,DAY)



@pytest.mark.parametrize('kind',['suspension','dated'])
def test_unbound_state_or_bar_not_accepted_even_with_valid_unrelated_receipt(tmp_path,kind):
    args=single_evidence(tmp_path)
    folder=(args['roster_path'].parent/'suspension' if kind=='suspension'
            else args['fallback_path'].parent/'dated/000001')
    save(folder/'unrelated.json',{'ok':True})
    path=folder/'success.json'
    receipt=json.loads(path.read_bytes())
    receipt.pop('data_sha256',None)
    receipt['files']={'unrelated.json':sha(folder/'unrelated.json')}
    path.write_text(json.dumps(receipt),encoding='utf-8')
    with pytest.raises(ValueError,match='unbound raw source'):
        build_states(**args)


@pytest.mark.parametrize('change',['close','is_st','roster','source'])
def test_existing_bundle_rejects_rehashed_snapshot_disagreement(tmp_path,change):
    from scripts.assemble_forward_state_bundle import existing_bundle
    state_path=tmp_path/'states.json'
    save(state_path,build_states(**single_evidence(tmp_path)))
    target=tmp_path/'inbox'/DAY
    b=bundle(tmp_path,DAY,mutate=matching_panel)
    path=Path(assemble_state_bundle(b,state_path,target)['bundle'])
    doc=json.loads(path.read_bytes())
    if change=='source':
        doc['source_files']=[r for r in doc['source_files'] if Path(r['path'])!=state_path]
    elif change=='roster':
        roster=Path(doc['roster']['path'])
        body=json.loads(roster.read_bytes())
        body[0]['name']='other'
        roster.write_text(json.dumps(body),encoding='utf-8')
        doc['roster']['sha256']=sha(roster)
    else:
        panel=Path(doc['panel']['path'])
        frame=pd.read_parquet(panel)
        frame.at[frame.index[-1],(change,'000001')]=10.25 if change=='close' else True
        frame.to_parquet(panel)
        doc['panel']['sha256']=sha(panel)
    path.write_text(json.dumps(doc),encoding='utf-8')
    with pytest.raises(ValueError,match='raw bar conflict|state field conflict|roster identity|state source missing'):
        existing_bundle(tmp_path,DAY)


@pytest.mark.parametrize('reuse',[False,True])
def test_seed_checks_readiness_even_when_price_bundle_exists(tmp_path,monkeypatch,reuse):
    import shutil
    from types import SimpleNamespace
    from scripts import assemble_forward_state_bundle as cli
    from certalpha import forward_fallback_readiness as readiness
    args=single_evidence(tmp_path)
    b=bundle(tmp_path,DAY,mutate=matching_panel)
    if reuse:
        state_path=tmp_path/'states.json'
        save(state_path,build_states(**args))
        assemble_state_bundle(b,state_path,tmp_path/'inbox'/DAY)
    else:
        daily=tmp_path/'daily_sources'/DAY
        shutil.copytree(args['roster_path'].parent,daily)
        roster=json.loads(args['roster_path'].read_bytes())['roster']
        items=[dict(ticker=r['code'],thscode=r['code']+'.SZ',exchange='SZ',name=r['name']) for r in roster]
        page={'structuredContent':{'code':0,'data':{'timestamp':int(pd.Timestamp(STAMP).timestamp()*1000),'item':items}}}
        save(daily/'st_hithink_catalog.json',dict(source='HITHINK_MCP/get_meta_tickers_list',day=DAY,observed_at=STAMP,pages=[page]))
        save(tmp_path/'fallback_sources'/DAY/'attempt_1'/'result.json',json.loads(args['fallback_path'].read_bytes()))
        save(tmp_path/'dated_sources'/DAY/'latest.json',json.loads(args['dated_report_path'].read_bytes()))
        save(tmp_path/'price_candidates'/DAY/'latest.json',{'bundle':str(b)})
    contract=dict(sha256='fixture',sessions=SESSIONS,first_signal_date=DAY,warmup_sessions=270)
    monkeypatch.setattr(cli,'checked_active',lambda *a:({},tmp_path,tmp_path,contract))
    monkeypatch.setattr(cli,'now',lambda:datetime.fromisoformat(STAMP))
    def inspect(states,data,campaign,out,**kwargs):
        assert states['execution_qualified'] and states['day']==DAY
        save(out/'summary.json',dict(day=DAY,fixture=True))
    def probe(cmd,**kwargs):
        assert cmd[1]=='-c' and 'validate_bundle' in cmd[2]
        return SimpleNamespace(returncode=0,stdout='fixture',stderr='')
    monkeypatch.setattr(readiness,'inspect_inputs',inspect)
    monkeypatch.setattr(cli,'subprocess',SimpleNamespace(run=probe))
    assert cli.run(SimpleNamespace(active=tmp_path/'synthetic',publish=False))==0
    latest=json.loads((tmp_path/'state_admissions'/DAY/'latest.json').read_bytes())
    assert latest['snapshot_qualified'] and latest['published'] is False
    assert json.loads(Path(latest['fallback_readiness']).read_bytes())==dict(day=DAY,fixture=True)