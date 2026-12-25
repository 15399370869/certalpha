import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from certalpha.forward_mcp_priority import action_observation,merge_bars
from certalpha.forward_mixed_inputs import csmar_action
from certalpha.forward_financial_snapshots import save,sha


def response(items,**overrides):
    return {'structuredContent':{'code':0,'data':{'thscode':'000001.SZ','ticker':'000001','item':items,**overrides}}}


def item(**overrides):
    return dict(ticker='000001',ex_date_ms=int(pd.Timestamp('2026-09-24',tz='Asia/Shanghai').timestamp()*1000),dividend_per_share=.249,per_share_bonus=0,**overrides)


def test_empty_response_is_not_zero_events():
    for r in [response([]),{'structuredContent':{'code':3002,'message':'No adjustment events','data':None}}]:
        out=action_observation(r,'000001.SZ','2025-09-17','2026-11-03')
        assert out['status']=='EMPTY_NOT_COVERAGE_PROOF' and out['needs_complement']


def test_action_fields_do_not_invent_payment_dates():
    out=action_observation(response([item()]),'000001.SZ','2025-09-17','2026-11-03')
    e=out['events'][0]
    assert e['cash_dividend_per_share']==.249
    assert e['record_date'] is e['pay_date'] is e['share_available_date'] is None


@pytest.mark.parametrize('mutation',['exchange','future','duplicate','business_failure'])
def test_action_identity_date_duplicates_and_errors_fail(mutation):
    r=response([item()])
    if mutation=='exchange':r['structuredContent']['data']['thscode']='000001.SH'
    if mutation=='future':r['structuredContent']['data']['item'][0]['ex_date_ms']=int(pd.Timestamp('2026-11-04',tz='Asia/Shanghai').timestamp()*1000)
    if mutation=='duplicate':r['structuredContent']['data']['item']*=2
    if mutation=='business_failure':r['structuredContent']['code']=4001
    with pytest.raises(ValueError):action_observation(r,'000001.SZ','2025-09-17','2026-11-03')


def test_mcp_priority_and_field_provenance():
    mcp=[dict(date='2026-11-03',instrument='000001',close=10.,volume=100,source_ref='mcp')]
    primary=[dict(date='2026-11-03',instrument='000001',close=10.,volume=100,preclose=9.,source_ref='primary')]
    rows,fills,conflicts=merge_bars(mcp,primary,'000001')
    assert not conflicts
    assert rows[0]['field_sources']['close']=='mcp'
    assert rows[0]['field_sources']['preclose']=='primary'
    assert fills==[dict(code='000001',day='2026-11-03',field='preclose')]
    primary[0]['close']=11
    rows,_,conflicts=merge_bars(mcp,primary,'000001')
    assert rows[0]['close']==10 and conflicts[0]['field']=='close'


def test_volume_adjudication_replaces_only_the_bound_historical_disagreement():
    from certalpha.forward_history_evidence import adjudicate_volume

    date='2026-05-11'
    row=dict(date=date,volume=104,field_sources={'volume':'mcp'})
    volume=dict(day=date,field='volume',preferred=104,complement=100)
    price=dict(day=date,field='close',preferred=12,complement=11)
    verified={date:dict(mcp=104,confirmed=100,baostock_source='baostock',csmar_sources=['csmar'])}
    resolved, remaining=adjudicate_volume([row],[volume,price],verified)
    assert row['volume']==100 and row['field_sources']['volume']=='baostock'
    assert resolved[0]['previous_source']=='mcp' and remaining==[price]

    row=dict(date=date,volume=104,field_sources={'volume':'mcp'})
    changed={**volume,'complement':98}
    assert adjudicate_volume([row],[changed],verified)==([], [changed])
    assert row['volume']==104


def test_historical_volume_tolerance_accepts_exact_boundary_and_preserves_other_conflicts():
    from decimal import Decimal
    from certalpha.forward_history_evidence import accept_volume_tolerance

    dates=['2026-05-11','2026-05-12','2026-05-13','2026-11-04']
    preferred=[103,104,0,103]
    rows=[dict(date=d,volume=v,tradestatus='1',field_sources={'volume':'mcp'}) for d,v in zip(dates,preferred)]
    conflicts=[dict(code='000001',day=d,field='volume',preferred=v,complement=100) for d,v in zip(dates,preferred)]
    price=dict(day=dates[0],field='close',preferred=103,complement=100)
    anchor=pd.DataFrame({'Dnshrtrd':[100]},index=dates[:1])
    accepted,remaining=accept_volume_tolerance(rows,[*conflicts,price],anchor,before=dates[-1],
        limit=Decimal('.03'),primary_source='baostock',anchor_sources=['csmar'])
    assert [r['day'] for r in accepted]==dates[:1]
    assert accepted[0]['relative_error']==.03 and rows[0]['volume']==100
    assert remaining==[*conflicts[1:],price]


def test_reference_requires_dated_price_match_and_both_same_day_quotes(tmp_path):
    from certalpha.forward_reference_evidence import apply_references,dated_reference_rows

    day='2026-11-04'; path=tmp_path/'source.json'
    save(path,{'rc':0,'data':{'code':'000001','market':0,
        'klines':['2026-11-04,11.75,11.74,11.86,11.68,1437906,1689183957.41,1.53,-0.25,-0.03,0.74']}})
    receipt=dict(code='000001',exchange='SZ',response_path=str(path),sha256=sha(path),
                 params=dict(secid='0.000001',klt=101,fqt=0,beg='20260901',end='20261104'))
    observed, source=dated_reference_rows(receipt,'000001','SZ',day)
    assert observed[day]['preclose']==11.77
    row=dict(date=day,open=11.75,close=11.74,high=11.86,low=11.68,
             volume=143790638,amount=1689183957.41,tradestatus='1',field_sources={})
    assert apply_references([row],observed,source,today=day,current_quotes=[11.77,12])==([],[])
    assert 'preclose' not in row
    added, conflicts=apply_references([row],observed,source,today=day,current_quotes=[11.77,11.77])
    assert added and not conflicts and row['preclose']==11.77
    row['close']=12.
    del row['preclose']
    assert apply_references([row],observed,source,today=day,current_quotes=[11.77,11.77])==([],[])


def test_batched_reference_uses_explicit_preclose_for_named_gap_only(tmp_path):
    from certalpha.forward_reference_evidence import load_batched_preclose

    day='2026-11-04'; historical='2026-10-22'; roster=[dict(code='000528',exchange='SZ')]
    rp=tmp_path/'roster.json';save(rp,dict(day=day,roster=roster))
    plan=tmp_path/'plan.json';save(plan,dict(day=day,start='2025-09-18',roster_sha256=sha(rp),jobs=[
        dict(code='000528',kind='bars',reasons=['Missing dated reference prices: '+historical])]))
    raw=tmp_path/'history.csv'
    raw.write_text('symbol,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount\n'
                   '000528.SZ,20261022,7.9,8.02,7.86,7.96,7.79,.17,2.1823,470792.17,374851.18638\n',encoding='utf-8')
    report=tmp_path/'report.json';save(report,dict(day=day,roster_sha256=sha(rp),schema='forward-dated-reference-csv/v1',
        plan_path=str(plan),plan_sha256=sha(plan),sources={historical:dict(path=str(raw),sha256=sha(raw),rows=1,
        url='https://money-tree.eyunzhu.com/daily_kline/date/20261022.csv')}))
    found,_=load_batched_preclose(report,day,rp,roster)
    fields,_=found['000528'][historical]
    assert fields['preclose']==7.79 and fields['volume']==47079217 and fields['amount']==374851186.38
    raw.write_text(raw.read_text(encoding='utf-8').replace('7.79','7.84'),encoding='utf-8')
    with pytest.raises(ValueError,match='raw response changed'):
        load_batched_preclose(report,day,rp,roster)


def test_archived_halt_mark_requires_separate_same_date_halt_evidence(tmp_path):
    from certalpha.forward_reference_evidence import archived_halt_marks

    path=tmp_path/'bars.json';day='2026-11-03'
    fields=['date','code','tradestatus','isST','open','high','low','close','preclose','volume','amount']
    save(path,dict(error_code='0',fields=fields,rows=[[day,'sz.000001','0','0',9,9,9,9,9,'','']]))
    archive=(path,{}); bound={str(path.resolve()):sha(path)}
    assert archived_halt_marks(archive,bound,'000001','SZ',{},'2026-11-04')==([],None)
    marks,_=archived_halt_marks(archive,bound,'000001','SZ',{day:['halt']},'2026-11-04')
    assert marks[0]['close']==9 and marks[0]['volume']==marks[0]['amount']==0
    assert archived_halt_marks(archive,bound,'000001','SZ',{day:['halt']},day)[0]==[]


def test_csmar_cash_only_zero_requires_explicit_mcp_and_description():
    row=dict(Btperdiv=.249,Perspt=None,Pertran=None,Annocont='10派2.49元',Regdt='2026-09-23',Divdt='2026-09-24',Paydt=None)
    event=dict(code='000001',ex_date='2026-09-24',cash_dividend_per_share=.249,per_share_bonus=0)
    r=csmar_action(row,event,'synthetic-source')
    assert r['dividStocksPs']==0 and r['dividPayDate']=='2026-09-24'
    for bad in [{**row,'Annocont':''},{**row,'Btperdiv':.3},{**row,'Divdt':None}]:
        with pytest.raises(ValueError):csmar_action(bad,event,'synthetic-source')


def test_primary_gap_collector_resumes_and_does_not_repeat_login(tmp_path,monkeypatch):
    from scripts import collect_forward_primary_gaps as script
    import sys
    day=script.now().date().isoformat();job=dict(key='000001_dividends_2026',code='000001',kind='dividends',year=2026,start='2025-09-17',end=day,reasons=['test'])
    plan=tmp_path/'plan.json';save(plan,dict(day=day,jobs=[job]))
    calls=[]
    class Query:
        error_code='0';error_msg='';fields=['code'];rows=[]
        def next(self):return False
    class API:
        def login(self):calls.append('login');return Query()
        def logout(self):calls.append('logout')
        def query_dividend_data(self,**kw):calls.append(kw);return Query()
    monkeypatch.setitem(sys.modules,'baostock',API());monkeypatch.setattr(script.time,'sleep',lambda x:None)
    args=SimpleNamespace(plan=plan,out=tmp_path/'out',deps=tmp_path,budget_seconds=30)
    assert script.collect(args)==0
    assert script.collect(args)==0
    assert calls==['login',{'code':'sz.000001','year':'2026','yearType':'operate'},'logout']


def test_primary_login_failure_does_not_loop_over_stock_pool(tmp_path,monkeypatch):
    from scripts import collect_forward_primary_gaps as script
    import sys
    day=script.now().date().isoformat();jobs=[dict(key=str(i),code=f'{i:06d}',kind='bars',year=None,start='2025-09-17',end=day,reasons=['test']) for i in range(20)]
    plan=tmp_path/'plan.json';save(plan,dict(day=day,jobs=jobs));calls=[]
    def login():calls.append('login');return SimpleNamespace(error_code='10002007',error_msg='network receive error')
    monkeypatch.setitem(sys.modules,'baostock',SimpleNamespace(login=login))
    assert script.collect(SimpleNamespace(plan=plan,out=tmp_path/'out',deps=tmp_path,budget_seconds=30))==2
    assert calls==['login']
    result=json.loads((tmp_path/'out/latest.json').read_text())
    assert result['attempted']==0 and result['failures'][0]['stage']=='login'


@pytest.mark.parametrize('assembly_failure',[False,True])
def test_daily_reuses_unchanged_evidence_and_stops_three_no_progress_rounds(tmp_path,monkeypatch,assembly_failure):
    from certalpha import forward_daily_service as service
    from certalpha import forward_mcp_daily as route
    from test_forward_after_close import empty_ledger
    campaign=tmp_path/'campaign';campaign.mkdir();empty_ledger(campaign);day='2026-11-03'
    monkeypatch.setattr(service,'checked_active',lambda p:({'baostock_dependencies':'deps'},tmp_path,campaign,{'sessions':[day],'first_signal_date':day}))
    monkeypatch.setattr(service,'now',lambda:datetime.fromisoformat(day+'T19:00:00+08:00'))
    roster=campaign/'daily_sources'/day/'current_roster.json';save(roster,{'day':day,'roster':[{'code':'000001'}]})
    fallback=tmp_path/'fallback.json';save(fallback,{'fixture':True})
    monkeypatch.setattr(route,'select_fallback',lambda *args:(fallback,[]))
    for kind in ['dated_sources','mcp_required']:
        save(campaign/kind/day/'latest.json',dict(day=day,roster_sha256=sha(roster),requested=1,captured=1))
    save(campaign/'state_admissions'/day/'latest.json',{'fallback_readiness':'fixture-only'})
    mixed=campaign/'mcp_assembled'/day/'latest.json';gap=tmp_path/'gap.json'
    save(gap,{'jobs':[{'code':'000001','kind':'bars'}]})
    save(mixed,{'gap_plan':str(gap),'bundle':None})
    save(mixed.parent/'blocked_version.json',{'version':'old' if assembly_failure else 'same'})
    save(campaign/'financial_sources'/day/'latest.json',{'captured_tables':24})
    monkeypatch.setattr(route,'version',lambda *args:'same')
    calls=[]
    def runner(command,log,timeout):
        calls.append(command);Path(log).write_text('TEST ONLY')
        if command[2].endswith('prepare_forward_primary.py'):
            assert '--roster-only' in command;return 0
        if assembly_failure:
            assert command[2].endswith('assemble_forward_mcp_inputs.py');return 1
        assert command[2].endswith('collect_forward_primary_gaps.py')
        return 2
    results=[service.attempt(tmp_path/'active.json',runner=runner) for _ in range(3)]
    if assembly_failure:
        assert all(r['reason']=='MIXED_INPUT_ASSEMBLY_FAILED_OR_CHANGED' for r in results)
        assert json.loads((mixed.parent/'blocked_version.json').read_text())['version']=='old'
        return
    assert [r['status'] for r in results]==['PARTIAL_OR_BLOCKED','PARTIAL_OR_BLOCKED','WAITING_EVIDENCE']
    assert len(calls)==6
    assert all(r['ledger']['inputs']==0 for r in results)
    assert all('mcp_required' in r['reused_stages'] and 'mixed_before' in r['reused_stages'] for r in results)


def test_wrong_security_primary_response_is_quarantined(tmp_path):
    from certalpha.forward_mixed_inputs import primary_index
    folder=tmp_path/'market_sources/2026-11-03/attempt_1/000967'
    save(folder/'bars.json',dict(error_code='0',endpoint='query_history_k_data_plus',observed_at_utc='2026-11-03T10:00:00+00:00',
        parameters=dict(code='sz.000967',end_date='2026-11-03',adjustflag='3',frequency='d'),fields=['code','date'],rows=[['sz.000963','2026-11-03']]))
    rejected=[]
    assert primary_index(tmp_path,'2026-11-03',rejected)=={}
    assert rejected[0]['requested']=='sz.000967' and rejected[0]['returned']==['sz.000963']


@pytest.mark.parametrize('conflict',[None,'cash','date'])
def test_incomplete_primary_action_can_use_csmar_but_conflicts_block(conflict):
    from certalpha.forward_mixed_inputs import settle_action
    event=dict(code='000001',ex_date='2026-09-24',cash_dividend_per_share=.249,per_share_bonus=0)
    primary=dict(dividCashPsBeforeTax=.249,dividStocksPs=0,dividReserveToStockPs=0,
        dividOperateDate='2026-09-24',dividRegistDate='2026-09-23',dividPayDate='')
    csmar=dict(Btperdiv=.249,Perspt=None,Pertran=None,Annocont='10派2.49元',Regdt='2026-09-23',Divdt='2026-09-24',Paydt=None)
    if conflict=='cash':primary['dividCashPsBeforeTax']=.3
    if conflict=='date':primary['dividRegistDate']='2026-09-22'
    row,issues=settle_action(event,[(primary,'primary')],[(csmar,'csmar')],'mcp')
    if conflict:assert row is None and issues
    else:assert not issues and row['dividPayDate']=='2026-09-24' and 'csmar' in row['source_ref']


def test_report_reason_distinguishes_bundle_missing_vs_admission_failure(tmp_path,monkeypatch):
    """Verify the final report reason correctly separates bundle-missing, admission-failure, and success."""
    from certalpha import forward_daily_service as service
    from certalpha import forward_mcp_daily as route
    from test_forward_after_close import empty_ledger
    campaign=tmp_path/'campaign';campaign.mkdir();empty_ledger(campaign);day='2026-11-03'
    monkeypatch.setattr(service,'checked_active',lambda p:({'baostock_dependencies':'deps'},tmp_path,campaign,{'sessions':[day],'first_signal_date':day}))
    monkeypatch.setattr(service,'now',lambda:datetime.fromisoformat(day+'T19:00:00+08:00'))
    roster=campaign/'daily_sources'/day/'current_roster.json';save(roster,{'day':day,'roster':[{'code':'000001'}]})
    fallback=tmp_path/'fallback.json';save(fallback,{'fixture':True})
    monkeypatch.setattr(route,'select_fallback',lambda *args:(fallback,[]))
    for kind in ['dated_sources','mcp_required']:
        save(campaign/kind/day/'latest.json',dict(day=day,roster_sha256=sha(roster),requested=1,captured=1))
    save(campaign/'state_admissions'/day/'latest.json',{'fallback_readiness':'fixture-only'})
    monkeypatch.setattr(route,'version',lambda *args:'same')
    results=[]
    def record_runner(command,log,timeout):
        Path(log).write_text('TEST ONLY')
        if command[2].endswith('prepare_forward_primary.py'):return 0
        return 2  # primary_gaps non-zero, admission not called from runner
    monkeypatch.setattr(service,'attempt',lambda active_path,runner=record_runner:route.attempt_mcp(active_path,market_budget=60,financial_budget=60,runner=runner))

    # Case 1: bundle is None/missing -> INPUT_BUNDLE_NOT_GENERATED
    mixed=campaign/'mcp_assembled'/day/'latest.json';gap=tmp_path/'gap.json'
    save(gap,{'jobs':[{'code':'000001','kind':'bars'}]})
    mixed.parent.mkdir(parents=True,exist_ok=True)
    save(mixed.parent/'blocked_version.json',{'version':'same'})
    save(mixed,{'gap_plan':str(gap),'bundle':None})
    r1=service.attempt(tmp_path/'active.json')
    assert r1['reason']=='INPUT_BUNDLE_NOT_GENERATED','expected INPUT_BUNDLE_NOT_GENERATED got '+str(r1.get('reason'))
    assert r1['state_admission_returncode'] is None

    # Case 2: bundle exists but admission returns non-zero -> STATE_ADMISSION_FAILED
    mixed.unlink();save(mixed,{'gap_plan':str(gap),'bundle':'some/path'})
    def fail_admission_runner(command,log,timeout):
        Path(log).write_text('TEST ONLY')
        if command[2].endswith('prepare_forward_primary.py'):return 0
        if command[2].endswith('assemble_forward_state_bundle.py') and '--publish' in command:return 3
        return 2
    monkeypatch.setattr(service,'attempt',lambda active_path,runner=fail_admission_runner:route.attempt_mcp(active_path,market_budget=60,financial_budget=60,runner=fail_admission_runner))
    r2=service.attempt(tmp_path/'active.json')
    assert r2['reason']=='STATE_ADMISSION_FAILED','expected STATE_ADMISSION_FAILED got '+str(r2.get('reason'))
    assert r2['state_admission_returncode']==3

    # Case 3: bundle exists and admission returns 0 -> reason None (success)
    def pass_admission_runner(command,log,timeout):
        Path(log).write_text('TEST ONLY')
        if command[2].endswith('prepare_forward_primary.py'):return 0
        if command[2].endswith('collect_forward_financials.py'):return 0
        if command[2].endswith('assemble_forward_state_bundle.py') and '--publish' in command:return 0
        return 2
    save(campaign/'financial_sources'/day/'latest.json',{'captured_tables':24,'full_stock_period_coverage':True})
    monkeypatch.setattr(service,'attempt',lambda active_path,runner=pass_admission_runner:route.attempt_mcp(active_path,market_budget=60,financial_budget=60,runner=pass_admission_runner))
    r3=service.attempt(tmp_path/'active.json')
    assert r3['reason'] is None,'expected None got '+str(r3.get('reason'))
    assert r3['state_admission_returncode']==0
    assert r3['status']=='DAILY_COMPLETED'
