from datetime import datetime
import json
from pathlib import Path
import sqlite3

import pytest

from certalpha import forward_daily_service as service
from certalpha import forward_financial_snapshots as financial


ROSTER=[{'code':'000001'},{'code':'600000'}]


def test_financial_current_version_is_not_historical_evidence():
    rows=financial.classify([{'股票代码':'000001','公告日期':'2026-10-30','净利润':20}],
                            ROSTER,'2026-09-30','2026-11-03T08:00:00+00:00')
    assert rows[0]['earliest_use_at_utc']=='2026-11-03T08:00:00+00:00'
    assert not rows[0]['historical_availability_verified']
    assert not rows[0]['frozen_factor_input_authorized']
    assert financial.coverage(rows,ROSTER)['missing_or_quarantined']==['600000']


@pytest.mark.parametrize('notice,reason',[
    (None,'MISSING_ANNOUNCEMENT_DATE'),('2026-11-03','NOTICE_TIME_NOT_ESTABLISHED_AT_CAPTURE'),
    ('2026-11-04','NOTICE_TIME_NOT_ESTABLISHED_AT_CAPTURE'),('2026-09-29','ANNOUNCEMENT_BEFORE_PERIOD_END')])
def test_unsafe_financial_dates_quarantined(notice,reason):
    row=financial.classify([{'股票代码':'000001','公告日期':notice}],ROSTER,'2026-09-30',
                           '2026-11-03T08:00:00+00:00')[0]
    assert row['earliest_use_at_utc'] is None
    assert reason in row['reasons']


def test_duplicates_and_out_of_universe_do_not_inflate_coverage():
    rows=financial.classify([{'股票代码':code,'公告日期':'2026-10-30'}
        for code in ['000001','000001','920001']],ROSTER,'2026-09-30','2026-11-03T08:00:00+00:00')
    assert len(rows)==2
    assert financial.coverage(rows,ROSTER)['observed']==0


def test_financial_revision_has_distinct_version():
    def row(value):
        return financial.classify([{'股票代码':'000001','公告日期':'2026-10-30','利润':value}],
            ROSTER,'2026-09-30','2026-11-03T08:00:00+00:00')[0]
    assert row(1)['version_sha256']!=row(2)['version_sha256']
    assert len(financial.periods('2026-11-03'))==8
    assert financial.periods('2026-11-03')[0]=='2026-09-30'


def test_snapshot_tamper_is_rejected(tmp_path):
    financial.save(tmp_path/'normalized.json',{'rows':[]})
    financial.save(tmp_path/'success.json',{'files':{'normalized.json':financial.sha(tmp_path/'normalized.json')}})
    assert financial.verified_capture(tmp_path)=={'rows':[]}
    (tmp_path/'normalized.json').write_text('{}')
    with pytest.raises(ValueError,match='bytes changed'):financial.verified_capture(tmp_path)


@pytest.mark.parametrize('stamp,status',[
    ('2026-11-03T15:29:59+08:00','WAITING_1530'),
    ('2026-11-03T15:30:00+08:00','READY'),
    ('2026-11-03T07:30:00+00:00','READY'),
    ('2026-11-04T16:00:00+08:00','NON_TRADING_DAY'),
    ('2026-11-03T23:00:00+08:00','BLOCKED_DAILY_CUTOFF'),
    ('2027-01-01T16:00:00+08:00','BLOCKED_CALENDAR_NOT_COVERED')])
def test_calendar_and_time_gate(stamp,status):
    contract={'sessions':['2026-11-03','2026-11-05'],'first_signal_date':'2026-11-03'}
    assert service.session_state(contract,datetime.fromisoformat(stamp))==status


def test_failed_roster_retained_success_not_touched(tmp_path):
    folder=tmp_path/'daily_sources/2026-11-03';folder.mkdir(parents=True)
    (folder/'sh_main').mkdir();(folder/'sh_main/error.json').write_text('failure')
    (folder/'sz').mkdir();(folder/'sz/success.json').write_text('receipt')
    service.restore_retryable_roster(tmp_path,'2026-11-03')
    assert not (folder/'sh_main').exists()
    assert next(folder.glob('sh_main_failed_*/error.json')).read_text()=='failure'
    assert (folder/'sz/success.json').read_text()=='receipt'


def test_single_instance_lock(tmp_path):
    with service.exclusive(tmp_path/'task.lock') as first:
        assert first
        with service.exclusive(tmp_path/'task.lock') as second:
            assert not second


def empty_ledger(root):
    with sqlite3.connect(root/'accounts.sqlite3') as db:
        for table in ('accounts','inputs'):
            db.execute('CREATE TABLE '+table+'(id TEXT)')
        for table in ('signals','settlements'):
            db.execute('CREATE TABLE '+table+'(day TEXT,account TEXT,body TEXT,PRIMARY KEY(day,account))')
        db.execute('CREATE TABLE audit(seq INTEGER,at TEXT,status TEXT,body TEXT)')


def test_orchestrates_absolute_frozen_entry_financial_and_no_fake_trades(tmp_path,monkeypatch):
    campaign=tmp_path/'campaign';campaign.mkdir();empty_ledger(campaign)
    runtime=tmp_path/'runtime';runtime.mkdir()
    contract={'sessions':['2026-11-03'],'first_signal_date':'2026-11-03'}
    monkeypatch.setattr(service,'checked_active',lambda p:({'baostock_dependencies':'deps'},runtime,campaign,contract))
    monkeypatch.setattr(service,'now',lambda:datetime.fromisoformat('2026-11-03T16:00:00+08:00'))
    calls=[]
    def runner(command,log,timeout):
        calls.append(command);Path(log).write_text('TEST ONLY')
        if command[2].endswith('prepare_forward_primary.py'):
            roster=campaign/'daily_sources/2026-11-03/current_roster.json';roster.parent.mkdir(parents=True)
            roster.write_text(json.dumps({'day':'2026-11-03','roster':ROSTER}))
            assert Path(command[command.index('--active')+1]).is_absolute()
            return 0
        if command[2].endswith('collect_forward_fallback.py'):
            output=campaign/'fallback_sources/2026-11-03/latest.json';output.parent.mkdir(parents=True)
            output.write_text('{}')
        return 2
    result=service.attempt(tmp_path/'base/active.json',runner=runner)
    assert len(calls)==2
    assert calls[1][2].endswith('collect_forward_fallback.py')
    assert '--roster-only' in calls[0]
    assert result['reason']=='CROSS_SOURCE_SNAPSHOT_NOT_READY'
    assert all('--collect' not in c for c in calls)
    assert result['status']=='PARTIAL_OR_BLOCKED'
    assert result['ledger']['buys']==result['ledger']['sells']==result['ledger']['signals']==0
    assert (campaign/'after_close_service/latest.json').exists()


def test_weekend_does_not_launch_network_or_write_inputs(tmp_path,monkeypatch):
    empty_ledger(tmp_path)
    contract={'sessions':['2026-11-03','2026-11-09'],'first_signal_date':'2026-11-03'}
    monkeypatch.setattr(service,'checked_active',lambda p:({},tmp_path,tmp_path,contract))
    monkeypatch.setattr(service,'now',lambda:datetime.fromisoformat('2026-11-07T16:00:00+08:00'))
    result=service.attempt(tmp_path/'active.json',runner=lambda *a:pytest.fail('network on holiday'))
    assert result['status']=='NON_TRADING_DAY'
    assert not (tmp_path/'after_close_service').exists()


def test_financial_collector_resumes_without_duplicate_requests(tmp_path,monkeypatch):
    from scripts import collect_forward_financials as collector
    from types import SimpleNamespace
    stamp=service.now();day=stamp.date().isoformat()
    roster=tmp_path/'roster.json';financial.save(roster,{'day':day,'roster':ROSTER})
    monkeypatch.setattr(collector,'periods',lambda d:['2026-09-30'])
    calls=[]
    def run(command,**kwargs):
        calls.append(command)
        dest=Path(command[command.index('--out')+1]);endpoint=command[command.index('--worker')+1]
        financial.save(dest/'normalized.json',{'coverage':{'requested':2,'observed':1,'missing_or_quarantined':['600000']}})
        financial.save(dest/'success.json',{'day':day,'endpoint':endpoint,'period':'2026-09-30',
            'roster_sha256':financial.sha(roster),'files':{'normalized.json':financial.sha(dest/'normalized.json')}})
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(collector.subprocess,'run',run)
    args=SimpleNamespace(day=day,roster=roster,out=tmp_path/'financial',budget_seconds=30)
    first=collector.collect(args);second=collector.collect(args)
    assert len(calls)==3
    assert first['captured_tables']==second['captured_tables']==3
    assert not second['full_stock_period_coverage']
    assert len(list(args.out.glob('report_*.json')))==2


def test_contract_tampering_cannot_change_trading_calendar(tmp_path):
    from certalpha.evaluation_protocol import content_hash
    runtime=tmp_path/'runtime';runtime.mkdir();financial.save(runtime/'runtime_manifest.json',{})
    campaign=tmp_path/'campaign';campaign.mkdir()
    original={'sessions':['2026-11-03'],'first_signal_date':'2026-11-03'}
    digest=content_hash(original)
    financial.save(campaign/'contract.json',{**original,'sessions':['2026-11-04'],'sha256':digest})
    financial.save(tmp_path/'active.json',{'runtime':'runtime','campaign':'campaign','contract_sha256':digest})
    with pytest.raises(ValueError,match='contract content changed'):
        service.checked_active(tmp_path/'active.json')


def test_fallback_normalization_and_cross_source_do_not_grant_admission():
    from scripts.collect_forward_fallback import normalize,compare
    ak=normalize([{'代码':'000001','今开':10,'最高':11,'最低':9,'最新价':10.5,
                   '昨收':10,'成交量':200,'成交额':210000}], 'akshare',{'000001'})
    ths=normalize([{'ticker':'000001','open_price':10,'high_price':11,'low_price':9,'last_price':10.5,
                    'prev_price':10,'volume':20000,'turnover':210000}], 'hithink',{'000001'})
    assert ak[0]['volume']==ths[0]['volume']==20000
    assert compare(ak,ths)['differences']==[]
    assert not ak[0]['production_use_allowed']
    assert not ths[0]['individual_trade_date_verified']
    ths[0]['close']=10.6
    assert compare(ak,ths)['differences'][0]['field']=='close'


def test_fallback_missing_snapshot_fields_remain_unknown():
    from scripts.collect_forward_fallback import normalize
    row=normalize([{'ticker':'000001','last_price':0}], 'hithink',{'000001'})[0]
    assert row['volume'] is None and 'UNKNOWN_VOLUME' in row['reasons']
    assert not row['production_use_allowed']


def test_fallback_duplicate_is_not_silently_deduplicated():
    from scripts.collect_forward_fallback import normalize
    with pytest.raises(ValueError,match='duplicate snapshot'):
        normalize([{'ticker':'000001'},{'ticker':'000001'}],'hithink',{'000001'})


def test_hithink_fallback_uses_explicit_resolved_batches(tmp_path,monkeypatch):
    from scripts import collect_forward_fallback as fallback
    import collect_hithink_d2_increment as transport
    from types import SimpleNamespace
    requests=[]
    class Client:
        def __init__(self,domain):self.domain=domain
        def call(self,name,args):
            requests.append((name,args))
            if self.domain=='meta':
                items=[{'ticker':'000001','exchange':'SZ','thscode':'000001.SZ'},
                       {'ticker':'600000','exchange':'SH','thscode':'600000.SH'}]
            else:
                assert args=={'thscodes':'000001.SZ,600000.SH'}
                items=[{'ticker':v.split('.')[0],'thscode':v} for v in args['thscodes'].split(',')]
            return {'structuredContent':{'code':0,'data':{'item':items}}}
    monkeypatch.setattr(transport,'MCP',Client)
    roster=tmp_path/'roster.json'
    financial.save(roster,{'roster':[{'code':'000001','exchange':'SZ'},{'code':'600000','exchange':'SH'}]})
    out=tmp_path/'capture'
    fallback.worker(SimpleNamespace(worker='hithink',out=out,roster=roster,day=service.now().date().isoformat()))
    assert json.loads((out/'normalized.json').read_text())['captured']==2
    assert len(requests)==2
