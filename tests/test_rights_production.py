from decimal import Decimal
import copy
import pandas as pd
import pytest
from certalpha.strict_execution_inputs import SettlementBook
from certalpha.portfolio_execution import run_portfolio_execution
from certalpha.trade_journal import validate_journal
from certalpha.evaluation_protocol import content_hash
from test_portfolio_execution_layer import _panel

def event(code='000001', record='2022-01-05', payment='2022-01-06', ex='2022-01-07', available='2022-01-11'):
    return dict(kind='RIGHTS_ISSUE', event_id='rights-test', instrument=code,
        source_ref='test-fixture', source_sha256='a'*64, record_date=record, payment_date=payment,
        ex_date=ex, share_available_date=available, known_at=record+'T08:00:00+08:00',
        decision_at=record+'T09:00:00+08:00', subscription_decision='subscribe_all',
        rights_ratio='.3', subscription_price='7.71')

def test_exact_002884_settlement():
    from certalpha.rights_issue_replay import replay_subscription
    rows=[{'date':d,'close':p} for d,p in [('2020-03-20','15.89'),('2020-03-23','15.89'),('2020-03-31','14.16'),('2020-04-09','15.31')]]
    r=event('002884','2020-03-20','2020-03-23','2020-03-31','2020-04-09')
    b=SettlementBook([r],'2020-03-19'); pos={'002884':1000}; cash=1000000
    expected=replay_subscription(rows,old_shares=1000,cash=10000,ratio='.3',subscription_price='7.71',payment_date=r['payment_date'],ex_date=r['ex_date'],available_date=r['share_available_date'])
    for row, exp in zip(rows,expected):
        actions,sellable=b.before_open(row['date'],pos)
        for a in actions:
            if a.kind=='RIGHTS_DEBIT': cash-=a.cash_amount_cents
            if a.kind=='RIGHTS_CREDIT': pos[a.instrument]+=a.share_credit_qty
        snapshot=b.after_close(row['date'],pos,prices={'002884':row['close']})
        assert cash==int(Decimal(exp['cash'])*100)
        assert sellable['002884']==int(Decimal(exp['tradable_shares']))
        assert snapshot['rights']['pending_value_cents']==int(Decimal(exp['pending_value'])*100)
        assert cash+pos['002884']*int(Decimal(row['close'])*100)+snapshot['rights']['pending_value_cents']==int(Decimal(exp['nav'])*100)

def test_production_journal_and_prefix():
    s,p=_panel(65,2); p[('is_one_price_limit_up','000001')]=False
    r=event(record=str(p.index[32].date()),payment=str(p.index[33].date()),ex=str(p.index[34].date()),available=str(p.index[36].date()));r['rights_ratio']='1';r['subscription_price']='0.01'
    kw=dict(corporate_actions=[r],top_n=1,rebalance_days=30,capital_cny=100000,participation_rate=.05)
    full=run_portfolio_execution(s,p,**kw)
    j=full['trade_journal']; validate_journal(j)
    assert {a['kind'] for a in j['actions']} >= {'RIGHTS_DEBIT','RIGHTS_CREDIT'}
    assert any(d['pending_rights_value_cents']>0 for d in j['daily'])
    for end in (34,35,38):
        prefix=run_portfolio_execution(s.iloc[:end],p.iloc[:end],**kw)['trade_journal']
        for table in ('daily','positions','actions','trades'):
            assert prefix[table]==[x for x in j[table] if x['date']<=str(p.index[end-1].date())]
    bad=copy.deepcopy(j)
    for snapshot in bad['settlement'].values():
        if snapshot['rights']['pending_value_cents']:
            snapshot['rights']['pending_value_cents']+=1;break
    bad['sha256']=content_hash({k:v for k,v in bad.items() if k!='sha256'})
    with pytest.raises(ValueError,match='rights value'):validate_journal(bad)

def test_insufficient_cash_stops():
    s,p=_panel(65,2); p[('is_one_price_limit_up','000001')]=False;r=event(record=str(p.index[32].date()),payment=str(p.index[33].date()),ex=str(p.index[34].date()),available=str(p.index[36].date()));r['rights_ratio']='1';r['subscription_price']='1000000'
    with pytest.raises(ValueError,match='cash'):
        run_portfolio_execution(s,p,corporate_actions=[r],top_n=1,rebalance_days=30,capital_cny=100000)

@pytest.mark.parametrize('changes',[{'payment_date':'2022-01-04'}, {'subscription_decision':'auto'}, {'decision_at':'2022-01-07T10:00:00+08:00'}, {'source_sha256':''}])
def test_invalid_contract(changes):
    r=event();r.update(changes)
    with pytest.raises(ValueError):SettlementBook([r],'2022-01-03')

def test_paper_restart_before_ex(tmp_path,monkeypatch):
    from certalpha.paper_trading import PaperTrading
    monkeypatch.setattr('certalpha.paper_trading.fingerprint',lambda:'fixed')
    _,p=_panel(90,2); dates=[str(p.index[i].date()) for i in (80,81,83,84)]
    r=event('000002',*dates);r['rights_ratio']='1';r['subscription_price']='.01'
    book=PaperTrading(tmp_path/'paper.db')
    account=book.create({'top_n':1,'rebalance_days':30,'factors':[{'expression':'rank(close)'}]},p.iloc[:80],[])
    ident=account['contract']['id']
    book.advance(ident,p.iloc[:81],[r]);book.advance(ident,p.iloc[:82],[r])
    first=book.detail(ident)['last'];assert any(a['kind']=='RIGHTS_DEBIT' for a in first['journal']['actions'])
    book=PaperTrading(tmp_path/'paper.db');book.advance(ident,p.iloc[:85],[r])
    final=book.detail(ident)['last']
    assert sum(a['kind']=='RIGHTS_DEBIT' for a in final['journal']['actions'])==1
    assert sum(a['kind']=='RIGHTS_CREDIT' for a in final['journal']['actions'])==1
    assert book.advance(ident,p.iloc[:85],[r])['advanced']==0

def test_record_entitlement_survives_sale_and_decline():
    r=event();b=SettlementBook([r],'2022-01-03')
    b.after_close(r['record_date'],{'000001':1000})
    actions,available=b.before_open(r['payment_date'],{})
    assert actions[0].cash_amount_cents==231300
    b.after_close(r['payment_date'],{},prices={'000001':10})
    actions,available=b.before_open(r['share_available_date'],{})
    assert actions[0].share_credit_qty==300 and available['000001']==300
    assert b.before_open(r['share_available_date'],{'000001':300})[0]==[]
    r['subscription_decision']='decline';b=SettlementBook([r],'2022-01-03')
    b.after_close(r['record_date'],{'000001':1000})
    assert b.before_open(r['payment_date'],{'000001':1000})[0]==[]

def test_missing_payment_session_and_fractional_fail():
    r=event();b=SettlementBook([r],'2022-01-03');b.after_close(r['record_date'],{'000001':1})
    with pytest.raises(ValueError,match='fractional'):b.before_open(r['payment_date'],{'000001':1})
    b=SettlementBook([r],'2022-01-03')
    with pytest.raises(ValueError,match='calendar missed'):b.before_open(r['ex_date'],{})

def test_query_uses_frozen_rights_configuration(monkeypatch):
    from types import SimpleNamespace
    from certalpha.paper_trading import query
    _,p=_panel(35,2);r=event()
    monkeypatch.setattr('certalpha.pit_data.get_panel',lambda **kw:SimpleNamespace(data=p))
    monkeypatch.setattr('certalpha.pit_data.get_corporate_actions',lambda **kw:{'rows':[]})
    _,actions=query({'history_start':'2022-01-03','rights_events':[r]},'2022-02-18')
    assert actions==[r]

