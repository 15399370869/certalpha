import json
from pathlib import Path
import pandas as pd
import pytest
from certalpha import forward_market_inputs as m


def event(**changes):
    row=dict(dividCashPsBeforeTax='0.42',dividStocksPs='0.000000',dividReserveToStockPs='',
        dividCashStock='10派4.2元（含税）',dividOperateDate='2026-07-16',dividRegistDate='2026-07-15',dividPayDate='2026-07-16')
    return m.dividend({**row,**changes},'600000','fixture')


def test_cash_dividend_matches_real_csmar_observation():
    value=m.total_return_step(163.660368,9.31,8.85,8.89,event())
    # Stored CSMAR cumulative prices have finite precision; use the same
    # 2 ppm reconciliation bound as the assembler (not a return significance test).
    assert value==pytest.approx(162.957119,rel=2e-6)
    assert value!=pytest.approx(163.660368*8.85/8.89,abs=.001)


def test_bonus_and_reserve_are_distinct_additive_entitlements():
    e=event(dividStocksPs='.1',dividReserveToStockPs='.2',dividCashStock='10送1转2派4.2元',dividStockMarketDate='2026-07-17')
    assert (e['split_numerator'],e['split_denominator'])==(13,10)


@pytest.mark.parametrize('changes',[{'dividStocksPs':''},{'dividCashPsBeforeTax':''},
    {'dividPayDate':''},{'dividCashStock':''},{'dividReserveToStockPs':'.2','dividStockMarketDate':''}])
def test_unknown_action_terms_do_not_become_zero(changes):
    with pytest.raises(ValueError):event(**changes)


def test_missing_rights_or_dividend_event_is_blocked():
    with pytest.raises(ValueError,match='unexplained'):m.total_return_step(100,10,9,9,None)


def test_rule_dates_rounding_and_new_ipo():
    sessions=pd.bdate_range('2025-01-01','2026-11-03').strftime('%Y-%m-%d').tolist()
    assert m.price_limits('600000','2026-11-03','2000-01-01',sessions,10.05)[:2]==(11.06,9.05)
    assert m.price_limits('300750','2026-11-03','2018-01-01',sessions,10)[:2]==(12,8)
    assert m.price_limits('603001','2026-11-03','2026-11-02',sessions,10)[:2]==(None,None)
    with pytest.raises(ValueError):m.price_limits('600000','2026-07-03','2000-01-01',sessions,10)


def test_incomplete_capture_preserves_requested_denominator(tmp_path):
    roster=[dict(code='600000',roster_asof='2026-11-03')]
    m.write(tmp_path/'roster.json',roster);m.write(tmp_path/'raw.json',dict(day='2026-11-03',selected={}))
    result=m.assemble(tmp_path/'raw.json',tmp_path/'roster.json',tmp_path/'absent',tmp_path/'out')
    assert result['status']=='BLOCKED' and result['expected']==1
    assert result['issues'][0]['codes']==['600000']
    assert not (tmp_path/'out/bundle.json').exists()


def test_source_bound_assembly_and_tamper_detection(tmp_path,monkeypatch):
    days=pd.bdate_range(end='2026-11-03',periods=270).strftime('%Y-%m-%d').tolist()
    attempt=tmp_path/'attempt';folder=attempt/'600000';folder.mkdir(parents=True)
    wire=lambda fields,rows:dict(fields=fields,rows=rows,error_code='0')
    m.write(attempt/'calendar_2026.json',wire(['calendar_date','is_trading_day'],[[d,'1'] for d in days]))
    fields=['date','code','open','high','low','close','preclose','volume','amount','tradestatus','isST']
    m.write(folder/'bars.json',wire(fields,[[d,'sh.600000','10','10','10','10','10','1000000','10000000','1','0'] for d in days]))
    m.write(folder/'dividends_2026.json',wire([],[]))
    m.write(folder/'dividends_2025.json',wire([],[]))
    m.write(folder/'adjust.json',wire([],[]))
    m.write(folder/'success.json',dict(day=days[-1],files={p.name:m.sha(p) for p in folder.glob('*.json')}))
    m.write(tmp_path/'report.json',dict(day=days[-1],selected={'600000':str(folder)}))
    m.write(tmp_path/'roster.json',[dict(code='600000',exchange='SH',name='浦发银行',listed_date='1999-11-10',roster_asof=days[-1])])
    hist=pd.DataFrame(dict(Opnprc=10.,Hiprc=10.,Loprc=10.,Clsprc=10.,Dnshrtrd=1000000.,Dnvaltrd=10000000.,Adjprcwd=100.),index=days[:-1])
    monkeypatch.setattr(m,'load_csmar',lambda *a:({'600000':hist},[]))
    result=m.assemble(tmp_path/'report.json',tmp_path/'roster.json',tmp_path,tmp_path/'out')
    assert result['status']=='INPUT_ASSEMBLED',result
    panel=pd.read_parquet(tmp_path/'out/panel.parquet')
    assert panel['close','600000'].iloc[-1]==100.
    assert panel['universe_member','600000'].iloc[:-1].isna().all()
    assert panel['universe_member','600000'].iloc[-1]
    (folder/'bars.json').write_text('{}')
    changed=m.assemble(tmp_path/'report.json',tmp_path/'roster.json',tmp_path,tmp_path/'blocked')
    assert changed['status']=='BLOCKED'
    assert 'changed' in changed['issues'][0]['reason']
    # A mixed-source declaration cannot hide changed external source bytes.
    external=tmp_path/'mcp.json';external.write_text('original')
    report=m.read(tmp_path/'report.json');report['source_files']=[m.ref(external)]
    (tmp_path/'report.json').write_text(json.dumps(report))
    external.write_text('tampered')
    with pytest.raises(ValueError,match='mixed raw source bytes changed'):
        m.assemble(tmp_path/'report.json',tmp_path/'roster.json',tmp_path,tmp_path/'external_blocked')


def test_10m_account_first_loss_and_immature_metrics():
    from test_portfolio_execution_layer import _panel
    from certalpha.portfolio_execution import run_portfolio_execution
    from certalpha.forward_account_metrics import performance
    scores,panel=_panel(n_days=32)
    history=panel.iloc[:-2].copy();main=panel.tail(2).copy()
    for code in main['close'].columns:
        main.at[main.index[-1],('close',code)]*=.9
        main.at[main.index[-1],('low',code)]=main.at[main.index[-1],('close',code)]*.99
    result=run_portfolio_execution(scores.tail(2),main,corporate_actions=[],history_panel=history,
        protocol_ref='portfolio_execution@6.0.0',capital_cny=10_000_000,top_n=2)
    journal=result['trade_journal'];metrics=performance(journal)
    assert journal['initial_cash_cents']==1_000_000_000
    assert journal['trades'] and result['summary']['commission']>0
    assert metrics['net_return']<0
    assert metrics['max_drawdown']==pytest.approx(-metrics['net_return'])
    assert metrics['sharpe_zero_risk_free'] is None
    assert result['factor_ic']['n_signal_dates']==0
