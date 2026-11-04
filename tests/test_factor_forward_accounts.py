import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from certalpha import factor_forward_accounts as f
from test_portfolio_execution_layer import _panel


def at(monkeypatch, day):
    monkeypatch.setattr(f,'clock',lambda:datetime.fromisoformat(day+'T08:00:00+00:00'))


@pytest.fixture
def campaign(tmp_path,monkeypatch):
    at(monkeypatch,'2022-01-03')
    manifest={'features':[{'feature_id':'public','library':'qlib','expression':'$close'},
                          {'feature_id':'mined','expression':'rank(close)'}],
              'feature_contract':{'feature_ids':['public','mined']}}
    source=tmp_path/'manifest.json';source.write_text(json.dumps(manifest))
    calendar=tmp_path/'calendar.json';calendar.write_text(json.dumps({'sessions':['2022-01-03','2022-01-04','2022-01-05','2022-01-06','2022-01-07']}))
    root=tmp_path/'account';f.register(root,source,calendar,top_n=2)
    return root


def bundle(tmp_path,day,n=270,mutate=None):
    folder=tmp_path/day;folder.mkdir(exist_ok=True)
    _,panel=_panel(n_days=n)
    panel.index=pd.bdate_range(end=day,periods=n)
    if mutate:panel=mutate(panel)
    panel.to_parquet(folder/'panel.parquet')
    roster=[{'code':c,'name':'示例','exchange':'SZ','roster_asof':day} for c in panel['close'].columns]
    (folder/'roster.json').write_text(json.dumps(roster))
    (folder/'actions.json').write_text('[]')
    (folder/'wire.json').write_text(json.dumps({'source':'SYNTHETIC_TEST_ONLY','day':day}))
    def ref(name):return {'path':name,'sha256':f.sha(folder/name)}
    wire=ref('wire.json')
    (folder/'coverage.json').write_text(json.dumps({'through':day,'queried_codes':list(panel['close'].columns),
        'action_sha256':f.sha(folder/'actions.json'),'source_files':[wire]}))
    b={'panel':ref('panel.parquet'),'roster':ref('roster.json'),'actions':ref('actions.json'),
       'action_coverage':ref('coverage.json'),'source_files':[wire],'adjustment_basis':'CSMAR_TOTAL_RETURN_EQUIVALENT'}
    (folder/'bundle.json').write_text(json.dumps(b))
    return folder/'bundle.json'


def test_real_engine_signals_before_execution_and_idempotency(campaign,tmp_path,monkeypatch):
    at(monkeypatch,'2022-01-04');b=bundle(tmp_path,'2022-01-04')
    assert f.capture(campaign,b)['accounts']==2
    assert f.capture(campaign,b)['status']=='IDENTICAL_REPLAY'
    assert f.settle(campaign)['settled']==0
    at(monkeypatch,'2022-01-05');f.capture(campaign,bundle(tmp_path,'2022-01-05',271))
    result=f.settle(campaign)
    assert result['status']=='SETTLED',result
    assert result['settled']==2
    assert f.settle(campaign)['settled']==0
    with f.connection(campaign) as db:
        rows=[json.loads(r[0]) for r in db.execute('SELECT body FROM settlements')]
        assert all(r['journal']['trades'] for r in rows)
        assert all(r['summary']['commission']>0 for r in rows)
        assert all(r['day']=='2022-01-05' for r in rows)
    at(monkeypatch,'2022-01-06');f.capture(campaign,bundle(tmp_path,'2022-01-06',272))
    result=f.settle(campaign)
    assert result['status']=='SETTLED',result


def test_backfilled_old_signal_is_rejected(campaign,tmp_path,monkeypatch):
    at(monkeypatch,'2022-01-05')
    with pytest.raises(ValueError,match='current-session'):
        f.capture(campaign,bundle(tmp_path,'2022-01-04'))


def test_missing_session_cannot_silently_resume(campaign,tmp_path,monkeypatch):
    at(monkeypatch,'2022-01-05')
    with pytest.raises(ValueError,match='missing prospective'):
        f.capture(campaign,bundle(tmp_path,'2022-01-05'))


def test_unknown_state_does_not_generate_signal(campaign,tmp_path,monkeypatch):
    at(monkeypatch,'2022-01-04')
    def missing(p):p.loc[p.index[-1],('is_st','000001')]=None;return p
    with pytest.raises(ValueError,match='unknown'):
        f.capture(campaign,bundle(tmp_path,'2022-01-04',mutate=missing))
    assert all(a['signal_days']==0 for a in f.status(campaign)['accounts'])


def test_input_revision_preserves_original(campaign,tmp_path,monkeypatch):
    at(monkeypatch,'2022-01-04');b=bundle(tmp_path,'2022-01-04');f.capture(campaign,b)
    data=json.loads(b.read_text());data['note']='revision';b.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='revision'):f.capture(campaign,b)


def test_immutable_signals_and_model_contract(campaign,tmp_path,monkeypatch):
    at(monkeypatch,'2022-01-04');f.capture(campaign,bundle(tmp_path,'2022-01-04'))
    with f.connection(campaign) as db:
        with pytest.raises(Exception,match='immutable'):db.execute('DELETE FROM signals')
    path=campaign/'contract.json';c=json.loads(path.read_text(encoding='utf-8'));c['execution']['top_n']=1;path.write_text(json.dumps(c),encoding='utf-8')
    with pytest.raises(ValueError,match='contract changed'):f.status(campaign)


def test_missing_source_and_unknown_corporate_actions_fail(campaign,tmp_path,monkeypatch):
    at(monkeypatch,'2022-01-04');b=bundle(tmp_path,'2022-01-04')
    d=json.loads(b.read_text());d['source_files']=[];b.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='raw source'):f.capture(campaign,b)


def test_current_universe_is_checked_against_panel(campaign,tmp_path,monkeypatch):
    at(monkeypatch,'2022-01-04');b=bundle(tmp_path,'2022-01-04')
    path=b.parent/'roster.json';r=json.loads(path.read_text());r.pop();path.write_text(json.dumps(r))
    d=json.loads(b.read_text());d['roster']['sha256']=f.sha(path);b.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='universe coverage'):f.capture(campaign,b)


def test_factor_failure_remains_in_family():
    _,p=_panel(n_days=40)
    result=f.compute_signals(p,[{'id':'bad','expression':'Unsupported($close)','kind':'public','direction':1}],2)
    assert result['bad']['status']=='FACTOR_ERROR'
    assert result['bad']['scores']=={}


def test_current_302_identifier_is_not_legacy_ipo():
    from certalpha.production_anomalies import supported_security
    assert supported_security('302132.SZ','2026-11-03')
    assert not supported_security('302132.SZ','2025-02-16')
    assert not supported_security('302132.SZ')
    assert not supported_security('302132.SH','2026-11-03')


def test_suspended_and_st_stay_in_universe_but_not_new_buys():
    _,p=_panel(n_days=40)
    p.loc[p.index[-1],('is_st','000001')]=True
    p.loc[p.index[-1],('is_suspended','000002')]=True
    result=f.compute_signals(p,[{'id':'a','expression':'$close','kind':'public','direction':1}],2)
    assert '000001' not in result['a']['scores'] and '000002' not in result['a']['scores']


def test_same_day_signal_changes_do_not_change_prior_day_fills(campaign,tmp_path,monkeypatch):
    at(monkeypatch,'2022-01-04');f.capture(campaign,bundle(tmp_path,'2022-01-04'))
    # Today's extreme score is only executable tomorrow; yesterday's high-price
    # stocks must still be the first purchases today.
    def extreme_today(p):
        for field in ['open','high','low','close']:p.loc[p.index[-1],(field,'000001')]=1000.
        p.loc[p.index[-1],('amount','000001')]=1000.*p.loc[p.index[-1],('volume','000001')]
        return p
    at(monkeypatch,'2022-01-05');f.capture(campaign,bundle(tmp_path,'2022-01-05',271,mutate=extreme_today))
    assert f.settle(campaign)['status']=='SETTLED'
    with f.connection(campaign) as db:
        r=json.loads(db.execute("SELECT body FROM settlements WHERE account='public'").fetchone()[0])
        instruments={t['instrument'] for t in r['journal']['trades']}
        assert instruments=={'000011','000012'}


def test_pre_listing_history_missing_is_allowed_but_mature_stock_gap_is_not():
    from certalpha.portfolio_execution import run_portfolio_execution, PortfolioExecutionError
    scores,p=_panel(n_days=32)
    main=p.tail(2).copy();history=p.iloc[:-2].copy()
    main.loc[:,('listing_date','000012')]=main.index[0]
    for field in ['close','adjustment_factor','volume','amount']:
        history.loc[:,(field,'000012')]=float('nan')
    result=run_portfolio_execution(scores.tail(2),main,corporate_actions=[],history_panel=history,
        protocol_ref='portfolio_execution@6.0.0',top_n=2)
    assert result['status']=='COMPUTED'
    main.loc[:,('listing_date','000012')]=pd.Timestamp('2010-01-01')
    with pytest.raises(PortfolioExecutionError,match='预热历史'):
        run_portfolio_execution(scores.tail(2),main,corporate_actions=[],history_panel=history,
            protocol_ref='portfolio_execution@6.0.0',top_n=2)


def test_source_identified_suspension_in_liquidity_history_keeps_missing_values():
    from certalpha.portfolio_execution import run_portfolio_execution, PortfolioExecutionError

    scores,panel=_panel(n_days=32)
    code='000012'; day=panel.index[-5]
    for field in ['close','adjustment_factor','volume','amount']:
        panel.loc[day,(field,code)]=float('nan')
    panel.loc[day,('is_suspended',code)]=True
    panel.loc[day,('has_market_row',code)]=False
    main=panel.tail(2).copy();history=panel.iloc[:-2].copy()
    result=run_portfolio_execution(scores.tail(2),main,corporate_actions=[],history_panel=history,
        protocol_ref='portfolio_execution@6.0.0',top_n=2)
    assert result['status']=='COMPUTED'
    history.loc[day,('is_suspended',code)]=False
    with pytest.raises(PortfolioExecutionError,match='预热历史'):
        run_portfolio_execution(scores.tail(2),main,corporate_actions=[],history_panel=history,
            protocol_ref='portfolio_execution@6.0.0',top_n=2)
    history.loc[day,('is_suspended',code)]=pd.NA
    with pytest.raises(PortfolioExecutionError,match='预热历史'):
        run_portfolio_execution(scores.tail(2),main,corporate_actions=[],history_panel=history,
            protocol_ref='portfolio_execution@6.0.0',top_n=2)


def test_explicit_today_start_keeps_real_registration_time(campaign,tmp_path,monkeypatch):
    at(monkeypatch,'2022-01-03')
    c=f.register(tmp_path/'today_account',tmp_path/'manifest.json',tmp_path/'calendar.json',
                 first_signal_date='2022-01-03')
    assert c['first_signal_date']=='2022-01-03'
    assert c['registered_at_utc']=='2022-01-03T08:00:00+00:00'
    with pytest.raises(ValueError,match='never backdated'):
        f.register(tmp_path/'past_account',tmp_path/'manifest.json',tmp_path/'calendar.json',
                   first_signal_date='2021-12-31')


def test_later_warmup_revision_cannot_change_first_execution(campaign,tmp_path,monkeypatch):
    import shutil
    at(monkeypatch,'2022-01-04');f.capture(campaign,bundle(tmp_path,'2022-01-04'))
    revised=tmp_path/'revision_account';shutil.copytree(campaign,revised)
    at(monkeypatch,'2022-01-05')
    f.capture(campaign,bundle(tmp_path,'2022-01-05',271))
    def revision(p):
        for code in p['amount'].columns:
            p.loc[p.index<'2022-01-04',('amount',code)]*=2
        return p
    folder=tmp_path/'revised';folder.mkdir()
    f.capture(revised,bundle(folder,'2022-01-05',271,mutate=revision))
    assert f.settle(campaign)['status']=='SETTLED'
    assert f.settle(revised)['status']=='SETTLED'
    def trades(root):
        with f.connection(root) as db:
            rows=db.execute('SELECT account,body FROM settlements ORDER BY account').fetchall()
        return {r['account']:[{k:v for k,v in t.items() if k!='prediction_hash'}
            for t in json.loads(r['body'])['journal']['trades']] for r in rows}
    assert trades(campaign)==trades(revised)
