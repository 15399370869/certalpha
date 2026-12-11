"""Direction, source timing and reconstruction regressions for the replay UI."""
import json
from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/simulation_dashboard'))
import review
from attribution_archive import opening_sectors, index_returns
from certalpha.stock_attribution import relative
from review_store import verify


def cost_report(gross, drag):
    fs = [review.fact(k,k,v,'2026-11-04',['snapshot']) for k,v in
          [('gross',gross),('cost_drag',drag),('portfolio_net',gross+drag),('cost_gap',0),
           ('net_return',gross+drag),('valuation_days',1)]]
    return review.finish(dict(kind='historical_replay', facts=fs, model_commentary=None))


@pytest.mark.parametrize('gross,drag,words',[(.01,-.02,'转为负值'),(-.01,-.01,'进一步拉低'),(.03,-.01,'降低'),(.01,0,'核对')])
def test_model_can_only_select_current_signed_result(gross,drag,words):
    report=cost_report(gross,drag)
    key=next(k for k in review.conclusion_menu(report) if k.startswith('review_gross'))
    note=review.validate_commentary(json.dumps({'notes':[{'conclusion_id':key}]}), report)
    assert words in note['notes'][0]['text']
    for bad in [{'text':'交易成本提高了本期净收益。','fact_ids':['cost_drag']},
                {'conclusion_id':key,'text':'交易成本提高了本期净收益。'},
                {'conclusion_id':'cost_improved_returns'}]:
        with pytest.raises(ValueError):
            review.validate_commentary(json.dumps({'notes':[bad]}),report)
    note['notes'][0]['text']='交易成本提高了本期净收益。'
    with pytest.raises(ValueError): verify({**report,'model_commentary':note})


def test_prior_holdings_and_class_changes_are_not_backfilled():
    j=dict(initial_date='2026-11-03',initial_cash_cents=100,
           daily=[dict(date=d,begin_equity_cents=100,equity_cents=100) for d in ['2026-11-04','2026-11-05']],
           positions=[dict(date='2026-11-04',instrument='000001',market_value_cents=60)])
    rec=pd.DataFrame([dict(Symbol='000001',IndustryClassificationID='P0203',ImplementDate='2026-11-05',IndustryCode='future')])
    rows=opening_sectors(j,rec)
    assert rows.iloc[0].portfolio_weight==1
    assert 'future' not in set(rows.sector) and rows.loc[rows.sector.eq('行业未覆盖'),'portfolio_weight'].item()==.6
    assert rows.benchmark_weight.isna().all()


def test_conditional_beta_and_gap_have_distinct_meaning():
    data=dict(market=b'date,benchmark_return,opening_beta,risk_free_return\n2026-11-04,0,1,0\n',
              sector=b'date,sector,portfolio_weight,benchmark_weight,portfolio_return,benchmark_return\n2026-11-04,a,1,1,0,0\n')
    r=dict(relative({'2026-11-04':.02},data))
    assert '相对初始贝塔的择时贡献' not in r and any('期初可得性未核验' in k for k in r)
    assert next(v for k,v in r.items() if '行业重构' in k)==pytest.approx(.02)
    assert abs(r['行业分解链接对账差额'])<1e-10

def test_archive_requires_prior_close_complete_calendar_and_unchanged_bytes(tmp_path):
    import hashlib
    rows=[dict(date_ms=pd.Timestamp(d,tz='UTC').value//1000000,close_price=v)
          for d,v in [('2026-11-03',100),('2026-11-04',101),('2026-11-05',99)]]
    name='raw_001.json'
    raw=json.dumps(dict(source='HITHINK_MCP',observed_at='2026-11-05T17:00:00+08:00',
        request=dict(tool='get_a_share_index_prices_historical',arguments=dict(thscode='000300.SH')),
        response=dict(structuredContent=dict(data=dict(item=rows))))).encode()
    (tmp_path/name).write_bytes(raw)
    manifest={name:hashlib.sha256(raw).hexdigest()}
    data, ref=index_returns(tmp_path,manifest,'000300.SH',['2026-11-04','2026-11-05'],'2026-11-03')
    assert ref['csv_sha256']==hashlib.sha256(data).hexdigest()
    assert pd.read_csv(__import__('io').BytesIO(data)).benchmark_return.tolist()==pytest.approx([.01,99/101-1])
    with pytest.raises(ValueError):index_returns(tmp_path,manifest,'000300.SH',['2026-11-05'],'2026-11-03')
    (tmp_path/name).write_bytes(raw+b' ')
    with pytest.raises(ValueError):index_returns(tmp_path,manifest,'000300.SH',['2026-11-04'],'2026-11-03')


def test_archived_old_model_text_is_read_only(tmp_path):
    import sqlite3
    from review_store import records,save
    report=cost_report(.01,-.02)
    report.update(schema='decision-review/v1', report_sha256=None)
    report['report_sha256']=review.digest({k:v for k,v in report.items() if k!='report_sha256'})
    report['model_commentary']=dict(status='UNREVIEWED',source_report_sha256=report['report_sha256'],
        notes=[dict(text='交易成本提高了本期净收益。',fact_ids=['cost_drag'])])
    db=tmp_path/'reviews.sqlite3'
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE reports(id TEXT PRIMARY KEY,saved_at_utc TEXT,body TEXT)')
        conn.execute('INSERT INTO reports VALUES(?,?,?)',(review.digest(report),'2026-12-09',json.dumps(report)))
    assert records(db)[0]['report']==report
    with pytest.raises(ValueError): save(db,report)

def beta_report(market):
    dates = ['2026-11-04', '2026-11-05']
    data = dict(metrics=pd.DataFrame([dict(account='a', net_return=.01, equity_cny=101,
                    transaction_cost_cny=0)]), overview_day=dates[1], execution_day=dates[0],
                signal_day='2026-11-03', stock_count=1, market_count=1,
                equity_history={dates[0]: {'a': 100}, dates[1]: {'a': 101}},
                contract={'sha256': 'a'*64}, execution={'capital_cny': 100},
                entry={'id': 'test', 'root': '/registered', 'continuous_journals': True})
    return review.replay_review(data, pd.DataFrame(), benchmark='test', inputs={'market': market.encode()})


@pytest.mark.parametrize('beta,expected,sign', [(1.5, .005, '正'), (.5, -.005, '负'),
                                               (1, 0, '零'), (None, None, None)])
def test_beta_fact_reaches_signed_report(beta, expected, sign, monkeypatch):
    from certalpha.stock_attribution import BETA_CHANGE, EXCESS, LABELS
    # A display-only edit must not change calculation, references or prose selection.
    monkeypatch.setitem(LABELS, BETA_CHANGE, '展示名称已更改')
    if beta is None:
        csv = 'date,benchmark_return\n2026-11-04,0\n2026-11-05,.01'
    else:
        csv = f'date,benchmark_return,opening_beta,risk_free_return\n2026-11-04,0,1,0\n2026-11-05,.01,{beta},0'
    report = beta_report(csv)
    facts = {f['id']: f for f in report['facts']}
    report['model_commentary'] = review.inquire_attribution(report)
    verify(report)
    note = next(n for n in report['model_commentary']['notes'] if EXCESS in n['fact_ids'])
    if expected is None:
        assert BETA_CHANGE not in facts and BETA_CHANGE not in note['fact_ids']
        assert '用户贝塔变动' not in note['text']
        assert any('待补每日事前贝塔' in s for s in report['attribution_limits'])
    else:
        assert facts[BETA_CHANGE]['value'] == pytest.approx(expected)
        assert facts['relative_market_gap']['value'] == pytest.approx(0, abs=1e-12)
        assert BETA_CHANGE in note['fact_ids']
        wording = f'用户贝塔变动的条件估算为{sign}（期初可得性未核验）'
        assert wording in note['text'] and wording in review.markdown(report)
        assert '择时贡献' not in note['text']


def test_incomplete_daily_beta_is_rejected():
    with pytest.raises(ValueError, match='每日事前贝塔'):
        beta_report('date,benchmark_return,opening_beta,risk_free_return\n2026-11-04,0,1,0\n2026-11-05,.01,,0')


def test_positional_archive_keeps_original_note_and_compares_by_metric(monkeypatch):
    from certalpha.stock_attribution import BETA_CHANGE, EXCESS, LABELS
    from copy import deepcopy
    from review_store import compare
    inputs = 'date,benchmark_return,opening_beta,risk_free_return\n2026-11-04,0,1,0\n2026-11-05,.01,1.5,0'
    old = deepcopy(beta_report(inputs))
    for n, f in enumerate(f for f in old['facts'] if f['id'].startswith('relative_')):
        f['id'] = f'relative_{n}'
    del old['report_sha256']
    review.finish(old)
    key = review.rule_id(['relative_1'])
    old['model_commentary'] = review.validate_commentary(json.dumps({'notes':[{'conclusion_id':key}]}), old)
    verify(old, archived=True)
    monkeypatch.setitem(LABELS, BETA_CHANGE, '新版贝塔显示名')
    monkeypatch.setitem(LABELS, EXCESS, '新版超额显示名')
    new = beta_report(inputs)
    diff = compare(old, new)
    assert diff['compatible']
    assert any(row['事实'] == '新版贝塔显示名' and row['变化'] == '未变化' for row in diff['rows'])
