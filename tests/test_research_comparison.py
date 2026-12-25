from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from certalpha import validation_study_metrics as study
from certalpha.portfolio_execution import run_portfolio_execution
from scripts.validation_study import proposals
from test_portfolio_execution_layer import _panel


def test_seeded_replay_and_denominators():
    archive = [dict(factor_id=str(i), expression='rank(close)') for i in range(6)]
    plan = dict(seeds=[42,137],budget=3)
    roster = proposals(plan,archive)
    assert roster == proposals(plan,archive)
    assert len({r['archive_id'] for r in roster if 'archive_id' in r}) == 6
    assert len(roster)==18
    for row in roster:
        row.update(status='generation_failed' if row['ordinal']==0 else 'screened',
                   canonical='same', validation={'n':20,'rankic':.01})
    totals = study.route_totals(roster,plan['seeds'],3)
    assert totals['routes']['llm']['attempts']==6
    assert totals['routes']['llm']['failed']==2
    assert totals['routes']['llm']['positive']==2
    assert totals['paired']['template']['ties']==2
    for bad in (roster[:-1],roster[:-1]+[roster[0]]):
        with pytest.raises(ValueError):
            study.route_totals(bad,plan['seeds'],3)
    with pytest.raises(ValueError):
        study.route_totals(roster,[42,42],3)


def test_live_proposals_isolate_agents_and_keep_failure():
    from types import SimpleNamespace
    agents = []
    class Fake:
        def propose(self,log,*,seq,prior_candidates,**kw):
            if seq==1:
                assert not prior_candidates
                raise RuntimeError('test')
            return SimpleNamespace(expression='rank(close)',params={'direction':-1})
    def factory():
        agents.append(Fake())
        return agents[-1]
    rows=proposals(dict(seeds=[42,137],budget=2),[],factory)
    llm=[r for r in rows if r['route']=='llm']
    assert len(agents)==2 and len(llm)==4
    assert llm[0]['error']=='RuntimeError' and llm[1]['direction']==-1


def test_common_mask_and_calendar_maturity():
    days=pd.bdate_range('2022-01-03',periods=35)
    x=pd.DataFrame(np.random.default_rng(4).normal(size=(35,30)),index=days)
    y=x.copy()
    y.iloc[0,0]=np.nan
    pair=study.paired_scores([x],y,x.notna())
    assert pd.isna(pair['baseline'].iloc[0,0])
    with pytest.raises(ValueError):
        study.paired_scores([x],y.iloc[:-1],x.notna())
    metrics,windows,_=study.paired_prediction(pair,x,5)
    assert metrics['baseline']['n']==30
    assert len(windows)==11 and windows[-1]['end']==str(days[-6].date())
    assert windows[0]['available']==str(days[24].date())
    assert windows[-1]['rankic']==pytest.approx(0)
    ic=pd.Series(1.,index=days)
    ic.iloc[2]=np.nan
    assert study.rolling(ic,5)[0]['n']==19
    assert study.rolling(ic.iloc[:24],5)==[]


def test_execution_rejects_incomparable_arms():
    s,p=_panel(70)
    a=run_portfolio_execution(s,p,corporate_actions=[],top_n=2,capital_cny=100000)
    b=run_portfolio_execution(-s,p,corporate_actions=[],top_n=2,capital_cny=100000)
    out=study.paired_execution(dict(baseline=a,augmented=b))
    assert out['baseline']['net']==pytest.approx(a['summary']['net_return'])
    assert set(out['augmented'])=={'net','turnover','drawdown','sharpe','journal'}
    bad=run_portfolio_execution(-s,p,corporate_actions=[],top_n=2,capital_cny=200000)
    with pytest.raises(ValueError):
        study.paired_execution(dict(baseline=a,augmented=bad))
    broken=deepcopy(b)
    broken['trade_journal']['daily'][2]['net_return']=10
    with pytest.raises(ValueError):
        study.paired_execution(dict(baseline=a,augmented=broken))


def test_execution_union_is_based_on_membership_and_keeps_real_gaps():
    from scripts.validation_study import execution_inputs
    _,panel=_panel(60)
    codes=panel['close'].columns
    panel.loc[panel.index[25]:,('universe_member',codes[0])]=False
    panel.loc[panel.index[25]:panel.index[-2],('universe_member',codes[1])]=False
    panel.loc[panel.index[24],('close',codes[1])]=np.nan
    test=panel.iloc[25:]
    selected,history,events=execution_inputs(panel,test,[dict(instrument=c) for c in codes])
    assert list(selected['close'].columns)==list(codes[1:])
    assert selected.index.equals(test.index) and len(history)==20
    assert pd.isna(history['close'].iloc[-1,0]) and len(events)==len(codes)-1
    panel.loc[panel.index[-1],('universe_member',codes[0])]=None
    with pytest.raises(ValueError,match='成分'):
        execution_inputs(panel,panel.iloc[25:],[])


def test_signal_retains_membership_and_original_audit():
    from scripts.validation_study import signal
    from certalpha.orchestrator import compile_expression
    from scripts.benchmark_routes import mk
    _,panel=_panel(40)
    panel.loc[panel.index[-2],('universe_member',panel['close'].columns[0])]=False
    panel.attrs['universe_coverage']=dict(daily=[{'membership_complete':True}])
    audit=deepcopy(panel.attrs)
    for expr in ['rank(close)','rank(slp(close,0.8))','rank(corr(close,open,5))']:
        expected=compile_expression(mk('test',expr,{},'test'), panel)(panel)
        out=signal(expr,panel)
        pd.testing.assert_frame_equal(out,expected)
        assert pd.isna(out.iloc[-2,0]) and panel.attrs==audit


def test_full_paired_report_and_no_future_target_selection(tmp_path):
    from scripts.validation_study import increment, signal
    s, panel = _panel(85)
    panel.attrs['universe_coverage'] = dict(membership_complete=True,source='SYNTHETIC_TEST_ONLY')
    test_start = str(panel.index[30].date())
    plan = dict(horizon=5,top_n=2,test_start=test_start,end=str(panel.index[-1].date()),
                costs='portfolio_execution@6.0.0')
    candidate = dict(expression='rank(close)',run='new',direction=1)
    base = signal('rank(open)',panel).loc[test_start:]
    row=increment(plan,panel,[],[base],candidate,tmp_path)
    assert len(row['windows'])==31
    assert row['arms']['baseline']['n']==50
    study.write_once(tmp_path/'row.json',row)
    assert all((tmp_path/name).exists() for name in row['files'])


def test_cash_warmup_does_not_shift_evaluation_or_hide_missing_rows(tmp_path):
    from scripts.validation_study import increment, signal
    _,panel=_panel(80)
    panel.attrs['universe_coverage'] = dict(membership_complete=True, source='SYNTHETIC_TEST_ONLY')
    start=str(panel.index[30].date())
    plan=dict(horizon=5,top_n=2,test_start=start,end=str(panel.index[-1].date()),
              costs='portfolio_execution@6.0.0', cash_warmup=True)
    c=dict(expression='rank(close)',run='cash',direction=1)
    base=signal('rank(open)',panel).loc[start:]
    missing=panel.copy()
    missing.loc[panel.index[15],('volume',panel['close'].columns[0])]=np.nan
    with pytest.raises(ValueError,match='无明确停牌'):
        increment(plan,missing,[],[base],c,tmp_path)
    row=increment(plan,panel,[],[base],c,tmp_path)
    assert row['arms']['baseline']['n']==45
    import json
    ledger=json.loads((tmp_path/'cash-baseline.json').read_bytes())['trade_journal']
    assert ledger['dates'][19]==start and all(t['date']>start for t in ledger['trades'])
    assert all(d['equity_cents']==ledger['initial_cash_cents'] for d in ledger['daily'][:20])


def test_incomplete_study_is_visible_and_never_ranked(tmp_path):
    folder=tmp_path/'certalpha_runs/validation_studies/id'
    folder.mkdir(parents=True)
    assert study.studies(tmp_path)[0]['error']
    (folder/'seal.json').write_text('{"plan.json":"junk"}')
    (folder/'plan.json').write_text('{}')
    assert study.studies(tmp_path)[0]['error']


def test_study_seal_binds_attempts_and_both_ledgers(tmp_path):
    folder=tmp_path/'certalpha_runs/validation_studies/id'
    folder.mkdir(parents=True)
    plan=dict(schema='development-comparison/v1',seeds=[5,9],budget=1,candidates=[dict(run='x')])
    rows=proposals(plan,[dict(factor_id=i,expression='rank(close)') for i in range(2)])
    attempts=[dict(proposal=study.content_hash(x),status='rejected') for x in rows]
    files={name:study.write_once(folder/name,{}) for name in ('x-baseline.json','x-augmented.json')}
    arms={k:dict(rankic=.1,icir=.02,net=0,sharpe=None,drawdown=.03,turnover=1) for k in study.ARMS}
    result=dict(plan=study.content_hash(plan),roster=study.content_hash(rows),attempts=attempts,data={},
                increments=[dict(run='x',status='computed',files=files,arms=arms)])
    seal={name:study.write_once(folder/name,obj) for name,obj in
          [('plan.json',plan),('roster.json',rows),('results.json',result)]}
    study.write_once(folder/'seal.json',seal)
    assert study.studies(tmp_path)[0]['increments'][0]['delta']['sharpe'] is None
    (folder/'x-augmented.json').write_bytes(b'changed')
    assert study.studies(tmp_path)[0]['error']
