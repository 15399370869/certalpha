from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from certalpha.evaluation_protocol import content_hash
from certalpha.statistical_validation import InferencePolicy, hac_mean, evaluate_campaign, statistical_report
from certalpha.trade_journal import validate_journal, export_csv
from certalpha.portfolio_execution import run_portfolio_execution, safe_portfolio_execution
from certalpha.prescreen import monotonicity_permutation_pvalue
from certalpha.fullcheck import full_check, deflated_sharpe

spec = importlib.util.spec_from_file_location('portfolio_fixture', Path(__file__).with_name('test_portfolio_execution_layer.py'))
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)

def test_hac_matches_matrix_sandwich_and_preserves_time():
    from scipy.linalg import toeplitz
    x = np.random.default_rng(93).normal(.02, .06, 200)
    policy = InferencePolicy(horizon=5, lag=7)
    out = hac_mean(x, direction=1, policy=policy)
    design = np.ones((len(x),1))
    bread = np.linalg.pinv(design)
    residual = x - (design @ (bread @ x))
    weights = toeplitz(np.maximum(1-np.arange(len(x))/8,0))
    sandwich = bread @ (np.outer(residual,residual)*weights) @ bread.T
    assert out['se_hac'] == pytest.approx(np.sqrt(sandwich[0,0]), rel=1e-12)
    x[30:35] = np.nan
    missing = hac_mean(x, direction=1, policy=policy)
    assert missing['calendar_rows'] == 200 and missing['n'] == 195
    assert missing['se_hac'] != hac_mean(x[np.isfinite(x)], direction=1, policy=policy)['se_hac']

def test_direction_overlap_and_constant_fail_closed():
    x = np.random.default_rng(14).normal(-.05,.04,300)
    assert hac_mean(x, direction=-1, policy=InferencePolicy())['status'] == 'pass'
    assert hac_mean(x, direction=1, policy=InferencePolicy())['status'] == 'fail'
    assert hac_mean(x, direction=None, policy=InferencePolicy())['status'] == 'insufficient'
    assert hac_mean(np.ones(300), direction=1, policy=InferencePolicy())['status'] == 'insufficient'
    with pytest.raises(ValueError): InferencePolicy(horizon=10, lag=4)

def test_monotonicity_exact_ranks_ties_and_no_zero_mc():
    assert monotonicity_permutation_pvalue([1,2,3,4,1000]) == pytest.approx(2/120)
    assert monotonicity_permutation_pvalue([1,2,3,4,5]) == monotonicity_permutation_pvalue([1,2,3,4,1000])
    assert monotonicity_permutation_pvalue([1,np.nan,3]) is None
    assert monotonicity_permutation_pvalue(range(10), n_perm=9) >= .1
    assert monotonicity_permutation_pvalue([1,1,1]) == 1

@pytest.fixture
def portfolio():
    s, p = fixture._panel(90)
    # Force rotations to exercise both directions, fees, and no-fill days.
    s.iloc[20:40] = -s.iloc[20:40]
    return run_portfolio_execution(s,p,corporate_actions=[],top_n=2,capital_cny=100000)

def test_prospective_search_includes_rejected_trials_and_blocks_gaps(portfolio, tmp_path):
    import json
    from certalpha.prescreen_search import register, observe, campaign
    ledger = portfolio['trade_journal']
    ic = pd.Series(np.random.default_rng(39).normal(.02, .05, len(ledger['dates'])),
                   index=pd.to_datetime(ledger['dates']))
    scope = dict(pool='hs300')
    first = register(tmp_path/'a', scope, 'rank(close)', dict(direction=-1))
    obs = observe(ic, ledger)
    assert not campaign(tmp_path/'a', first, obs, ledger)[0]
    second = register(tmp_path/'b', scope, 'rank(open)', dict(direction=1))
    assert first['candidate_ids'] == ['a'] and second['candidate_ids'] == ['a','b']
    assert '证据不完整' in campaign(tmp_path/'b', second, obs, ledger)[1]
    path = tmp_path/'a'/'report_snapshot.json'
    old = dict(runId='a', status='rejected', search_registration=first,
               search_observation=obs, portfolio_execution=portfolio)
    path.write_text(json.dumps(old), encoding='utf8')
    cohort, gap = campaign(tmp_path/'b', second, observe(-ic, ledger), ledger)
    assert not gap and cohort['records']['a']['direction'] == -1
    stats = statistical_report(-ic, direction=1, policy=InferencePolicy(), journal=ledger, **cohort)
    assert stats['fdr']['n_candidates'] == 2 and stats['bonferroni']['n_candidates'] == 2
    assert stats['formal_verdict'] == 'insufficient'
    assert 'ic_dates' in campaign(tmp_path/'b', second, observe(ic.iloc[1:], ledger), ledger)[1]
    old['search_registration']['candidate']['direction'] = 1
    path.write_text(json.dumps(old), encoding='utf8')
    assert '指纹' in campaign(tmp_path/'b', second, obs, ledger)[1]
    with pytest.raises(ValueError):
        register(tmp_path/'b', scope, 'rank(close)', dict(direction=1))


def test_matching_price_index_requires_every_session(portfolio, tmp_path, monkeypatch):
    from certalpha import portfolio_evaluation as pe
    monkeypatch.setattr(pe, 'INDEX_DIR', tmp_path)
    days = [portfolio['date_start'], *portfolio['trade_journal']['dates']]
    frame = pd.DataFrame(dict(Indexcd='000300', Idxtrd01=days, Idxtrd05=np.linspace(100, 120, len(days))))
    path = tmp_path / (days[0][:4] + '_p000.parquet')
    frame.to_parquet(path)
    data = dict(source='CSMAR test', universe='hs300', universe_type='point_in_time', asof_rule='after_close')
    snap = dict(kind='prescreen', data=data, portfolio_execution=portfolio,
                factor=dict(universe='hs300', data_source='csmar'))
    historic = pe.evaluate_snapshot(snap)
    assert historic['benchmark']['match'] == 'historical'
    assert historic['groups']['returns']['benchmark_return']['value'] == pytest.approx(.20)
    frozen = pe.index_inputs(data, portfolio)
    for invalid in (frame.iloc[1:], frame.drop(5), pd.concat([frame,frame.iloc[4:5]]), frame.replace(100,0)):
        invalid.to_parquet(path)
        assert 'benchmark_gap' in pe.index_inputs(data, portfolio)
    assert pe.evaluate_snapshot(dict(snap, evaluation_inputs=frozen))['benchmark']['match'] == 'at_run'
    assert pe.index_inputs(dict(data, universe='all'), portfolio) == {}


def test_search_checks_realized_trading_design(tmp_path):
    from certalpha.prescreen_search import register, observe, campaign
    from certalpha.trading_design import chat_parameters
    params = chat_parameters(-1)
    design = params['trading_design']
    design['selection']['top_n'] = 2
    s, p = fixture._panel(90)
    port = run_portfolio_execution(-s, p, corporate_actions=[], trading_design=design)
    ledger = port['trade_journal']
    obs = observe(pd.Series(np.arange(len(s)), index=s.index), ledger)
    first = register(tmp_path/'a', {}, 'rank(close)', params)
    assert '1 个候选' in campaign(tmp_path/'a', first, obs, ledger)[1]
    design['selection']['top_n'] = 3
    wrong = register(tmp_path/'b', {'pool': 'other'}, 'rank(close)', params)
    assert '交易设计' in campaign(tmp_path/'b', wrong, obs, ledger)[1]


def test_journal_conservation_costs_and_total_return(portfolio):
    j = portfolio['trade_journal']
    net = validate_journal(j)
    assert np.prod(1+np.array(net))-1 == pytest.approx(portfolio['summary']['net_return'])
    assert sum(r['commission_cents'] for r in j['daily']) /100 == pytest.approx(portfolio['cost_detail']['commission_cny'])
    assert {r['side'] for r in j['trades']} == {'BUY','SELL'}
    assert any(r['fill_count'] == 0 for r in j['daily'])
    assert export_csv(j,'trades').startswith(b'\xef\xbb\xbf')
    assert b"'000" in export_csv(j,'trades')
    assert statistical_report(np.arange(89)/100,direction=1,policy=InferencePolicy(),journal=j)['net_return']['return_kind'].startswith('long_only')

@pytest.mark.parametrize('tamper', ['daily','cash','fill','position','return_kind'])
def test_rehashed_tampering_cannot_bypass_replay(portfolio, tamper):
    j = deepcopy(portfolio['trade_journal'])
    if tamper == 'daily': j['daily'][-1]['net_return'] += .01
    if tamper == 'cash': j['days'][-1]['cash_row']['end_cents'] += 1
    if tamper == 'position': j['days'][-1]['positions_end']['000001'] = 999999
    if tamper == 'return_kind': j['return_kind'] = 'long_short_simulated_net'
    if tamper == 'fill': next(d for d in j['days'] if d['fills'])['fills'][0]['fill_qty'] += 100
    j['sha256'] = content_hash({k:v for k,v in j.items() if k != 'sha256'})
    with pytest.raises(ValueError): validate_journal(j)

def test_incomplete_campaign_and_unknown_delisting_block(portfolio):
    dates = portfolio['trade_journal']['dates']
    roster = {'candidate_ids':['a','failed_candidate'],'dates':dates,'campaign_id':'x',
              **{k:'hash' for k in ('protocol_hash','data_hash','cost_hash','universe_hash')}}
    roster['sha256'] = content_hash(roster)
    out = evaluate_campaign(roster, {'a':{}},target='a',policy=InferencePolicy())
    assert all(v['status'] == 'insufficient' for v in out.values())
    s,p = fixture._panel()
    p.loc[p.index[10],('is_delisted','000001')] = np.nan
    assert safe_portfolio_execution(s,p,corporate_actions=[])['status'] == 'INSUFFICIENT_EXECUTION_EVIDENCE'

def test_ic_dsr_cannot_pass_formal_gate():
    rng = np.random.default_rng(42)
    f = pd.DataFrame(rng.normal(size=(150,20)))
    out = full_check(f, f + rng.normal(scale=.1,size=f.shape), n_trials=5, trials_icir_series=[.1,.2,.3,.4,.5])
    assert out['gates']['dsr_ok'] == 'inconclusive'
    assert out['dsr']['probability'] is None
    with pytest.raises(ValueError):
        deflated_sharpe(pd.Series(rng.normal(size=100)),10,trials_sharpe_series=[.1,.2,.3,.4,.5])

def test_complete_configuration_campaign_and_survivor_rejection():
    s,p = fixture._panel(90)
    ids = [f'config{i}' for i in range(1,6)]
    journals = {ident:run_portfolio_execution(s,p,corporate_actions=[],top_n=i,
                capital_cny=100000)['trade_journal'] for i,ident in enumerate(ids,1)}
    first = journals[ids[0]]
    roster = {'candidate_ids':ids, 'dates':first['dates'], 'campaign_id':'synthetic_config_control',
              **{k:first['identity'][k] for k in ('protocol_hash','data_hash','cost_hash','universe_hash')}}
    roster['sha256'] = content_hash(roster)
    rng = np.random.default_rng(4)
    records = {ident:{'roster_sha256':roster['sha256'],'dates':roster['dates'], 'direction':1,
               'ic_series':rng.normal(.01,.1,len(roster['dates'])).tolist(),
               'journal':journals[ident],'net_returns':validate_journal(journals[ident])} for ident in ids}
    out = evaluate_campaign(roster,records,target=ids[0],policy=InferencePolicy(bootstrap_draws=49))
    assert out['fdr']['status'] == 'computed'
    assert out['bonferroni']['p_adjusted'] == pytest.approx(
        min(1, out['fdr']['pvalues'][ids[0]] * len(ids)))
    assert out['dsr']['status'] == 'computed'
    assert out['pbo']['status'] == 'computed'
    assert out['reality_check']['status'] == 'computed'
    del records[ids[-1]]
    assert all(v['status'] == 'insufficient' for v in evaluate_campaign(roster,records,
        target=ids[0],policy=InferencePolicy()).values())

def test_fractional_action_preserves_prefix_without_performance_claim():
    s,p = fixture._panel(90)
    out = safe_portfolio_execution(s,p,corporate_actions=[{'ex_date':str(p.index[70].date()),
        'instrument':'000001','split_numerator':13,'split_denominator':997}],top_n=1,capital_cny=100000)
    assert out['status'] == 'INSUFFICIENT_EXECUTION_EVIDENCE'
    j = out['trade_journal']
    assert j['complete'] is False and len(j['daily']) == 69
    validate_journal(j)
    report = statistical_report(np.arange(89)/100,direction=1,policy=InferencePolicy(),journal=j)
    assert report['net_return']['status'] == 'insufficient'

def test_journal_api_pagination_export_and_integrity(tmp_path, monkeypatch, portfolio):
    import io, json
    from scripts import workspace_server as server
    monkeypatch.setattr(server, 'WORKDIR', tmp_path)
    run = tmp_path / 'journal-test'
    run.mkdir()
    snap = run / 'report_snapshot.json'
    snap.write_text(json.dumps({'portfolio_execution':portfolio}),encoding='utf-8')
    class Request:
        path = '/api/workspace/runs/journal-test/journal?table=trades'
        wfile = io.BytesIO()
        def _json(self, obj, code=200): self.payload, self.code = obj, code
        def send_response(self, code): self.code = code
        def send_header(self, key, value): pass
        def end_headers(self): pass
    req = Request()
    server.Handler._api_get(req, req.path.split('?')[0], req.path.split('?')[1])
    assert req.code == 200 and req.payload['status'] == 'available'
    assert len(req.payload['rows']) <= 100
    req.path += '&format=csv'
    server.Handler._api_get(req, req.path.split('?')[0], req.path.split('?')[1])
    assert req.wfile.getvalue() == export_csv(portfolio['trade_journal'],'trades')
    bad = deepcopy(portfolio)
    bad['trade_journal']['daily'][0]['net_return'] = .9
    snap.write_text(json.dumps({'portfolio_execution':bad}),encoding='utf-8')
    server.Handler._api_get(req, req.path.split('?')[0], req.path.split('?')[1])
    assert req.code == 422
