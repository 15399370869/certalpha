"""Regressions for the six P1 multi-factor issues. No live account or data writes."""
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from certalpha import multifactor_diagnostics as diag, multifactor_synth as synth
from certalpha.multifactor_contract import FlatSignal, definition_hash
from certalpha.paper_account_management import bind_sources
from certalpha.paper_trading import PaperTrading, signal
from certalpha.pool_admission import annotate
from test_multifactor_synth import _mock_tradability_evidence
from test_portfolio_execution_layer import _panel


def market(days=37, count=24):
    dates = pd.bdate_range('2024-01-02', periods=days)
    codes = [f'{i:06}' for i in range(1, count+1)]
    close = pd.DataFrame(np.tile(np.arange(1., count+1), (days, 1)), index=dates, columns=codes)
    yes = close.gt(0)
    data = pd.concat(dict(close=close, open=close.copy(), amount=close*1e8, total_mv=close*1e9,
                          industry=close*0+1, is_listed=yes, is_delisted=~yes, universe_member=yes,
                          has_market_row=yes, adjustment_factor=close*0+1), axis=1)
    return SimpleNamespace(data=data, field=lambda f: data[f], metadata={"query_hash":"same"})


def request():
    return dict(factors=[dict(expression='close', weight=1.)], top_n=5,
                horizon=5, rebalance_days=5, start='2024-01-02', end='2024-04-01', max_dates=3)


def test_latest_mature_exact_exit_and_cache_revision(tmp_path, monkeypatch):
    pit = market(36)
    dates = pit.data.index
    monkeypatch.setattr(diag, 'CACHE_DIR', tmp_path)
    monkeypatch.setattr(diag, 'get_panel', lambda **kw: pit)
    pit.data.loc[dates[5], ('close','000001')] = 1.1
    pit.data.loc[dates[6], ('close','000001')] = .9
    rb = str(dates[0].date())
    assert synth.build_forward_returns(pit.field('close'), pit.field('open'), 5, rb).iloc[0] == pytest.approx(.1)
    assert synth.build_forward_returns(pit.field('close').iloc[:5], pit.field('open').iloc[:5], 5, rb).empty
    p = request()
    first = diag.calculate(p, use_cache=True)
    w = first['window']
    assert (w['start'], w['end'], w['last_exit']) == tuple(str(dates[i].date()) for i in (20, 30, 35))
    assert first['exposure']['date'] == str(dates[-1].date())
    diag.save_cached(first['cache_key'], first)
    assert diag.calculate(p, use_cache=True)['cache_hit']
    pit.data.loc[dates[30], ('close', '000001')] = 40.
    revised = diag.calculate(p, use_cache=True)
    assert not revised['cache_hit'] and revised['cache_key'] != first['cache_key']
    assert revised['target_snapshots'][-1]['targets'][0]['instrument'] == '000001'
    pit = market(41)
    updated = diag.calculate(p, use_cache=True)
    assert updated['window']['end'] == str(dates[35].date())
    assert updated['cache_key'] != revised['cache_key']
    assert diag.calculate(dict(p, max_dates=None))['window']['n_dates'] == 8


def test_direction_cache_both_paths_and_tradability_boundary(tmp_path, monkeypatch):
    pit = market(9)
    dates, codes = pit.data.index, list(pit.field('close').columns)
    rb = str(dates[3].date())
    def loader(**kw):
        return dict(panel=pit.data.loc[:rb], close=pit.field('close'), open_=pit.field('open'),
                    codes=codes, rebalance_date=rb, signal_date_exists=True,
                    universe_mask=pd.Series(True,index=codes), pit_query_hash='abc12345',
                    tradability_evidence=_mock_tradability_evidence(dates,codes,rb))
    observed = []
    select = synth._filter_stocks
    def capture(*args):
        weights = select(*args)
        observed.append(weights.index[0])
        return weights
    monkeypatch.setattr(synth, '_filter_stocks', capture)
    cache = synth.FactorValueCache(tmp_path)
    assert cache.root != tmp_path
    for direction in (1,-1,1):
        spec = synth.MultifactorSpec(factors=[dict(factor_id='x', expression='close', direction=direction)],
                                     warmup_dates=0, top_n=1)
        out = synth.synth_backtest(spec, [rb], pit_loader_func=loader, cache=cache)
        assert out['status'] == 'BLOCKED' and out['error_class'] == 'CONTRACT_GUARD_BLOCKED'
        single = synth.compute_single_factor(cache, pit.data.loc[:rb], 'x', 'close', direction, rb)
        assert single.idxmax() == observed[-1]
    assert observed == [codes[-1],codes[0],codes[-1]]
    assert out["cached_hits"] == 1


@pytest.mark.parametrize("factor", [
    dict(factor_id='a', expression='open'), dict(factor_id='b', expression='( close )'),
    dict(factor_id='b', expression='open', weight=np.inf),
    dict(factor_id='b', expression='open', weight=np.nan),
    dict(factor_id='b', expression='open', direction=-1, params={'direction':1}),
])
def test_invalid_combinations(factor):
    factors = [dict(factor_id='a', expression='close'), factor]
    with pytest.raises(ValueError):
        synth.MultifactorSpec(factors=factors)
    with pytest.raises(ValueError):
        diag.checked_parameters({'factors':factors})


def test_cancellation_never_selects_on_roundoff(monkeypatch):
    pit = market(count=300)
    monkeypatch.setattr(diag, 'get_panel', lambda **kw: pit)
    p = request()
    p['factors'] = [dict(expression=e, weight=.5) for e in ('close','-close')]
    with pytest.raises(FlatSignal):
        diag.calculate(p)
    with pytest.raises(FlatSignal):
        signal(pit.data, p['factors'])
    v = pit.field('close').iloc[-1]
    mask = v.gt(0)
    s = synth.ranked_composite([v,-v], [.5,.5], mask)
    with pytest.raises(FlatSignal):
        synth._filter_stocks(s, mask, 5)
    assert np.isnan(diag.rank_ic(s, v))


def test_bound_sources_eligibility_signed_params_and_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setattr('certalpha.paper_trading.fingerprint',lambda:'test')
    src = dict(id='f', expression='close', params=dict(direction=-1,window=5))
    row = dict(runId='r', factor=src, research_verdict='prescreen_passed')
    ref = dict(runId='r',expression='close',definition_sha256=definition_hash(src))
    req = dict(factors=[dict(expression='close',weight=1.)],sources=[ref],top_n=3)
    history = tmp_path/'history.jsonl'
    history.write_text(json.dumps(row))
    bound = bind_sources(req,history)
    _, panel = _panel(80, 8)
    store = PaperTrading(tmp_path/'paper.sqlite3')
    contract = store.create(bound,panel,[])['contract']
    assert contract['factors'][0]['params'] == src['params']
    assert contract['research_sources'][0]['direction'] == -1
    assert signal(panel,contract['factors']).iloc[-1].idxmax() == '000001'
    assert contract['source_mode'] == 'research'
    with pytest.raises(ValueError):
        store.create(req,panel,[])
    for bad in (dict(req,factors=req['factors']+[dict(expression='volume')]),
                dict(req,sources=[dict(ref,direction=1)]),
                dict(req,sources=[dict(ref,definition_sha256='tampered')]),
                dict(req,source_mode='research',sources=[])):
        with pytest.raises(ValueError):
            bind_sources(bad,history)
    for change in (dict(research_verdict='rejected'),dict(multifactor_admissible=False),
                   dict(direction_check='conflict'),dict(research_verdict='not_evaluated')):
        bad = dict(row,**change)
        history.write_text(json.dumps(bad))
        assert not annotate(bad)['multifactor_admissible']
        with pytest.raises(ValueError):
            bind_sources(req,history)
    assert len(store.listing()) == 1


def test_job_restoration_revalidates_actual_market(tmp_path, monkeypatch):
    class Immediate:
        def __init__(self, target, args, daemon):
            self.run = lambda: target(*args)

        def start(self):
            self.run()

    pit = market()
    monkeypatch.setattr(diag, 'threading', SimpleNamespace(Thread=Immediate))
    monkeypatch.setattr(diag, '_JOBS', {})
    monkeypatch.setattr(diag, 'CACHE_DIR', tmp_path)
    monkeypatch.setattr(diag, 'get_panel', lambda **kw: pit)
    payload = request()
    diag.save_cached(diag.payload_hash(payload), {"window": {"end":"2020-01-01"}})
    job = diag.start_job(payload)['jobId']
    first = diag.get_job(job)
    assert first['status'] == 'done' and not first['cached']
    assert diag.get_job(diag.start_job(payload)['jobId'])['cached']
    pit = market(41)
    latest = diag.get_job(diag.start_job(payload)['jobId'])
    assert not latest['cached']
    assert latest['result']['window']['end'] > first['result']['window']['end']
    assert diag.get_job(job) == first


def test_oos_guard_exactly_five_sessions(monkeypatch):
    dates = market(6)
    rb = str(dates.data.index[0].date())
    spec = synth.MultifactorSpec(factors=[dict(factor_id='x',expression='close')], label_horizon=5)
    monkeypatch.setattr('certalpha.pit_data.get_panel', lambda **kw: dates)
    monkeypatch.setattr(synth, 'synth_backtest', lambda **kw: dict(status="BLOCKED", reached=True))
    assert synth.oos_replay(spec,[rb],rb)['reached']
    dates = market(5)
    blocked = synth.oos_replay(spec,[rb],rb)
    assert blocked['required_days'] == 5 and blocked['available_days_after'] == 4
    assert 'reached' not in blocked
