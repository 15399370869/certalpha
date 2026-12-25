import copy
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from certalpha import history_forward_validation as h
from certalpha.evaluation_protocol import content_hash
from test_portfolio_execution_layer import _panel as base_panel


def _panel(*args):
    scores, panel = base_panel(*args)
    panel.attrs['universe_coverage'] = {'membership_complete': True, 'source': 'SYNTHETIC_TEST_ONLY'}
    return scores, panel


@pytest.fixture
def env(tmp_path, monkeypatch):
    sessions = pd.bdate_range('2022-01-03', periods=80).strftime('%Y-%m-%d').tolist()
    cal = dict(sessions=sessions, sources={'synthetic': {}}, coverage_start=sessions[0], coverage_end=sessions[-1])
    cal['sha256'] = content_hash(cal)
    monkeypatch.setattr(h, 'calendar', lambda: cal)
    monkeypatch.setattr(h, 'protected_windows', lambda: [('2023-08-08', '2024-12-31')])
    monkeypatch.setattr(h, 'clock', lambda: datetime(2022, 3, 1, 16, tzinfo=ZoneInfo('Asia/Shanghai')))
    monkeypatch.setattr(h, 'code_hash', lambda: 'test-code')
    monkeypatch.setattr(h, 'register_trial', lambda *args: 1)
    design = dict(schema='trading-design/v1', label_horizon_days=5, expected_holding_days=5,
                  rebalance_days=5, signal_update_days=1, smoothing={'method': 'none', 'window': 1},
                  buffer={'method': 'none'}, cost_assumption_ref='portfolio_execution@6.0.0')
    s = dict(runId='ws_test', factor=dict(name='test', expression='rank(close)', direction=-1,
                                         universe='all', params={'trading_design': design}),
             data={'start': '2021-12-01', 'end': '2021-12-31', 'source': 'CSMAR',
                   'adjustment': 'csmar_total_return', 'asof_rule': 'after_close'})
    p = tmp_path / 'ws_test' / 'report_snapshot.json'
    p.parent.mkdir(); p.write_text(json.dumps(s), encoding='utf8')
    return tmp_path, s, cal


def request(mode='replay', key='request001'):
    return dict(mode=mode, request_id=key, **({'start': '2022-02-01', 'end': '2022-02-28'} if mode == 'replay' else {}))


def test_read_only_precheck_does_not_open_trial_store(env):
    root, s, c = env
    p = h.precheck(root, 'ws_test')
    assert not p['blockers'] and p['binding']['direction'] == -1
    assert p['replay_earliest'] == c['sessions'][10]
    assert h.Store(root).view('ws_test') == []
    assert not (root / 'history_forward').exists()


def test_idempotency_binding_and_row_isolation(env):
    root, s, c = env
    store = h.Store(root)
    a = store.create('ws_test', request(), launch=False)
    assert store.create('ws_test', request(), launch=False)['id'] == a['id']
    assert len(store.view('ws_test')) == 1
    assert a['contract']['expression'] == s['factor']['expression']
    assert a['contract']['direction'] == -1
    with pytest.raises(ValueError, match='不同参数'):
        store.create('ws_test', {**request(), 'end': '2022-02-25'}, launch=False)
    with pytest.raises(ValueError, match='不存在'):
        store.view('other', a['id'])
    with pytest.raises(ValueError, match='不接受'):
        store.create('ws_test', {**request(), 'expression': 'close'}, launch=False)
    with pytest.raises(ValueError):
        h.source(root, '../ws_test')


@pytest.mark.parametrize('field', ['direction', 'params', 'expression'])
def test_missing_original_identity_is_blocked(env, field):
    root, s, c = env
    del s['factor'][field]
    (root / 'ws_test/report_snapshot.json').write_text(json.dumps(s), encoding='utf8')
    assert h.precheck(root, 'ws_test')['blockers']
    with pytest.raises(ValueError):
        h.Store(root).create('ws_test', request(), launch=False)


@pytest.mark.parametrize('expr', ['delay(close,-1)', 'ts_mean(close,0)', 'corr(close,volume,253)', 'delay(close,1+1)'])
def test_future_or_unbounded_windows_blocked(env, expr):
    _, s, _ = env
    s['factor']['expression'] = expr
    with pytest.raises(ValueError, match='时间算子'):
        h.binding(s, 'sha')


def test_chronology_and_sealed_gate(env, monkeypatch):
    root, _, _ = env
    with pytest.raises(ValueError, match='日期'):
        h.Store(root).create('ws_test', {**request(), 'start': '2022-01-04'}, launch=False)
    monkeypatch.setattr(h, 'protected_windows', lambda: [('2022-02-02', '2022-02-10')])
    with pytest.raises(ValueError, match='封存'):
        h.Store(root).create('ws_test', request(), launch=False)


def contract(env, mode='replay'):
    root, _, _ = env
    t = h.Store(root).create('ws_test', request(mode), launch=False)
    return t['contract']


def small_contract(env):
    c = contract(env)
    c['execution']['top_n'] = 2
    return c


def test_replay_runs_real_execution_with_frozen_negative_direction(env):
    c = small_contract(env)
    _, panel = _panel(45)
    result, scores = h.evaluate(c, panel, [], c['end'])
    assert result['execution']['status'] == 'COMPUTED'
    assert result['forward_days'] == 0
    assert result['evidence_class'] == 'SUBSEQUENT_WINDOW_DIAGNOSTIC'
    assert result['prediction']['valid_days'] > 0
    assert result['prediction']['investment_signal_supported'] is None
    assert scores.iloc[0, 0] > scores.iloc[0, -1]
    assert result['execution']['summary']['commission'] > 0


@pytest.mark.parametrize('problem', ['date', 'price', 'state', 'limit', 'signal', 'universe'])
def test_data_gaps_abort_without_nav(env, problem):
    c = small_contract(env)
    _, panel = _panel(45)
    if problem == 'date': panel = panel.drop(pd.Timestamp('2022-02-03'))
    elif problem == 'price': panel.loc['2022-02-03', ('close', '000001')] = np.nan
    elif problem == 'state': panel.loc['2022-02-03', ('is_suspended', '000001')] = None
    elif problem == 'limit': panel.loc['2022-02-03', ('limit_status_known', '000001')] = False
    elif problem == 'signal': c['expression'] = 'close / (close-close)'
    elif problem == 'universe': panel.attrs['universe_coverage'] = {}
    with pytest.raises(ValueError, match='gap'):
        h.evaluate(c, panel, [], c['end'])


def test_forward_registers_next_day_no_historical_replay(env):
    c = contract(env, 'prospective')
    assert c['start'] == '2022-03-02'
    with pytest.raises(ValueError, match='回填'):
        h.Store(env[0]).create('ws_test', {**request('prospective', 'request002'), 'start': '2022-02-01'}, launch=False)


def test_cancel_and_error_survive_store_reopen(env, monkeypatch):
    store = h.Store(env[0])
    t = store.create('ws_test', request(), launch=False)
    assert store.cancel('ws_test', t['id'])['state'] == 'CANCELLED'
    assert h.Store(env[0]).view('ws_test', t['id'])['state'] == 'CANCELLED'
    with pytest.raises(ValueError, match='终止'):
        store.launch('ws_test', t['id'])
    t = store.create('ws_test', request(key='request002'), launch=False)
    def bad(*args): raise ValueError('data_gap date=2022-02-02 security=000001 field=close')
    monkeypatch.setattr(h, 'inputs', bad)
    h.worker(env[0], 'ws_test', t['id'])
    t = store.view('ws_test', t['id'])
    assert t['state'] == 'FAILED' and t['result'] is None
    assert 'security=000001' in t['events'][-1]['reason']
    assert t['events'][-1]['failure_stage'] == 'data'


def test_auto_advance_requires_opt_in_and_only_today(env, monkeypatch):
    root, _, _ = env
    store = h.Store(root)
    store.create('ws_test', request('prospective'), launch=False)
    active = store.create('ws_test', dict(request('prospective','autotest01'), auto_advance=True), launch=False)
    with pytest.raises(ValueError):
        store.create('ws_test',dict(request(),auto_advance=True),launch=False)
    launches = []
    monkeypatch.setattr(h.Store,'launch',lambda self,r,i: launches.append(i))
    assert not store.advance_due()
    monkeypatch.setattr(h,'clock',lambda: datetime(2022,3,2,16,29,tzinfo=ZoneInfo('Asia/Shanghai')))
    assert not store.advance_due()
    monkeypatch.setattr(h,'clock',lambda: datetime(2022,3,2,16,30,tzinfo=ZoneInfo('Asia/Shanghai')))
    assert store.advance_due()==launches==[active['id']]
    with store.db() as db:
        db.execute('INSERT INTO captures VALUES(?,?,?,?,?,?)',(active['id'],'2022-03-02',b'',b'','[]','{}'))
    assert not store.advance_due()


def test_forward_same_day_seals_and_missed_day_aborts(env, monkeypatch):
    root, s, cal = env
    s['portfolio_execution'] = {'execution': {'top_n': 2}}
    (root / 'ws_test/report_snapshot.json').write_text(json.dumps(s), encoding='utf8')
    t = h.Store(root).create('ws_test', request('prospective'), launch=False)
    _, full = _panel(60)
    monkeypatch.setattr(h, 'inputs', lambda c, end: (full.loc[:end], [], {'source': 'synthetic'}))
    monkeypatch.setattr(h, 'clock', lambda: datetime(2022, 3, 2, 16, tzinfo=ZoneInfo('Asia/Shanghai')))
    h.worker(root, 'ws_test', t['id'])
    out = h.Store(root).view('ws_test', t['id'])
    assert out['state'] == 'OBSERVING', out['events']
    assert out['result']['forward_days'] == 1 and out['result']['execution'] is None
    monkeypatch.setattr(h, 'clock', lambda: datetime(2022, 3, 3, 16, tzinfo=ZoneInfo('Asia/Shanghai')))
    h.worker(root, 'ws_test', t['id'])
    out = h.Store(root).view('ws_test', t['id'])
    assert out['state'] == 'OBSERVING', out['events']
    assert out['result']['forward_days'] == 2
    monkeypatch.setattr(h, 'clock', lambda: datetime(2022, 3, 7, 16, tzinfo=ZoneInfo('Asia/Shanghai')))
    h.worker(root, 'ws_test', t['id'])
    out = h.Store(root).view('ws_test', t['id'])
    assert out['state'] == 'FAILED' and 'forward_capture_gap' in out['events'][-1]['reason']
    assert out['result']['forward_days'] == 2


def test_service_restart_does_not_restart_exposed_trial(env, monkeypatch):
    store = h.Store(env[0]); t = store.create('ws_test', request(), launch=False)
    with store.db() as db: db.execute('UPDATE trials SET state=?,owner=?', ('RUNNING', 99999999))
    monkeypatch.setattr(h, 'owner_alive', lambda _: False)
    assert store.view('ws_test', t['id'])['state'] == 'INTERRUPTED'


@pytest.mark.parametrize('key,value', [('source', 'static'), ('adjustment', 'raw'), ('asof_rule', 'before_open')])
def test_cannot_switch_original_data_contract(env, key, value):
    _, s, _ = env
    s['data'][key] = value
    with pytest.raises(ValueError, match='数据口径'):
        h.binding(s, 'sha')


def test_launch_failure_is_persisted(env, monkeypatch):
    store = h.Store(env[0]); t = store.create('ws_test', request(), launch=False)
    def failed(*args, **kwargs): raise OSError('synthetic launch failure')
    monkeypatch.setattr(h.subprocess, 'Popen', failed)
    with pytest.raises(OSError): store.launch('ws_test', t['id'])
    out = store.view('ws_test', t['id'])
    assert out['state'] == 'FAILED' and out['events'][-1]['failure_stage'] == 'launch'


def test_runtime_drift_blocks_before_market_access(env, monkeypatch):
    store = h.Store(env[0]); t = store.create('ws_test', request(), launch=False)
    monkeypatch.setattr(h, 'code_hash', lambda: 'changed')
    monkeypatch.setattr(h, 'inputs', lambda *args: pytest.fail('must not read prices'))
    h.worker(env[0], 'ws_test', t['id'])
    assert store.view('ws_test', t['id'])['state'] == 'FAILED'


def test_api_read_create_control_and_cross_run_isolation(env, monkeypatch):
    from scripts import workspace_server as ws
    monkeypatch.setattr(ws, 'WORKDIR', env[0])
    monkeypatch.setattr(h.Store, 'launch', lambda self, run_id, ident: self.view(run_id, ident))
    class Request:
        path = '/api/workspace/runs/ws_test/forward-validation'
        body = request()
        def _json(self, value, code=200): self.payload, self.code = value, code
        def _body(self): return self.body
        def _csrf_check(self): return True
    r = Request()
    ws.Handler._api_get(r, r.path, '')
    assert r.code == 200 and not r.payload['trials']
    ws.Handler.do_POST(r)
    assert r.code == 202
    ident = r.payload['id']
    ws.Handler.do_POST(r)
    assert r.payload['id'] == ident
    r.path += '/' + ident + '/cancel'; r.body = {}
    ws.Handler.do_POST(r)
    assert r.payload['state'] == 'CANCELLED'
    r.path = f'/api/workspace/runs/other/forward-validation/{ident}'
    ws.Handler._api_get(r, r.path, '')
    assert r.code == 422


def test_failed_advance_preserves_prior_receipt_and_reports_revision(env, monkeypatch):
    root, s, _ = env
    s['portfolio_execution'] = {'execution': {'top_n': 2}}
    (root / 'ws_test/report_snapshot.json').write_text(json.dumps(s), encoding='utf8')
    t = h.Store(root).create('ws_test', request('prospective'), launch=False)
    _, panel = _panel(60)
    monkeypatch.setattr(h, 'inputs', lambda c, end: (panel.loc[:end], [], {}))
    monkeypatch.setattr(h, 'clock', lambda: datetime(2022, 3, 2, 16, tzinfo=ZoneInfo('Asia/Shanghai')))
    h.worker(root, 'ws_test', t['id'])
    monkeypatch.setattr(h, 'clock', lambda: datetime(2022, 3, 3, 16, tzinfo=ZoneInfo('Asia/Shanghai')))
    panel.loc['2022-03-01', ('close', '000001')] = 99.
    h.worker(root, 'ws_test', t['id'])
    out = h.Store(root).view('ws_test', t['id'])
    assert out['state'] == 'FAILED' and out['result']['forward_days'] == 1
    with h.Store(root).db() as db:
        assert db.execute('SELECT count(*) FROM captures').fetchone()[0] == 1
        with pytest.raises(Exception, match='immutable'):
            db.execute('DELETE FROM captures')


def test_independent_confirmation_is_the_only_protected_window(monkeypatch):
    from certalpha import dual_isolation
    monkeypatch.setattr(dual_isolation, 'load_protocol', lambda: pytest.fail('retired dependency'))
    assert h.protected_windows() == [('2023-09-01', '2024-12-31')]
    h.check_window('2023-08-08', '2023-08-31')
    h.check_window('2025-01-01', '2025-01-02')
    for start, end in [('2023-08-31', '2023-09-01'), ('2024-12-31', '2025-01-01')]:
        with pytest.raises(ValueError, match='封存确认'):
            h.check_window(start, end)
    monkeypatch.setattr(h, 'get_protocol', lambda ref: {
        'date_range': {'holdout_start': '2023-09-02', 'max_end': '2024-12-31'}})
    with pytest.raises(ValueError, match='独立终验区间'):
        h.protected_windows()
