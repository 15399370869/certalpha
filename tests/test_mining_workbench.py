import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from certalpha import autoresearch_web as ar, mining_workbench as web
from certalpha import mining_proposals as mp
from certalpha.mining_review import attribution,guide
from scripts import mining_campaign as campaign,mining_inputs
from scripts import validation_study as v


@pytest.fixture
def sandbox(request,monkeypatch):
    # Full campaign paths exceed classic Windows MAX_PATH under pytest's sandbox.
    tmp = TemporaryDirectory(dir=v.ROOT,prefix='.mw-')
    request.addfinalizer(tmp.cleanup)
    root = Path(tmp.name)/'certalpha_runs'
    monkeypatch.setattr(web,'RUNS',root)
    monkeypatch.setattr(ar,'RUNS',root)
    monkeypatch.setattr(v,'RUNS',root)
    monkeypatch.setattr(campaign,'HOME',root/'mining_campaigns')
    monkeypatch.setattr(web,'_children',{})
    monkeypatch.setattr(ar,'_jobs',{})
    monkeypatch.setattr(web,'provider',lambda:dict(name='test',model='stub',fingerprint='test-only'))
    folder = root/'mining_inputs_test'
    folder.mkdir(parents=True)
    (root/'d3_real').mkdir()
    spec = dict(factor_id='reverse',expression='rank(-(close/delay(close,21)-1))')
    mp.once(root/'d3_real/pool.jsonl',dict(spec_json=json.dumps(spec)))
    idx = pd.bdate_range('2021-09-01','2023-07-31')
    rng = np.random.default_rng(351)
    r = pd.DataFrame(rng.normal(0,.01,(len(idx),40)),index=idx,columns=[str(n) for n in range(40)])
    x = (1+r).cumprod()
    p = pd.concat(dict(close=x,open=x,volume=x*1e6,amount=x*1e8,universe_member=x.notna()),axis=1)
    p.to_parquet(folder/'panel.parquet')
    x.to_parquet(folder/'cap.parquet')
    (x*10).round().to_parquet(folder/'industry.parquet')
    mp.once(folder/'attrs.json',{})
    mp.once(folder/'events.json',[])
    mp.once(folder/'data.json',dict(start='2021-09-01',end='2023-07-31',universe='hs300',
            universe_type='point_in_time',days=len(idx),cap_coverage=1,
            industry=dict(classification_id='P0218',min_groups=3,missing_members=0),
            cache={f.name:mining_inputs.sha(f) for f in folder.iterdir()}))
    return dict(hypothesis='test scenario', families=['downside','liquidity'],seed=72,
                min_bp=1.5,min_rankic=.002,snapshot=web.snapshots()[0]['sha'],provider='test-only')


@pytest.mark.parametrize('patch',[dict(families=['residual']),dict(seed=True),dict(min_bp=-1),
    dict(min_rankic=float('nan')),dict(provider='other'),dict(snapshot='../other'),dict(secret='x')])
def test_invalid_registration(sandbox,patch):
    with pytest.raises(ValueError):
        web.register(dict(sandbox,**patch))
    assert web.catalog()['jobs']==[]


def test_launch_recovery_and_unknown(sandbox,monkeypatch):
    run = web.register(sandbox)['id']
    job, = web.catalog()['jobs']
    folder = web.directory(run)
    assert job['state']=='registered' and job['receipts']==0
    payload=dict(id=run,sha=job['sha'])
    proc=SimpleNamespace(pid=347,poll=lambda:None)
    monkeypatch.setattr(web.subprocess,'Popen',lambda *args,**kwargs:proc)
    web.launch('start',payload)
    with pytest.raises(ValueError):
        web.launch('start',payload)
    proc.poll=lambda:1
    assert web.catalog()['jobs'][0]['state']=='interrupted'
    web.launch('resume',payload)
    (folder/'downside-73-1.start').touch()
    assert web.catalog()['jobs'][0]['state']=='unknown'
    with pytest.raises(ValueError):
        web.launch('resume',payload)
    (folder/'registration.json').write_text('{}')
    assert web.catalog()['jobs'][0]['state']=='invalid'
    with pytest.raises(ValueError):
        web.directory('../bad')


def test_offline_full_flow(sandbox,monkeypatch):
    identifier = web.register(sandbox)['id']
    job, = web.catalog()['jobs']
    calls = []
    def stub(folder,plan,notify):
        for key,seed in zip(plan['family_order'],plan['seeds']):
            calls.append(key)
            raw = json.dumps(dict(factors=[dict(expression=e,direction=1,hypothesis='test')
                                            for e in plan['menu'][key][:3]]))
            mp.once(folder/f'{key}-{seed}-1.response',dict(text=raw,sha256=mp.digest(raw),attempt=1,seconds=0))
    monkeypatch.setattr(campaign,'propose',stub)
    monkeypatch.setattr(v,'prescreen_with_ic', lambda *a,**kw:(SimpleNamespace(mean_rankic=0,icir=0,
               coverage=1,turnover=.1,failures=['synthetic'],passed=False),None))
    web.work(identifier,job['sha'])
    assert calls==['downside','liquidity']
    path = web.RUNS/'validation_studies'/identifier
    s = v.study.read_study(path)
    assert len(s['attempts'])==18 and not s['increments']
    assert s['plan']['increment_rules']['comparisons']==126
    assert not list(path.glob('*.response'))
    assert web.catalog()['jobs'][0]['state']=='completed'
    with pytest.raises(ValueError):
        web.launch('resume',dict(id=identifier,sha=job['sha']))


def test_replay_rejects_damaged_ledger(tmp_path):
    from test_portfolio_execution_layer import _panel
    from certalpha.portfolio_execution import run_portfolio_execution
    s,p = _panel(50)
    checkpoint = web.Checkpoints(tmp_path,'test',lambda _:None)
    replay = lambda:run_portfolio_execution(s,p,corporate_actions=[],top_n=2,capital_cny=100000)
    saved = checkpoint('arm.json',replay)
    assert checkpoint('arm.json',lambda:pytest.fail('重复调用'))==saved
    record = tmp_path/'arm.json.checkpoint'
    data=web.read(record)
    data['port']['summary']['net_return']=1
    record.write_text(json.dumps(data),encoding='utf8')
    with pytest.raises(OSError):
        checkpoint('arm.json',lambda:pytest.fail('不应重放'))


def test_history_cost_attribution():
    def port(gross,net):
        return dict(summary=dict(gross_return=gross,net_return=net),
                    trade_journal=dict(complete=True,dates=['x'],initial_cash_cents=10000,
                                       initial_date='x',daily=[dict(equity_cents=10000*(net+1))]))
    ports=dict(baseline=port(.1,.06),augmented=port(.09,.08))
    report=attribution(ports)
    assert report['cost_driven'] and report['basis']=='B−A'
    assert report['saved']==pytest.approx(.03)
    ports['original']=port(.07,.04)
    assert not attribution(ports)['cost_driven']
    ports['original']['trade_journal']['complete']=False
    assert attribution(ports) is None
    assert '结算' in guide(dict(status='blocked',reason='非整股'))


def test_routes_and_consent(sandbox,monkeypatch):
    from scripts.workspace_server import Handler
    results = []
    h = object.__new__(Handler)
    h._json = lambda obj,status=200: results.append((status,obj))
    h._csrf_check = lambda:False
    h.path = '/api/workspace/mining/register'
    h._body = lambda:sandbox
    h.do_POST()
    assert results[-1][0]==403
    h._csrf_check=lambda:True
    h.do_POST()
    assert results[-1][0]==202
    ident = results[-1][1]['id']
    h._api_get('/api/workspace/mining','')
    job, = results[-1][1]['jobs']
    assert job['id']==ident and job['receipts']==0
    h._body=lambda:dict(id=ident,sha=job['sha'])
    h.path='/api/workspace/mining/start'
    invocations=[]
    def fake(argv,**kw):
        invocations.append(argv)
        return SimpleNamespace(pid=1234,poll=lambda:None)
    monkeypatch.setattr(web.subprocess,'Popen',fake)
    h.do_POST()
    assert results[-1][0]==202 and len(invocations)==1
    h.do_POST()
    assert results[-1][0]==422 and len(invocations)==1


def test_changed_snapshot_never_reaches_model(sandbox,monkeypatch):
    identifier=web.register(sandbox)['id']
    job,=web.catalog()['jobs']
    (web.RUNS/'mining_inputs_test'/'attrs.json').write_text('{"changed":true}')
    monkeypatch.setattr(campaign,'propose',lambda *a:pytest.fail('不应调用模型'))
    with pytest.raises(ValueError,match='指纹变化'):
        web.work(identifier,job['sha'])
    assert web.catalog()['jobs'][0]['state']=='failed'


def test_preserve_signal_only_on_execution_failure(monkeypatch,tmp_path):
    from test_portfolio_execution_layer import _panel
    _,panel=_panel(92,40)
    idx=panel.index[20:]
    rng=np.random.default_rng(23)
    def signal():
        return pd.DataFrame(rng.normal(size=(72,40)),index=idx,columns=panel['close'].columns)
    industry=signal().abs().round()
    base=signal()
    plan=dict(horizon=5,top_n=10,test_start=str(idx[0].date()),end=str(idx[-1].date()),
              costs='portfolio_execution@6.0.0',increment_rules=dict(lag=5,alpha=.05,comparisons=252,min_rankic=.02))
    def blocked(*args,**kwargs):
        raise ValueError('缺少非整股证据')
    monkeypatch.setattr(v,'execution_inputs',blocked)
    out={}
    with pytest.raises(ValueError,match='非整股'):
        v.increment(plan,panel,[],[base],dict(run='synthetic'),tmp_path,
            research=(signal(),signal(),[base],industry),signal_output=out)
    assert out['prediction']['n']==67 and 'net' not in out


def test_concurrent_task_manifest(tmp_path,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from certalpha import task_llm
    cfg=dict(provider='offline',model='test',endpoint='https://offline.invalid/v1',api_key='test')
    task=task_llm.freeze(cfg)
    pause,release=Event(),Event()
    original=json.dump
    def slow(obj,stream,**kw):
        if not pause.is_set():
            pause.set()
            assert release.wait(5)
        return original(obj,stream,**kw)
    def init():
        return task_llm.client(cfg,'test',task=task,audit_dir=tmp_path)
    monkeypatch.setattr(json,'dump',slow)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first=pool.submit(init)
        try:
            assert pause.wait(3)
            second=pool.submit(init)
            # The second reader may wait for a lock or publish a complete file first.
            from concurrent.futures import wait
            wait([second],timeout=.25)
        finally:
            release.set()
        assert first.result().model==second.result().model=='test'
