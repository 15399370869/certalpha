"""Chat-only CSMAR history does not admit trials into the frozen search."""
import json
import pytest
from certalpha.chat_prescreen_plan import prescreen_plan
from certalpha.chat_workflow import ChatWorkflow, WorkflowError, canonical_command
from certalpha.evaluation_protocol import bind_protocol, default_protocol_ref, ProtocolRegistryError


def form(pool, start='2012-01-01', end='2024-12-31'):
    return dict(name='低波', expression='rank(-ts_std(close/delay(close,1)-1,20))',
                direction=1, hypothesis='低波预期收益高', family='lowvol', universe=pool,
                start_date=start, end_date=end, rebalance_days=5, top_n=30,
                signal_update_days=1, smoothing_window=5, comparison='')


@pytest.mark.parametrize('pool', ['hs300', 'zz1000', 'all'])
@pytest.mark.parametrize('start', ['2012-01-01','2024-01-01'])
def test_whole_request_is_saved_for_review(pool, start, tmp_path):
    plan = prescreen_plan(form(pool, start))
    if pool=='zz1000': start=max(start,'2014-10-17')
    assert plan['scope']['interval'] == start+'..2024-12-31'
    wf = ChatWorkflow(tmp_path,'test', strategies_dir=tmp_path/'strategy')
    wf.propose(plan)
    state = wf.snapshot()
    assert state['approval'] is None
    cmd = state['plan']['steps'][0]['command']
    assert cmd['end_date']=='2024-12-31' and cmd['start_date']==start
    assert state['plan']['scope']['protocol']==cmd['research_protocol']=='chat_history@1.0.0'
    assert '历史研究' in state['plan']['scope']['结果用途']
    with pytest.raises(WorkflowError):
        canonical_command(dict(cmd,universe='not_registered'))
    with pytest.raises(WorkflowError):
        canonical_command(dict(cmd,data_source='static'))


def test_unchanged_default_protocol_and_other_universes():
    for pool in ['hs300','zz1000','all']:
        p=prescreen_plan(form(pool,end='2023-08-31'))
        assert 'research_protocol' not in p['steps'][0]['command']
        assert p['scope']['protocol']==default_protocol_ref('prescreen')
        with pytest.raises(ProtocolRegistryError):
            bind_protocol(default_protocol_ref('prescreen'), universe_id=pool, universe_type='point_in_time',
                          data_source='csmar', date_start='2023-01-01', date_end='2024-12-31')


@pytest.mark.parametrize("pool,start", [("hs300","2023-07-03"),("zz1000","2024-01-02"),("zz500","2024-01-02"),("all","2024-01-02")])
def test_approved_chat_runs_history_only_on_fixture(monkeypatch, tmp_path, pool, start):
    import contextlib
    import io
    import subprocess
    import sys
    from types import SimpleNamespace
    import pandas as pd
    from certalpha import _paths, csmar_loader, paper_data_gate, portfolio_execution, prescreen_search
    from certalpha.research_chat import _Tools
    from certalpha.evaluation_protocol import CHAT_HISTORY_TYPES
    from scripts import _ws_run_factor as worker

    monkeypatch.setattr(_paths, 'RUNS_DIR', tmp_path)
    monkeypatch.setattr(paper_data_gate, 'check_paper_data', lambda *a, **kw: {'allowed': True})
    monkeypatch.setattr(csmar_loader, 'csmar_data_anchor', lambda: 'fixture')
    monkeypatch.setattr(worker, '_is_blacklisted', lambda *a: False)
    monkeypatch.setattr(worker, '_check_duplicate', lambda *a, **kw: None)
    monkeypatch.setattr(worker, '_fingerprints', lambda cfg: {'code':'test', 'data':'fixture'})
    monkeypatch.setattr(portfolio_execution,'safe_portfolio_execution',lambda *a,**kw: {'status':'COMPUTED'})
    def forbid(*a,**kw):
        pytest.fail('History must not register a trial, update DSR or enqueue confirmation')
    for fn in ('_record_prescreen_trial','_record_prescreen_observation','_append_pending'):
        monkeypatch.setattr(worker,fn,forbid)
    monkeypatch.setattr(prescreen_search, 'register', forbid)
    monkeypatch.setattr(prescreen_search, 'campaign', forbid)
    end='2024-06-28'
    def fixture_panel(**kwargs):
        assert (kwargs['universe'],kwargs['start_date'],kwargs['end_date']) == (pool,start,end)
        dates=pd.bdate_range(start,end)
        panel=worker._demo_panel()[0].iloc[:len(dates)].copy()
        panel.index=dates
        members=pd.DataFrame(True,index=dates,columns=panel['close'].columns)
        panel=pd.concat([panel,pd.concat({'universe_member':members},axis=1)],axis=1)
        typ=CHAT_HISTORY_TYPES[pool]
        bundle=SimpleNamespace(panel=panel,close=panel['close'],open_=panel['open'],
                               codes=list(members.columns),universe_type=typ)
        from certalpha.index_pit_v1 import PIN12, POOLS
        extra = dict(snapshot_sha256=PIN12,pit_source='v1.2',index_code=POOLS[pool][0]) if pool!='all' else {}
        return bundle,panel,dict(start=start,end=end,universe=pool,universe_type=typ,source='fixture',**extra)
    monkeypatch.setattr(worker,'_real_panel',fixture_panel)
    def run(argv, **kwargs):
        assert argv[argv.index('--chat-research-protocol')+1]=='chat_history@1.0.0'
        monkeypatch.setattr(sys,'argv',argv[1:])
        output=io.StringIO()
        with contextlib.redirect_stdout(output):
            worker.main()
        return SimpleNamespace(returncode=0,stdout=output.getvalue(),stderr='')
    monkeypatch.setattr(subprocess,'run',run)
    wf=ChatWorkflow(tmp_path/'workspace'/'chat_workflows','fixture',strategies_dir=tmp_path/'strategies')
    wf.propose(prescreen_plan(form(pool,start,end)))
    state=wf.snapshot()
    wf.human_action('approve',state['plan_hash'],state['version'])
    cmd=state['plan']['steps'][0]['command']
    tools=_Tools.__new__(_Tools)
    tools.sources,tools.demo_fallback=[],False
    def invoke(frozen):
        return tools.mine_factor(**{k:v for k,v in frozen.items() if k!='action'})
    message=wf.execute(cmd,invoke)
    assert wf.snapshot()['steps'][0]['status']=='succeeded',message
    entry=json.loads((tmp_path/'workspace'/'history.jsonl').read_text(encoding='utf8'))
    snap=json.loads((tmp_path/'workspace'/entry['runId']/'report_snapshot.json').read_bytes())
    assert entry['evaluation_only'] and snap['evaluation_only']
    assert '历史研究' in entry['reason'] and entry['status']=='needs_revision'
    assert snap['n_trials'] is None and 'search_registration' not in snap
    assert snap['evaluation_protocol']['runtime']['date_end']==end
    assert snap['data']['start']==start and snap['data']['end']==end
    assert snap['metrics']['rankic_days']>80

def test_web_catalog_scope_and_frozen_dates():
    from certalpha.index_backtest import api, config
    from certalpha.index_pit_v1 import POOLS, PIN12
    catalog = api('catalog', {'web':True,'pit_source':'v1.2'})
    assert catalog['snapshot_sha256']==PIN12
    assert {x['id'] for x in catalog['indices']} == set(POOLS) | {'SP500','NASDAQ100'}
    for pool,(code,name) in POOLS.items():
        plan=prescreen_plan(form(pool,'2025-01-01','2025-12-31'))
        cmd=plan['steps'][0]['command']
        assert cmd['universe']==pool and cmd['research_protocol']=='chat_history@1.0.0'
        assert code in plan['scope']['基准'] and name in plan['scope']['基准']
        assert config(dict(universe=pool,expression='rank(close)',start='2025-12-01',
                           end='2026-06-12',pit_source='v1.2'))['pit_source']=='v1.2'
    assert config(dict(universe='zz1000',expression='rank(close)',start='2015-11-01',
                       end='2026-06-12',pit_source='v1.2'))['end']=='2026-06-12'


@pytest.mark.parametrize('pool,start,end,why',[
    ('zzqz','2018-01-01','2024-12-31','成分待核'),
    ('cyb','2026-06-01','2026-09-11','成分待核'),
    ('zz1000','2012-01-01','2013-01-01','2014-10-17'),
    ('hs300','2024-01-01','2026-12-11','2026-09-11')])
def test_block_unusable_windows(pool,start,end,why):
    with pytest.raises(ValueError,match=why):
        prescreen_plan(form(pool,start,end))
