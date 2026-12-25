import pytest
from certalpha.chat_prescreen_plan import prescreen_plan
from certalpha.chat_workflow import WorkflowError, ChatWorkflow
from unittest.mock import Mock

FORM = dict(name='测试低波', expression='rank(-ts_std(close/delay(close,1)-1, 20))',
            direction=1, hypothesis='低波预期收益高', family='lowvol', universe='zz1000',
            start_date='2012-01-01', end_date='2024-12-31', rebalance_days=5, top_n=30,
            signal_update_days=1, smoothing_window=5, comparison='10组，买万五，卖千分之1.5')


@pytest.mark.parametrize('missing', [('validation',), ('deliverables',), ('validation','deliverables')])
def test_model_omission_repaired_before_approval(tmp_path, missing):
    from certalpha.hermes_bridge import HermesBridge
    from certalpha.research_chat import ChatSession
    wf = ChatWorkflow(tmp_path, 'test', strategies_dir=tmp_path/'strategies')
    session = ChatSession(Mock(), bridge=HermesBridge(), verbose=False, workflow=wf)
    original = prescreen_plan(FORM)
    plan = {k:v for k,v in original.items() if k not in missing}
    reply = session._exec({'action':'propose_plan', 'plan':plan})
    assert '等待用户' in reply
    state = wf.snapshot()
    assert state['stage'] == 'plan' and not state['approval']
    for key in ('validation', 'deliverables', 'steps'):
        assert state['plan'][key] == original[key]


def test_only_prescreen_descriptions_can_be_filled():
    from certalpha.chat_prescreen_plan import complete_prescreen_text
    p = prescreen_plan(FORM)
    p.pop('deliverables')
    p['validation'] = '保留指定标准'
    assert complete_prescreen_text(p)['validation'] == '保留指定标准'
    p['steps'][0]['command'].pop('direction')
    assert 'direction' not in complete_prescreen_text(p)['steps'][0]['command']
    p['steps'][0]['command']['action'] = 'gen_strategy_code'
    assert 'deliverables' not in complete_prescreen_text(p)


def test_missing_validation_is_blocked_but_form_builds_reviewable_plan(tmp_path):
    wf = ChatWorkflow(tmp_path, 'test', strategies_dir=tmp_path/'strategies')
    plan = prescreen_plan(FORM)
    with pytest.raises(WorkflowError, match='计划缺少 validation'):
        wf.propose({**plan, 'validation': ''})
    assert wf.snapshot()['version'] == 0
    wf.propose(plan)
    state = wf.snapshot()
    assert state['stage'] == 'plan' and not state['approval'] and not state['steps']
    assert 'RankIC' in state['plan']['validation'] and '五组等权' in state['plan']['validation']
    scope = state['plan']['scope']
    assert '2012-01-01 至 2024-12-31' in scope['申请区间']
    assert '000852' in scope['基准'] and '10组' in scope['补充对照（本次不执行）']
    cmd = state['plan']['steps'][0]['command']
    assert (cmd['start_date'], cmd['end_date']) == ('2014-10-17', '2024-12-31')
    assert (cmd['direction'], cmd['data_source'], cmd['universe']) == (1, 'csmar', 'zz1000')
    assert cmd['trading_design']['smoothing'] == {'method':'sma', 'window':5}
    assert cmd['trading_design']['cost_assumption_ref'] == scope['costs']
    assert cmd['trading_design']['expected_holding_days'] == cmd['trading_design']['rebalance_days'] == 5


@pytest.mark.parametrize('bad', [dict(direction=True), dict(direction=0), dict(top_n=101),
                                 dict(signal_update_days=0), dict(rebalance_days=253),
                                 dict(smoothing_window=-1), dict(start_date='2025-01-01'),
                                 dict(end_date='2013-12-31'), dict(universe='bad'),
                                 dict(expression='bad()'), dict(name='')])
def test_invalid_form_rejected(bad):
    with pytest.raises(ValueError):
        prescreen_plan({**FORM, **bad})


def test_manager_prepare_edit_approve_and_restore(monkeypatch, tmp_path):
    from scripts import workspace_server as ws
    monkeypatch.setattr(ws, 'WORKDIR', tmp_path)
    monkeypatch.setattr(ws, 'CHAT_SESSIONS_FILE', tmp_path/'sessions.json')
    manager = ws.ChatManager()
    body = dict(action='prepare_prescreen', form=FORM, version=0, planHash='', sessionId='')
    first = manager.workflow_action('', body)
    sid = first['id']
    wf = first['workflow']
    assert wf['stage'] == 'plan' and not wf['approval']
    body.update(sessionId=sid, version=1, taskId=wf['task_id'], planHash=wf['plan_hash'],
                form={**FORM,'direction':-1,'smoothing_window':1,'rebalance_days':21})
    second = manager.workflow_action(sid, body)['workflow']
    assert second['version'] == 2
    with pytest.raises(WorkflowError):
        manager.workflow_action(sid, body)
    with pytest.raises(WorkflowError):
        manager.workflow_action(sid, {**body,'action':'approve'})
    manager.workflow_action(sid, dict(action='approve', version=2, planHash=second['plan_hash']))
    state = ws.ChatManager().snapshot(sid)['workflow']
    assert state['stage'] == 'implement' and state['steps'][0]['status'] == 'pending'
    cmd = state['steps'][0]['command']
    assert cmd['direction'] == -1 and cmd['trading_design']['rebalance_days'] == 21
    assert cmd['trading_design']['smoothing'] == {'method':'none','window':1}
    with pytest.raises(WorkflowError):
        manager.workflow_action(sid, {**body,'version':2,'planHash':second['plan_hash']})
    for key in ['pit_as_of','strategy_task']:
        sess = manager._session(key)
        sess[key] = 'restricted'
        with pytest.raises(WorkflowError, match='普通研究'):
            manager.workflow_action(key, {**body,'sessionId':key})

