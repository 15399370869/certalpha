"""UI-generated code errors must reach disk, the page and the next model request."""
import json
from pathlib import Path
import pytest
from unittest.mock import Mock
from scripts import workspace_server as ws
from certalpha.research_chat import ChatSession
from certalpha.hermes_bridge import HermesBridge


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(ws, 'CHAT_SESSIONS_FILE', tmp_path / 'sessions.json')
    monkeypatch.setattr(ws, 'WORKDIR', tmp_path / 'workspace')
    monkeypatch.setattr(ws, '_notes_dir', lambda: tmp_path / 'notes')
    monkeypatch.setattr(HermesBridge, 'load', lambda self: self)
    monkeypatch.setattr(HermesBridge, 'skills_prompt', lambda self: '')
    result = ws.ChatManager()
    result._session('test')
    return result


def post_code(manager, **body):
    handler = object.__new__(ws.Handler)
    handler.chats = manager
    handler.path = '/api/workspace/gen-code'
    handler._csrf_check = lambda: True
    handler._body = lambda: body
    result = []
    handler._json = lambda obj, code=200: result.append((obj, code))
    handler.do_POST()
    return result[0]


def test_chat_shortcut_cannot_bypass_plan(manager):
    result, status = post_code(manager, sessionId='test', expression='rank(close,20)', name='my-factor')
    assert status == 409 and result['code'] == 'WORKFLOW_REQUIRED'
    assert not (ws.WORKDIR / 'strategies').exists()


def test_error_observation_is_visible_and_survives_restart(manager):
    manager.record_code_result('test', 'rank(close,20)', 'my-factor', error='ValueError: 参数个数不符')
    reloaded = ws.ChatManager()
    row = reloaded.snapshot('test')['messages'][-1]
    assert row['model'] == 'tool_error'
    assert 'rank(close,20)' in row['text'] and '参数个数' in row['text']
    assert 'my-factor' in row['text']
    assert not (ws.WORKDIR / 'strategies').exists()


def approved_strategy(manager):
    wf = manager.workflow(manager.sessions['test'])
    wf.propose({'goal': '生成代码', 'hypothesis': '反转', 'validation': '生成可审查草稿',
        'deliverables': '策略文件', 'scope': {key: '不适用' for key in
            ('interval', 'universe', 'costs', 'protocol', 'data_version', 'code_version')},
        'steps': [{'title': '生成策略', 'command': {'action': 'gen_strategy_code',
                  'name': 'test-strategy', 'expression': 'rank(close)', 'hypothesis': '反转'}}]})
    state = wf.snapshot()
    wf.human_action('approve', state['plan_hash'], state['version'])
    cs = ChatSession(Mock(), bridge=HermesBridge(), verbose=False, workflow=wf)
    return wf, cs, state['plan']['steps'][0]['command']


def test_success_is_a_draft_until_commit(manager):
    wf, cs, command = approved_strategy(manager)
    assert cs._exec(command).startswith('[回测代码已生成]')
    assert wf.snapshot()['steps'][0]['status'] == 'succeeded'
    assert list(wf.drafts_dir.glob('*.py'))
    assert not (ws.WORKDIR / 'strategies').exists()
    assert '信号有效性' in wf.snapshot()['steps'][0]['outcome']


def test_save_failure_is_also_recorded(manager):
    wf, cs, command = approved_strategy(manager)
    wf.drafts_dir.parent.mkdir(parents=True)
    wf.drafts_dir.write_text('not a directory', encoding='utf-8')
    result = cs._exec(command)
    assert '工具执行失败' in result
    restored = ws.ChatManager().snapshot('test')['workflow']
    assert restored['steps'][0]['status'] == 'failed'
    assert 'FileExistsError' in restored['steps'][0]['result']


def test_unknown_session_rejected_before_generation(manager):
    result, code = post_code(manager, sessionId='other', expression='rank(close)', name='test')
    assert code == 404 and not result['ok']
    assert not (ws.WORKDIR / 'strategies').exists()


def test_non_chat_export_remains_compatible(manager):
    result, _ = post_code(manager, expression='rank(close,20)', name='test')
    assert not result['ok'] and not result['recorded']
    assert not manager.snapshot('test')['messages']


class CaptureClient:
    current_model = 'test-model'
    def __init__(self, reply='已读取错误，尚未执行新的研究任务。'):
        self.prompts = []
        self.reply = reply

    def chat(self, system, prompt):
        self.prompts.append(prompt)
        return json.dumps({'action': 'reply', 'text': self.reply}, ensure_ascii=False)


@pytest.mark.parametrize('restart', [False, True])
def test_next_model_request_has_full_history_and_error(manager, monkeypatch, restart):
    sess = manager.sessions['test']
    full = '原始回答内容' * 200 + 'TAIL_MARKER_2000'
    sess['messages'] = [{'role':'user', 'text':'最初需求'}, {'role':'assistant', 'text':full}]
    manager.record_code_result('test', 'rank(close,20)', 'my-factor', error='ValueError: 参数个数不符')
    if restart:
        manager = ws.ChatManager()
        sess = manager.sessions['test']
    else:
        sess['chat_session'] = ChatSession(CaptureClient(), bridge=HermesBridge(), verbose=False)
        sess['chat_session'].history = [{'role':'assistant', 'content':'stale truncated history'}]
    client = CaptureClient()
    def make_client(*args, **options):
        assert options['response_format'] == {'type': 'json_object'}
        assert options['max_tokens'] == 8192
        return client
    monkeypatch.setattr(ws, 'task_client', make_client)
    sess['messages'].append({'role':'user', 'text':'请解释刚才的失败_UNIQUE'})
    manager._run_turn(sess, '请解释刚才的失败_UNIQUE', {'models':['test-model']})
    assert sess['status'] == 'done'
    prompt = client.prompts[0]
    assert full in prompt and 'ValueError: 参数个数不符' in prompt
    assert 'my-factor' in prompt and 'rank(close,20)' in prompt
    assert prompt.count('请解释刚才的失败_UNIQUE') == 1
    assert 'stale truncated history' not in prompt


def test_sessions_do_not_share_tool_results(manager):
    manager._session('other')
    manager.record_code_result('test', 'rank(close,20)', 'test-name', error='specific error')
    assert manager.snapshot('other')['messages'] == []


def test_chat_session_does_not_cut_long_reply(manager):
    full = '正常说明' * 200 + 'IMPORTANT_TAIL'
    client = CaptureClient(full)
    s = ChatSession(client, bridge=HermesBridge(), verbose=False)
    s.send('第一问')
    assert s.history[-1]['content'] == full
    client.reply = '完成'
    s.send('第二问')
    assert full in client.prompts[-1]
