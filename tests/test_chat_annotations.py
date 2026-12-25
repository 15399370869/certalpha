from unittest.mock import Mock

import pytest

from scripts import workspace_server as ws


def test_note_lifecycle_and_next_model_request(tmp_path, monkeypatch):
    monkeypatch.setattr(ws, 'WORKDIR', tmp_path)
    monkeypatch.setattr(ws, 'CHAT_SESSIONS_FILE', tmp_path / 'sessions.json')
    manager = ws.ChatManager()
    session = manager._session('notes')
    original = manager._append_message(session, dict(role='assistant', text='RankIC 和 RankIC', ts=ws._now_ms()))
    request = dict(id='note-1', view='plain', quote='RankIC', start=9,
                   question='第二处如何理解？', sessionId='notes', messageId=original['id'])
    config = dict(provider='test', model='test', endpoint='http://localhost:8999/v1', api_key='test')
    client = Mock(current_model='test', response_format=None)
    monkeypatch.setattr(ws, 'task_client', lambda *a, **kw: client)
    client.chat.side_effect = [RuntimeError('offline'), '用秩相关衡量。']
    with pytest.raises(RuntimeError):
        manager.ask_note(request, config)
    assert 'notes' not in original
    saved = manager.ask_note(request, config)
    assert manager.ask_note(request, config) == saved
    assert client.chat.call_count == 2
    from certalpha.response_style import PLAIN
    assert PLAIN in client.chat.call_args.args[0]
    restored = ws.ChatManager()
    session = restored.sessions['notes']
    assert len(session['messages']) == 1
    assert session['messages'][0]['notes'] == [saved]
    assert session['messages'][0]['text'] == original['text']
    other = restored._session('other')
    with pytest.raises(ValueError, match='原消息'):
        restored.ask_note(dict(request, sessionId='other'), config)
    assert not restored._prepare_context(other, [], 'continue', None)
    session['pit_as_of'] = '2020-01-01'
    assert len(restored._prepare_context(session, session['messages'], 'continue', None)) == 1
    session.pop('pit_as_of')
    followup = '解释刚才笔记里的方法'
    restored._append_message(session, dict(role='user', text=followup, ts=ws._now_ms()))
    client.chat.side_effect = None
    client.chat.return_value = '{"action":"reply","text":"继续解释。"}'
    restored._run_turn(session, followup, config)
    payload = client.chat.call_args.args[1]
    assert all(fragment in payload for fragment in [request['quote'], request['question'], saved['answer'], followup])
    assert session['status'] == 'done'
