import json
from types import SimpleNamespace

from certalpha import chat_progress as cp
from certalpha.research_chat import ChatSession
from scripts import workspace_server as ws


def test_progress_freezes_and_does_not_store_reasoning(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(cp.time, 'monotonic', lambda: clock[0])
    sess = {'messages': [{'ts': 't'}], 'status': 'running'}
    cp.begin_progress(sess)
    cp.record_progress(sess, {'type': 'reply', 'text': 'not a tool receipt'})
    cp.record_progress(sess, {'type': 'tool_start', 'action': 'search_papers', 'detail': 'value', 'reasoning': 'private'})
    clock[0] = 244.0
    assert cp.snapshot_progress(sess)[0]['elapsed_ms'] == 234000
    sess['status'] = 'stopped'
    frozen = cp.snapshot_progress(sess)
    clock[0] = 999.0
    assert cp.snapshot_progress(sess) == frozen
    assert 'private' not in json.dumps(frozen) and 'not a tool receipt' not in json.dumps(frozen)


def test_turns_and_receipts_survive_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(ws, 'WORKDIR', tmp_path)
    monkeypatch.setattr(ws, 'CHAT_SESSIONS_FILE', tmp_path/'sessions.json')
    manager = ws.ChatManager()
    sid, err = manager.start_turn('first question', {}, '')
    assert err is None
    sess = manager.sessions[sid]
    sess['status'] = 'running'
    cp.begin_progress(sess)
    manager._append_event(sess, {'type': 'sources', 'items': [{'n': 1, 'title': 'Paper A', 'url': 'https://example.org/paper', 'rag_doc': 'card-a.md'}]})
    manager._persist_locked()
    restored = ws.ChatManager().snapshot(sid)
    assert len(restored['progress']) == 2
    assert restored['progress'][-1]['status'] == 'stopped'
    assert restored['progress'][-1]['events'][0]['items'][0]['rag_doc'] == 'card-a.md'


def test_tool_start_is_emitted_before_search_and_no_private_fields():
    events = []
    session = object.__new__(ChatSession)
    def search(query, count):
        assert events[-1]['type'] == 'tool_start'
        return 'Paper A'
    session.tools = SimpleNamespace(search_papers=search, sources=[])
    session._emit = events.append
    session._exec_once({'action': 'search_papers', 'query': 'momentum', 'reasoning': 'hidden'})
    assert events[0]['detail'] == 'momentum'
    assert events[-1]['type'] == 'tool'
    assert 'hidden' not in json.dumps(events)
