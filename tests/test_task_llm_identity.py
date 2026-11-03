import json
import pytest
from certalpha.task_llm import freeze, client
from certalpha.llm_adapter import OpenAICompatClient

S={'provider':'campus','endpoint':'https://example.test/v1','model':'fixed','api_key':'test-secret'}

def test_conflicts_and_inheritance():
    t=freeze(S)
    assert freeze(S,previous=t)==t
    for patch in [{'provider':'other'},{'endpoint':'https://other.test/v1'},{'model':'other'}]:
        with pytest.raises(ValueError):freeze({**S,**patch},previous=t)
    with pytest.raises(ValueError):freeze(S,override='old-session-model')

def test_same_model_retry_audit(monkeypatch,tmp_path):
    seen=[]
    def transport(self,payload,tid):
        seen.append(json.loads(payload)['model'])
        if len(seen)==1:raise TimeoutError('test-secret')
        return {'model':'fixed','choices':[{'message':{'content':'ok'},'finish_reason':'stop'}]}
    monkeypatch.setattr(OpenAICompatClient,'_call_racing',transport)
    monkeypatch.setattr('certalpha.llm_adapter.time.sleep',lambda _:None)
    c=client(S,'extract',audit_dir=tmp_path,max_retries=2)
    assert c.chat('s','u')=='ok'
    assert seen==['fixed','fixed']
    records=[json.loads(p.read_text(encoding='utf8')) for p in tmp_path.rglob('*.json') if p.name!='task.json' and '.started.' not in p.name]
    assert sorted(x['status'] for x in records)==['FAILED','RESPONSE_RECEIVED']
    assert all(x['stage']=='extract' and x['provider']=='campus' for x in records)
    assert 'test-secret' not in ''.join(p.read_text(encoding='utf8') for p in tmp_path.rglob('*.json'))

def test_missing_returned_model_explicit(monkeypatch,tmp_path):
    monkeypatch.setattr(OpenAICompatClient,'_call_racing',lambda *a:{'choices':[{'message':{'content':'ok'}}]})
    c=client(S,'summary',audit_dir=tmp_path)
    c.chat('s','u')
    records=[json.loads(p.read_text(encoding='utf8')) for p in tmp_path.rglob('*.json') if p.name!='task.json' and '.started.' not in p.name]
    assert records[0]['returned_model'] is None
    assert records[0]['returned_model_status']=='missing'

def test_client_mutation_rejected_before_transport(monkeypatch,tmp_path):
    def forbidden(*a):raise AssertionError('transport must not run')
    monkeypatch.setattr(OpenAICompatClient,'_call_racing',forbidden)
    c=client(S,'generate',audit_dir=tmp_path,max_retries=1)
    c.model='other'
    with pytest.raises(RuntimeError):c.chat('s','u')

def test_legacy_reader_is_archived_before_generation(monkeypatch,tmp_path):
    from certalpha.paper_reader import initial_reader,save_reader,generate_reader
    monkeypatch.setattr('certalpha.nature_skills.reader_guidance',lambda:'test')
    store={'pdf_sha256':'a'*64,'pages':[{'page_number':1,'text':'Original paper.'}]}
    p=tmp_path/'reader.json';old=initial_reader(store,'title','old-model')
    old['blocks'][0]['translation']='old translation'
    save_reader(p,old)
    class Stub:
        model='fixed'
        identity=freeze(S)['identity']
        task=freeze(S)
        def chat(self,*args):raise RuntimeError('stop')
    with pytest.raises(RuntimeError):generate_reader(store,'title',Stub(),p)
    archived=list(tmp_path.glob('*.legacy.*.json'))
    assert len(archived)==1
    assert json.loads(archived[0].read_text(encoding='utf8'))['model']=='old-model'
    assert json.loads(p.read_text(encoding='utf8'))['model_identity']==Stub.identity

def test_session_override_rejected_without_starting_thread(monkeypatch,tmp_path):
    from scripts import workspace_server as ws
    monkeypatch.setattr(ws,'CHAT_SESSIONS_FILE',tmp_path/'sessions.json')
    manager=ws.ChatManager()
    session=manager._session('case')
    session['model_override']='old-model'
    sid,error=manager.start_turn('hello',S,sid='case')
    assert error['code']=='MODEL_IDENTITY_CONFLICT'
    assert not session['messages']

def test_session_identity_survives_restart(monkeypatch,tmp_path):
    from scripts import workspace_server as ws
    monkeypatch.setattr(ws,'CHAT_SESSIONS_FILE',tmp_path/'sessions.json')
    manager=ws.ChatManager();session=manager._session('case')
    session['llm_task']=freeze(S)
    manager._persist_locked()
    restored=ws.ChatManager()
    assert restored.sessions['case']['llm_task']==session['llm_task']
    _,error=restored.start_turn('hello',{**S,'model':'other'},sid='case')
    assert error['code']=='MODEL_IDENTITY_CONFLICT'
