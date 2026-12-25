import json
import threading
from types import SimpleNamespace
from certalpha.workspace_events import status_snapshot, is_busy
from certalpha.workspace_usage import record, overview

def test_snapshot_is_content_free_and_busy_checks_all_records():
    runner=SimpleNamespace(lock=threading.Lock(),runs={
        str(i):dict(status='running' if i==0 else 'success',stdout='secret prompt',stderr='secret key',
                    live={'credential':'secret value'},state_history=[]) for i in range(250)})
    chats=SimpleNamespace(lock=threading.Lock(),sessions={'s':dict(status='done',messages=[{'text':'secret question'}],
                                      events=[{'ts':'1','preview':'secret document'}])})
    value=status_snapshot(runner,chats)
    assert len(value['tasks'])==200
    assert 'secret' not in json.dumps(value)
    assert is_busy(runner,chats)
    first=value['chats'][0]['revision']
    chats.sessions['s']['events'][0]['ts']='2'
    assert status_snapshot(runner,chats)['chats'][0]['revision']!=first

def test_usage_preserves_unknown_and_never_logs_request_content(tmp_path):
    path=tmp_path/'usage.jsonl'
    record('fixture',{'usage':{'total_tokens':12,'prompt_tokens':7,'completion_tokens':5},'choices':['secret']},path)
    record('fixture',{'usage':{'total_tokens':-1},'secret':'key'},path)
    row=overview(path)['models'][0]
    assert row==dict(model='fixture',responses=2,tokens=12,unknown=1)
    assert 'secret' not in path.read_text('utf-8')



def test_usage_skips_incomplete_and_corrupt_rows(tmp_path):
    path=tmp_path/'usage.jsonl'
    path.write_text('[]\n{}\nnot json\n{"model":"fixture","total_tokens":-1}\n',encoding='utf-8')
    assert overview(path)==dict(models=[],responses=0)
