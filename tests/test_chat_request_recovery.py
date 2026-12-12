"""Restart receipt regression: real HTTP handler and worker, counted local model double."""
from pathlib import Path
import json, os, subprocess, sys, time, urllib.request, http.client
from concurrent.futures import ThreadPoolExecutor
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def serve(directory, phase):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from certalpha.llm_adapter import OpenAICompatClient
    from scripts import workspace_server as ws
    from certalpha import chat_subagents, workspace_usage
    workspace_usage.DEFAULT_PATH = directory / "llm_usage.jsonl"
    ws.WORKDIR=directory
    ws.CHAT_SESSIONS_FILE=directory/'legacy.json'
    ws._llm_snapshot=lambda: dict(provider='test',model='counted',endpoint='http://localhost',api_key='test')
    class CountingProvider(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert self.path.endswith('/chat/completions') and payload['model'] == 'counted'
            with (directory / 'calls').open('a', encoding='utf8') as calls:
                calls.write('provider-call\n')
                calls.flush()
                os.fsync(calls.fileno())
            response = json.dumps({'model':'counted','choices':[{'message':{'content':'counted reply'}}]}).encode()
            self.send_response(200)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    provider = ThreadingHTTPServer(('127.0.0.1', 0), CountingProvider)
    Thread(target=provider.serve_forever, daemon=True).start()
    def model_turn(role, root, history_file, sid, message, history, settings, stopped):
        client = OpenAICompatClient(api_key='test', model='counted', stream=False, max_retries=1,
                                    base_url=f'http://127.0.0.1:{provider.server_port}')
        answer = client.chat('test', message)
        if phase == 'before-commit':
            os._exit(75)
        return dict(text=answer, model=client.last_model)
    chat_subagents.run = model_turn
    class Handler(ws.Handler):
        chats=ws.ChatManager()
        def _json(self, body, code=200):
            if phase in {'lost','before-commit'} and self.command=='POST' and code==200:
                # No bytes or headers are written to the client before process death.
                end=time.monotonic()+12
                while time.monotonic()<end:
                    if self.chats.snapshot(body['id'])['status']=='done':
                        os._exit(73)
                    time.sleep(.01)
                os._exit(74)
            return super()._json(body,code)
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        (directory/phase).write_text(str(server.server_port));server.serve_forever()

@pytest.mark.parametrize(('phase','exit_code'), [('lost',73), ('before-commit',75)])
def test_lost_ack_and_process_restart(tmp_path, phase, exit_code):
    def start(phase):
        proc=subprocess.Popen([sys.executable,__file__,str(tmp_path),phase],cwd=ROOT)
        for _ in range(600):
            f=tmp_path/phase
            if f.exists() and f.read_text(): return proc,'http://127.0.0.1:'+f.read_text()
            if proc.poll() is not None:break
            time.sleep(.05)
        proc.kill();proc.wait();pytest.fail('server did not start')
    body=dict(requestId='lost-ack',message='hello',sessionId='',childRole='stock-inquiry')
    def post(url,b):
        req=urllib.request.Request(url+'/api/workspace/chat',json.dumps(b).encode(),{'Content-Type':'application/json','Origin':url})
        return json.load(urllib.request.urlopen(req,timeout=20))
    p,url=start(phase)
    try:
        with pytest.raises((http.client.RemoteDisconnected,ConnectionResetError)):post(url,body)
        assert p.wait(timeout=5)==exit_code
    finally:
        if p.poll() is None:p.kill();p.wait()
    p,url=start('retry')
    try:
        result=post(url,body)
        if phase == 'lost':
            assert [m['text'] for m in result['messages']] == ['hello', 'counted reply']
            assert result['requestReceipt']['result'] == {'status':'done','messageId':result['messages'][-1]['id']}
        else:
            assert result['status'] == 'stopped'
            assert result['requestReceipt']['state'] == 'interrupted'
            assert result['requestReceipt']['result'] is None
        assert (tmp_path/'calls').read_text().splitlines()==['provider-call']
        usage = (tmp_path / "llm_usage.jsonl").read_text(encoding="utf8").splitlines()
        assert [json.loads(row)["model"] for row in usage] == ["counted"]
        with pytest.raises(urllib.error.HTTPError) as conflict: post(url,{**body,'message':'changed'})
        assert conflict.value.code==409
    finally:p.terminate();p.wait(timeout=8)

def test_concurrent_reservation_survives_eviction_window(tmp_path):
    from certalpha.chat_store import ChatStore
    store=ChatStore(tmp_path/'sessions.json')
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(lambda _:store.reserve('race','hash'),range(20)))
    assert rows.count(None)==1
    for i in range(20):store.reserve(str(i),'hash')
    assert store.reserve('race','hash')==('hash',None,'reserved',None)

def test_only_changed_session_written_and_deleted_retry_blocked(monkeypatch,tmp_path):
    from scripts import workspace_server as ws
    monkeypatch.setattr(ws,'WORKDIR',tmp_path)
    monkeypatch.setattr(ws,'CHAT_SESSIONS_FILE',tmp_path/'sessions.json')
    cm=ws.ChatManager()
    cm._session('untouched')
    snap,status=cm.submit_once('rid','hash','hello',llm={})
    assert status==200
    saved=cm._persistable
    def guard(s):
        assert s['id']!='untouched'
        return saved(s)
    monkeypatch.setattr(cm,'_persistable',guard)
    cm.rename(snap['id'],'changed')
    cm.delete(snap['id'])
    assert cm.submit_once('rid','hash','hello',llm={})[1]==410
    assert set(ws.ChatManager().sessions)=={'untouched'}

if __name__=='__main__':serve(Path(sys.argv[1]),sys.argv[2])
