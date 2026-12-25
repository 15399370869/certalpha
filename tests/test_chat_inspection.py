import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import urlencode

import pytest

from certalpha import chat_subagents, workspace_usage
from certalpha.chat_market_evidence import market_evidence
from certalpha.chat_side_read import attempts, freeze_boundary
from certalpha.llm_adapter import LLMCancelled, clear_cancel, request_cancel
from certalpha.task_llm import client
from scripts import workspace_server as ws


def save(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body), encoding='utf8')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_conflict_at_row_200_and_versioned_lookup(tmp_path):
    folder = tmp_path/'certalpha_runs/three_source_daily/runs/20261201T180000000000Z'
    day = '2026-12-01'
    stocks = [f'{i:06d}' for i in range(1, 68)]
    save(folder/'plan.json', dict(dates=[day], securities=stocks, query_asof=day+'T16:00:00+08:00'))
    save(folder/'update_receipt.json', dict(status='FAILED', ended_at=day+'T18:10:00Z'))
    save(folder/'cross_source_report.json', dict(status='BLOCKED'))
    rows = [dict(instrument=code, date=day, source=source, open=10, close=10, high=12, low=9, volume=20, amount=200)
            for code in stocks for source in ('SINA','BAOSTOCK','TENCENT')]
    rows[199]['close'] = 11
    save(folder/'observations.json', {'rows':rows})
    query = dict(project=tmp_path, as_of=day+'T18:11:00Z')
    summary = market_evidence(**query)
    assert (summary['coverage'], summary['price_conflicts'], summary['missing']) == (1, 1, 0)
    assert summary['status'] == 'BLOCKED' and summary['run_status'] == 'FAILED'
    issue, = summary['examples']
    lookup = dict(ref=summary['evidence_id'], code=issue['instrument'], day=issue['date'])
    assert market_evidence(**query, **lookup)['rows'] == rows[198:201]
    with pytest.raises(ValueError):
        market_evidence(project=tmp_path, as_of=day+'T18:09:59Z', **lookup)
    rows[0]['amount'] += 1
    save(folder/'observations.json', {'rows':rows})
    with pytest.raises(ValueError, match='已变化'):
        market_evidence(**query, **lookup)


@pytest.mark.parametrize('mode', ['retry','cancel','timeout','partial'])
def test_physical_provider_attempts(tmp_path, monkeypatch, mode):
    received = threading.Event()
    finished = threading.Event()
    calls = []
    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            calls.append(time.monotonic())
            self.rfile.read(int(self.headers['Content-Length']))
            if mode == 'partial':
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream')
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n')
                received.set()
                return
            if mode == 'timeout':
                received.set()
                finished.wait(5)
                return
            if len(calls) == 1:
                self.send_response(429)
                self.send_header('Retry-After', '1')
                self.end_headers()
                received.set()
                return
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(dict(model='test-model', usage={'total_tokens':17},
                  choices=[dict(message=dict(content='ok'),finish_reason='stop')])).encode())

    monkeypatch.setattr(workspace_usage,'record',lambda *a: None)
    with ThreadingHTTPServer(('127.0.0.1',0), Provider) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        settings = dict(endpoint=f'http://127.0.0.1:{server.server_port}/v1', model='test-model',
                        api_key='fixture-secret', provider='fixture', _receipt='request-1')
        bound = client(settings, 'research_chat', audit_dir=tmp_path/'llm_audit', stream=False,
                       max_retries=2, timeout_s=.4 if mode=='timeout' else 5)
        errors = []
        def run():
            try:
                assert bound.chat('private-system','private-question') == 'ok'
            except BaseException as exc:
                errors.append(exc)
            finally:
                clear_cancel()
        worker = threading.Thread(target=run)
        worker.start()
        try:
            assert received.wait(3)
            if mode=='cancel':
                end = time.monotonic()+2
                while time.monotonic()<end and not any(row['http_status']==429 for row in attempts(tmp_path,bound.task['task_id'])):
                    time.sleep(.01)
                request_cancel(worker.ident)
            worker.join(5)
            assert not worker.is_alive()
        finally:
            finished.set()
            server.shutdown()
    records = attempts(tmp_path, bound.task['task_id'])
    assert all(r['request_id']=='request-1' for r in records)
    assert len({r['call_id'] for r in records}) == 1
    assert len(records) == len(calls) == (2 if mode=='retry' else 1)
    if mode=='retry':
        assert not errors
        assert [r['attempt_number'] for r in records]==[1,2]
        assert [r['http_status'] for r in records]==[429,200]
        assert records[0]['retry_after_s']==1 and records[1]['wait_before_s']>=.99
        assert records[1]['provider_usage']=={'total_tokens':17}
    elif mode=='cancel':
        assert isinstance(errors[0], LLMCancelled)
    elif mode=='partial':
        assert isinstance(errors[0], RuntimeError)
        assert records[0]['partial_response'] is True and records[0]['http_status']==200
        assert records[0]['outcome']=='unknown'
    else:
        assert isinstance(errors[0], RuntimeError)
        assert records[0]['outcome']=='unknown' and records[0]['provider_usage'] is None
    for path in (tmp_path/'llm_audit').rglob('*.json'):
        data = path.read_text()
        assert not any(s in data for s in ('fixture-secret','private-system','private-question'))


def test_side_question_during_active_turn(tmp_path, monkeypatch):
    root = tmp_path/'replay'
    summary = dict(stocks=9, factor_count=5, settled_accounts=4, net_return_median=.01,
                   valuation_day='2020-01-10', signal_day='2020-01-02', frozen_contract_sha256='a'*64,
                   recalculated_at='2020-01-11T12:00:00Z', status='REPLAY_COMPLETED', formal_forward_evidence=False)
    def publish():
        digest = save(root/'replay_summary.json', summary)
        save(root/'delivery.json',dict(status='REPLAY_COMPLETED',records={'replay_summary.json':{'sha256':digest}}))
        return digest
    original = publish()
    save(tmp_path/'certalpha_runs/simulation_dashboard/catalog.json', {'datasets':[
         dict(id='fixture', root=str(root), continuous_journals=True)]})
    assert 'replay' not in freeze_boundary(tmp_path, [], '2020-01-10T00:00:00Z')
    monkeypatch.setattr(ws,'WORKDIR',tmp_path)
    monkeypatch.setattr(ws,'PKG_ROOT',tmp_path)
    monkeypatch.setattr(ws,'CHAT_SESSIONS_FILE',tmp_path/'chats.json')
    manager = ws.ChatManager()
    sess = manager._session('fixture')
    manager._append_message(sess, dict(role='assistant',text='先前结果',ts=1))
    parent_id = sess['messages'][-1]['id']
    started, release = threading.Event(), threading.Event()
    def child(*args):
        started.set()
        assert release.wait(5)
        return dict(text='主对话完成')
    monkeypatch.setattr(chat_subagents, 'run', child)
    sid, err = manager.start_turn('查看股票', {}, sid='fixture', child_role='stock-inquiry')
    try:
        assert err is None and started.wait(3)
        before = manager.snapshot(sid)
        summary.update(valuation_day='2020-01-15',net_return_median=.09)
        publish()
        replies = []
        handler = SimpleNamespace(chats=manager,_json=lambda obj,*args:replies.append(obj))
        ws.Handler._api_get(handler,'/api/workspace/chat-side-question',urlencode(dict(sessionId=sid,question='本期收益是多少？')))
        answer, = replies
        assert answer['status']=='running' and '+1.0000%' in answer['answer'] and '2020-01-10' in answer['answer']
        assert answer['parent_message_id']==parent_id and answer['evidence_sha256']==original
        after = manager.snapshot(sid)
        assert before['messages']==after['messages'] and after['status']=='running'
    finally:
        release.set()
        for _ in range(300):
            if manager.snapshot(sid)['status']!='running':
                break
            time.sleep(.01)
    assert manager.snapshot(sid)['messages'][-1]['text']=='主对话完成'
