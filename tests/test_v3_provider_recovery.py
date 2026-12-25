"""Loopback only. No provider credential, model usage file or remote endpoint."""
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from certalpha import llm_adapter as llm, workspace_usage


@pytest.fixture
def provider(monkeypatch):
    queue, calls, usage = [], [], []
    seen = threading.Event()
    monkeypatch.setattr(workspace_usage, 'record', lambda m, body: usage.append(m))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    monkeypatch.setattr(urllib.request, 'urlopen', opener.open)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            calls.append(body['model'])
            step = queue.pop(0) if queue else 500
            seen.set()
            if isinstance(step, int):
                self.send_response(step)
                self.send_header("Retry-After", "0")
                self.end_headers()
                return
            if step == 'slow':
                time.sleep(.6)
            self.send_response(200)
            if step == 'partial':
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"part"}}]}\n\n')
                return
            self.end_headers()
            msg = dict(message=dict(content="ok"), finish_reason='length' if step == 'cut' else 'stop')
            try:
                self.wfile.write(json.dumps(dict(choices=[msg])).encode())
            except OSError:
                pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        threading.Thread(target=server.serve_forever, kwargs={'poll_interval':.02}, daemon=True).start()
        try:
            yield dict(api_key='loopback',base_url=f'http://127.0.0.1:{server.server_port}'), queue, calls, usage, seen
        finally:
            server.shutdown()


def test_repeated_recovery(provider):
    opts, queue, calls, usage, _ = provider
    client = llm.OpenAICompatClient(**opts, model='one', timeout_s=4)
    for _ in range(10):
        queue.extend([429, 503, 'ok'])
        assert client.chat('test','demo') == 'ok'
    assert len(calls) == 30 and usage == ['one']*10
    queue.extend([503]*3 + ['ok'])
    with pytest.raises(RuntimeError) as error:
        client.chat('test','demo')
    assert error.value.http_status == 503 and len(calls) == 33
    assert client.chat('test','demo') == 'ok'


@pytest.mark.parametrize("step", [401, 422, 'cut', 'partial'])
def test_no_replay_after_terminal_or_partial_response(provider, step):
    opts, queue, calls, _, _ = provider
    queue.extend([step,'ok'])
    client = llm.OpenAICompatClient(**opts, model='one', timeout_s=4)
    with pytest.raises(RuntimeError):
        client.chat('test','demo')
    assert calls == ['one']
    assert client.chat('test','demo') == 'ok'


@pytest.mark.parametrize('step', ['cut','partial'])
def test_partial_does_not_switch_model(provider, step):
    opts, queue, calls, _, _ = provider
    queue.extend([step,'ok'])
    client = llm.AutoModelClient(**opts,models=['one','two'])
    with pytest.raises(RuntimeError):
        client.chat('test','demo')
    assert calls == ['one']
    assert client.chat('test','demo') == 'ok'


def test_switch_and_stick(provider):
    opts, queue, calls, _, _ = provider
    queue.extend([503,'ok','ok'])
    client = llm.AutoModelClient(**opts,models=['one','two'])
    assert client.chat('test','demo') == client.chat('test','demo') == 'ok'
    assert calls == ['one','two','two']


def test_deadline_and_cancellation(provider):
    opts, queue, calls, _, seen = provider
    client = llm.OpenAICompatClient(**opts, model='one', timeout_s=.2, max_retries=2)
    queue.extend(['slow','ok','slow','ok'])
    with pytest.raises(RuntimeError):
        client.chat('test','demo')
    assert client.chat('test','demo') == 'ok'
    seen.clear()
    me = threading.get_ident()
    worker = threading.Thread(target=lambda: seen.wait(1) and llm.request_cancel(me))
    worker.start()
    try:
        with pytest.raises(llm.LLMCancelled):
            client.chat('test','demo')
    finally:
        worker.join()
        llm.clear_cancel()
    assert client.chat('test','demo') == 'ok'
    assert len(calls) == 4
