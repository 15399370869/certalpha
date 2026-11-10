import json
from http.server import ThreadingHTTPServer
import threading
import urllib.error
import urllib.request

import pytest


def test_http_preview_confirmation_and_csrf(tmp_path, monkeypatch):
    from scripts import workspace_server as ws
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps({'roster': [dict(code='000001', exchange='SZ', name='平安银行',
                                                   source='fixture', roster_asof='2026-11-03')]}), encoding='utf8')
    monkeypatch.setenv('CERTALPHA_SECURITY_CATALOG', str(catalog))
    monkeypatch.setattr(ws, 'WORKDIR', tmp_path / 'workspace')
    server = ThreadingHTTPServer(('127.0.0.1', 0), ws.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    base = f'http://127.0.0.1:{server.server_port}'

    def post(action, body, origin=None):
        request = urllib.request.Request(base + '/api/workspace/universe-import/' + action,
            json.dumps(body).encode(), headers={'Content-Type': 'application/json', 'Origin': origin or base})
        with urllib.request.urlopen(request) as response:
            return json.load(response)
    try:
        preview = post('preview', {'text': '000001'})
        saved = post('save', dict(preview_id=preview['id'], name='HTTP股票池',
                                 selections=[{'id': '0', 'canonical': '000001.SZ'}]))
        assert saved['securities'] == ['000001.SZ']
        with urllib.request.urlopen(base + '/api/workspace/universe-import/list') as response:
            assert json.load(response)['pools'][0]['id'] == saved['id']
        with pytest.raises(urllib.error.HTTPError) as error:
            post('preview', {'text': '000001'}, 'https://example.com')
        assert error.value.code == 403
        with pytest.raises(urllib.error.HTTPError) as error:
            post('save', dict(preview_id=preview['id'], name='forged', selections=[{'id': '0', 'canonical': '600519.SH'}]))
        assert error.value.code == 400
    finally:
        server.shutdown(); server.server_close(); thread.join()
