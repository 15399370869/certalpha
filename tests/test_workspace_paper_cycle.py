"""Exercise the real HTTP and ledger code with a disposable account and staged feed."""
import json
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import Request, urlopen

from certalpha import paper_trading as paper, paper_account_management as accounts
from scripts.workspace_server import Handler
from test_portfolio_execution_layer import _panel


def test_freeze_fill_and_retry(tmp_path, monkeypatch):
    store = paper.PaperTrading(tmp_path / 'paper.sqlite3')
    for module in (paper, accounts):
        monkeypatch.setattr(module, 'PaperTrading', lambda: store)
    _, panel = _panel(85, 5)
    n = 80
    monkeypatch.setattr(paper, 'query', lambda config, end: (panel.iloc[:n], []))
    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        origin = f'http://127.0.0.1:{server.server_port}'

        def request(suffix, body=None):
            url = origin + '/api/workspace/paper-trading' + suffix
            req = Request(url, None if body is None else json.dumps(body).encode(),
                          {'Content-Type': 'application/json', 'Origin': origin})
            with urlopen(req, timeout=30) as response:
                return json.load(response)
        try:
            created = request('', dict(name='test', top_n=2, factors=[dict(expression='rank(close)')]))
            contract = created['contract']
            path = '/' + contract['id']
            assert created['last']['mode'] == 'INITIALIZED'
            assert created['last']['journal'] is None
            n += 1
            assert request(path + '/advance', {})['advanced'] == 1
            filled = request(path)
            assert filled['code_binding_matches'] and filled['contract'] == contract
            first = filled['last']
            assert first['previous_hash'] == created['last']['hash']
            assert first['day'] == str(panel.index[80].date())
            assert first['journal']['trades'] and first['journal']['positions']
            assert request(path + '/advance', {})['advanced'] == 0
            assert request(path)['last']['hash'] == first['hash']
            n += 1
            assert request(path + '/advance', {})['advanced'] == 1
            assert request(path)['last']['previous_hash'] == first['hash']
            print('first fill', first['day'], len(first['journal']['trades']), 'trades')
        finally:
            server.shutdown()
