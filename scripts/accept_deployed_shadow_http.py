"""Accept an already running loopback service, without starting a test server."""
from pathlib import Path
import argparse, hashlib, json, time, urllib.request, urllib.error, re

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base = 'http://127.0.0.1:8600'
    def request(path, body=None, origin=True, raw=False):
        headers = {'Content-Type': 'application/json'}
        if origin: headers['Origin'] = base
        req = urllib.request.Request(base + path, headers=headers,
            data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                data = response.read()
                return response.status, data if raw else json.loads(data)
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode('utf-8', errors='replace')
    status, html = request('/', raw=True)
    assert status == 200
    assets = re.findall(r'(?:src|href)="(/assets/[^\"]+)"', html.decode())
    assert assets, 'built frontend assets absent'
    frontend = {asset: request(asset, raw=True)[0] for asset in assets}
    assert all(status == 200 for status in frontend.values())
    records = []
    for ident in ('production_candidate_local', 'three_source_raw_inference'):
        endpoint = '/api/workspace/online-shadow/' + ident
        status, before = request(endpoint)
        assert status == 200 and not before['running']
        denied, _ = request(endpoint + '/advance', {'model_id': 'unauthorized_override'})
        csrf, _ = request(endpoint + '/advance', {}, origin=False)
        assert denied == 400 and csrf == 403
        receipts = []
        for _ in range(2):
            accepted, submitted = request(endpoint + '/advance', {})
            assert accepted == 202, submitted
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                _, after = request(endpoint)
                if not after['running']: break
                time.sleep(.2)
            else: raise TimeoutError('deployed worker did not finish')
            receipt = next(r for r in after['runs'] if r['run_id'] == submitted['run_id'])
            assert receipt['status'] == 'PREDICTED', receipt
            assert len(after['predictions']) == len(before['predictions'])
            receipts.append(receipt)
        records.append({'account': ident, 'status': 'PASS', 'override_rejected': denied,
            'missing_origin_rejected': csrf, 'prediction_count_before': len(before['predictions']),
            'prediction_count_after': len(after['predictions']), 'receipts': receipts})
    paths = ['scripts/workspace_server.py', 'scripts/_ws_run_factor.py',
        'scripts/confirmation_worker.py', 'certalpha/confirmation_runtime.py',
        'certalpha/formula_confirmation_replay.py', 'certalpha/statistical_validation.py',
        'certalpha/online_shadow_web.py', 'certalpha/production_candidate.py',
        'certalpha/three_source_gate.py', 'webapp-ui/dist/index.html']
    report = {'status': 'PASS_LOCAL_SHADOW_HTTP', 'base_url': base, 'temporary_test_server': False,
        'frontend_assets': frontend, 'accounts': records,
        'code_sha256': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        'scope': 'actual 8600 service -> registered worker -> persisted shadow prediction; no broker fills',
        'trading_authorized': False, 'formal_delta_u': None, 'independent_effectiveness_established': False}
    (args.out/'http_acceptance.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': report['status'], 'accounts': len(records), 'assets': len(frontend)}))

if __name__ == '__main__': main()
