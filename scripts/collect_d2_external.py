"""Capture Baostock inputs without source mixing, row filling or roster pruning."""
from __future__ import annotations
import argparse
import json
import sys
import time
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.public_factor_catalog import file_sha, json_sha


def write(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legacy-inputs', type=Path, required=True)
    p.add_argument('--deps', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--start', default='2017-01-01')
    p.add_argument('--end', required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--worker-stock', help=argparse.SUPPRESS)
    a = p.parse_args()
    import numpy as np
    import socket
    socket.setdefaulttimeout(45)
    sys.path.insert(0, str(a.deps))
    import baostock as bs
    with np.load(a.legacy_inputs/'panels.npz', allow_pickle=False) as pack:
        stocks = pack['stocks'].tolist()
    plan = dict(schema='d2-external-capture/v1', provider='baostock',
                start=a.start, end=a.end, stocks=stocks,
                roster_origin_sha256=file_sha(a.legacy_inputs/'panels.npz'),
                adjustment='raw_ohlc_times_backAdjustFactor_event_state',
                volume='raw_shares', amount='raw_CNY',
                vintage='current_query_reconstruction_not_historical_publication')
    a.out.mkdir(parents=True, exist_ok=a.resume)
    if (a.out/'plan.json').exists():
        if json.loads((a.out/'plan.json').read_text(encoding='utf-8')) != plan:
            raise ValueError('resume plan mismatch')
    else:
        write(a.out/'plan.json', plan)
    def capture(name, fn, params):
        path = a.out/(name+'.json')
        if path.exists():
            old = json.loads(path.read_text(encoding='utf-8'))
            payload = old['payload']
            if old['sha256'] != json_sha(payload) or payload['parameters'] != params:
                raise ValueError('cached response changed: '+name)
            if payload['error_code'] == '0':
                return payload
            # Failed attempts are immutable evidence; retry in the same pending
            # capture only after archiving them outside the selected responses.
            archive = a.out/'parts'/('failed_'+name.replace('/','_')+'_'+str(time.time_ns())+'.json')
            path.rename(archive)
        attempts = []
        for attempt in range(3):
            r = fn(**params)
            rows = []
            while r.error_code == '0' and r.next():
                rows.append(r.get_row_data())
            payload = dict(provider='baostock', endpoint=fn.__name__, parameters=params,
                           columns=r.fields, rows=rows, error_code=r.error_code,
                           error_msg=r.error_msg, received_at=datetime.now(timezone.utc).isoformat())
            if r.error_code == '0': break
            attempts.append(dict(payload))
            bs.logout(); time.sleep(1); bs.login()
        payload['failed_attempts'] = attempts
        write(path, dict(payload=payload, sha256=json_sha(payload)))
        if payload['error_code'] != '0':
            raise RuntimeError('upstream request failed: '+name+' '+payload['error_msg'])
        return payload
    login = bs.login()
    if login.error_code != '0':
        raise RuntimeError('Baostock login failed: '+login.error_msg)
    try:
        if a.worker_stock:
            c = a.worker_stock
            if c not in stocks or not c.startswith(('0','3','6')):
                raise ValueError('unsupported stock: '+c)
            code = ('sh.' if c.startswith('6') else 'sz.')+c
            capture('parts/basic_'+c, bs.query_stock_basic, dict(code=code))
            capture(c+'_bars', bs.query_history_k_data_plus, dict(code=code,
                fields='date,code,open,high,low,close,volume,amount,tradestatus,isST',
                start_date=a.start,end_date=a.end,frequency='d',adjustflag='3'))
            capture(c+'_adjust', bs.query_adjust_factor,
                dict(code=code,start_date='1990-01-01',end_date=a.end))
            return
        # Calendar endpoint truncates long requests to 2000 calendar rows.
        # Archive bounded original queries, then join without filling any date.
        parts = a.out/'parts'; parts.mkdir(exist_ok=a.resume)
        calendars = []
        for year in range(int(a.start[:4]), int(a.end[:4])+1):
            calendars.append(capture('parts/calendar_'+str(year), bs.query_trade_dates,
                dict(start_date=max(a.start, f'{year}-01-01'), end_date=min(a.end, f'{year}-12-31'))))
        calendar = dict(provider='baostock', endpoint='query_trade_dates',
            parameters=dict(start_date=a.start, end_date=a.end), columns=['calendar_date','is_trading_day'],
            rows=[row for p in calendars for row in p['rows']],
            error_code='0' if all(p['error_code']=='0' for p in calendars) else 'CHUNK_ERROR',
            error_msg='', received_at=datetime.now(timezone.utc).isoformat(), chunks=calendars)
        if not (a.out/'calendar.json').exists():
            write(a.out/'calendar.json',dict(payload=calendar, sha256=json_sha(calendar)))
        # The upstream socket loop can spin forever on EOF. Each stock runs in
        # a bounded child process. Anonymous provider sessions are serialized:
        # parallel login/logout can invalidate another request's session.
        import subprocess
        from concurrent.futures import ThreadPoolExecutor, as_completed
        def collect_stock(c):
            paths = [a.out/('parts/basic_'+c+'.json'), a.out/(c+'_bars.json'), a.out/(c+'_adjust.json')]
            if all(p.exists() and json.loads(p.read_text(encoding='utf-8'))['payload']['error_code']=='0' for p in paths):
                return c
            command = [sys.executable, str(Path(__file__).resolve()), '--legacy-inputs', str(a.legacy_inputs),
                '--deps', str(a.deps), '--out', str(a.out), '--start', a.start, '--end', a.end,
                '--resume', '--worker-stock', c]
            for attempt in range(2):
                try:
                    result = subprocess.run(command, capture_output=True, timeout=90,
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
                        env={**os.environ,'PYTHONIOENCODING':'utf-8'})
                    if result.returncode == 0: return c
                    reason = result.stderr.decode('utf-8',errors='replace')[-2000:]
                except subprocess.TimeoutExpired:
                    reason = 'worker exceeded 90 seconds; process terminated, no data fabricated'
                write(parts/(f'failure_{c}_{time.time_ns()}.json'),dict(stock=c,attempt=attempt,reason=reason))
            raise RuntimeError('capture failed: '+c)
        errors = []
        with ThreadPoolExecutor(max_workers=1) as pool:
            jobs = {pool.submit(collect_stock,c):c for c in stocks}
            for i,job in enumerate(as_completed(jobs),1):
                try: job.result()
                except Exception as exc: errors.append(str(exc))
                if i % 10 == 0: print(f'[capture] {i}/{len(stocks)}; errors={len(errors)}',flush=True)
        if errors:
            write(parts/('failures_'+str(time.time_ns())+'.json'),dict(errors=errors))
            raise RuntimeError('incomplete capture; resume preserves successful responses')
        masters = [json.loads((parts/('basic_'+c+'.json')).read_text(encoding='utf-8'))['payload'] for c in stocks]
        master = dict(provider='baostock', endpoint='query_stock_basic', parameters=dict(stocks=stocks),
            columns=masters[0]['columns'], rows=[row for p in masters for row in p['rows']],
            error_code='0' if all(p['error_code']=='0' for p in masters) else 'CHUNK_ERROR',
            error_msg='', received_at=datetime.now(timezone.utc).isoformat(), chunks=masters)
        if not (a.out/'basic.json').exists():
            write(a.out/'basic.json',dict(payload=master, sha256=json_sha(master)))
    finally:
        bs.logout()
    selected = ['plan.json','calendar.json','basic.json'] + [c+s+'.json' for c in stocks for s in ('_bars','_adjust')]
    manifest = dict(plan_sha256=file_sha(a.out/'plan.json'), collector_sha256=file_sha(Path(__file__)),
                    client_version=getattr(bs, '__version__', 'unknown'),
                    files={name:file_sha(a.out/name) for name in sorted(selected)})
    if (a.out/'manifest.json').exists():
        if json.loads((a.out/'manifest.json').read_text(encoding='utf-8')) != manifest:
            raise ValueError('capture manifest mismatch')
    else:
        write(a.out/'manifest.json', manifest)
    print(json.dumps(dict(captured=len(stocks), out=str(a.out))), flush=True)


if __name__ == '__main__':
    main()
