"""Bulk SH/SZ financial statements via AKShare; bounded, resumable snapshots."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.forward_financial_snapshots import ENDPOINTS, classify, coverage, periods, save, sha, verified_capture
from certalpha.forward_signal_timing import collection_allowed,collection_contract


def worker(a):
    import requests
    original = requests.sessions.Session.request
    counter = 0
    a.out.mkdir(parents=True, exist_ok=True)
    def request(session, method, url, **kwargs):
        nonlocal counter
        kwargs['timeout'] = (10, 25)
        response = original(session, method, url, **kwargs)
        counter += 1
        wire = a.out/f'wire_{counter:03d}.body'
        wire.write_bytes(response.content)
        save(wire.with_suffix('.json'), dict(url=response.url, status=response.status_code,
             sha256=sha(wire), observed_at_utc=datetime.now(timezone.utc).isoformat()))
        return response
    requests.sessions.Session.request = request
    import akshare as ak
    frame = getattr(ak, a.worker)(date=a.period.replace('-', ''))
    stamp = datetime.now(timezone.utc).isoformat()
    from zoneinfo import ZoneInfo
    timing=collection_contract(getattr(a,'active',None),a.day)
    if not collection_allowed(a.day,datetime.fromisoformat(stamp),timing):
        raise ValueError('capture crossed session date')
    if not {'股票代码', '公告日期'}.issubset(frame.columns):
        raise ValueError('financial response schema changed')
    records = json.loads(frame.to_json(orient='records', date_format='iso', force_ascii=False))
    roster = json.loads(a.roster.read_text(encoding='utf-8'))['roster']
    save(a.out/'data.json', dict(endpoint=a.worker, report_period=a.period, observed_at_utc=stamp,
         sdk_version=ak.__version__, records=records, roster_sha256=sha(a.roster)))
    rows = classify(records, roster, a.period, stamp)
    normalized = dict(endpoint=a.worker, period=a.period, day=a.day, rows=rows, coverage=coverage(rows, roster))
    save(a.out/'normalized.json', normalized)
    save(a.out/'success.json', dict(files={p.name:sha(p) for p in a.out.iterdir() if p.is_file() and p.name != 'worker.log'},
                                  endpoint=a.worker, period=a.period, day=a.day, roster_sha256=sha(a.roster)))


def collect(a):
    from zoneinfo import ZoneInfo
    timing=collection_contract(getattr(a,'active',None),a.day)
    if not collection_allowed(a.day,datetime.now(timezone.utc),timing):
        raise ValueError('only current-session financial observations may be captured')
    roster_doc = json.loads(a.roster.read_text(encoding='utf-8'))
    if roster_doc['day'] != a.day or not roster_doc['roster']:
        raise ValueError('missing current-session roster')
    a.out.mkdir(parents=True, exist_ok=True)
    plan = dict(day=a.day, periods=periods(a.day), endpoints=list(ENDPOINTS), roster_sha256=sha(a.roster))
    if (a.out/'plan.json').exists():
        if json.loads((a.out/'plan.json').read_text(encoding='utf-8')) != plan:
            raise ValueError('financial snapshot plan changed')
    else:
        save(a.out/'plan.json', plan)
    selected, failures = {}, []
    start = time.monotonic()
    for period in plan['periods']:
        for endpoint in ENDPOINTS:
            key = endpoint+'/'+period
            target = a.out/endpoint/period
            for receipt in sorted(target.glob('attempt_*/success.json')):
                meta = json.loads(receipt.read_text(encoding='utf-8'))
                if any(meta[k] != v for k, v in dict(day=a.day, endpoint=endpoint, period=period, roster_sha256=sha(a.roster)).items()):
                    raise ValueError('financial receipt scope changed')
                verified_capture(receipt.parent)
                selected[key] = str(receipt.parent)
                break
            if key in selected:
                continue
            remaining = a.budget_seconds-(time.monotonic()-start)
            if remaining <= 0:
                continue
            dest = target/('attempt_'+str(time.time_ns()))
            dest.mkdir(parents=True)
            cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker', endpoint,
                   '--period', period, '--day', a.day, '--roster', str(a.roster), '--out', str(dest)]
            if getattr(a,'active',None):cmd.extend(['--active',str(a.active)])
            with (dest/'worker.log').open('w', encoding='utf-8') as log:
                try:
                    r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=min(180,remaining),
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0), env={**os.environ,'PYTHONIOENCODING':'utf-8'})
                    if r.returncode:
                        raise ValueError('supplier worker failed; see worker.log')
                    verified_capture(dest)
                    selected[key] = str(dest)
                except (subprocess.TimeoutExpired, ValueError) as exc:
                    row = dict(endpoint=endpoint, period=period, reason=str(exc), path=str(dest))
                    save(dest/'failure.json', row)
                    failures.append(row)
    snapshots = {k:verified_capture(v) for k,v in selected.items()}
    complete = len(selected) == len(ENDPOINTS)*len(plan['periods'])
    gaps = {k:v['coverage'] for k,v in snapshots.items()}
    report = dict(day=a.day, status='CAPTURED_WITH_COVERAGE_REPORT' if complete else 'PARTIAL',
        requested_tables=len(ENDPOINTS)*len(plan['periods']), captured_tables=len(selected), selected=selected,
        coverage=gaps, failures=failures, snapshot_only=True, historical_pit_certified=False,
        full_stock_period_coverage=complete and all(not v['missing_or_quarantined'] for v in gaps.values()))
    save(a.out/('report_'+str(time.time_ns())+'.json'), report)
    tmp=a.out/'latest.tmp';tmp.write_text(json.dumps(report,ensure_ascii=False),encoding='utf-8');os.replace(tmp,a.out/'latest.json')
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--roster',type=Path,required=True);p.add_argument('--day',required=True)
    p.add_argument('--worker',choices=ENDPOINTS);p.add_argument('--period');p.add_argument('--active',type=Path)
    p.add_argument('--budget-seconds',type=int,default=900);a=p.parse_args()
    a.out=a.out.resolve();a.roster=a.roster.resolve()
    if a.worker:
        worker(a);return 0
    report=collect(a)
    print(json.dumps({k:v for k,v in report.items() if k not in ('selected','coverage')},ensure_ascii=False))
    return 0 if report['captured_tables']==report['requested_tables'] else 2


if __name__=='__main__':
    raise SystemExit(main())
