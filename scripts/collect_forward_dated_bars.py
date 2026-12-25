"""Bounded, resumable dated raw bars for the current exchange roster."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from collect_hithink_d2_increment import MCP
from certalpha.hithink_increment import envelope, normalize_raw
from certalpha.forward_financial_snapshots import sha, save
from certalpha.forward_signal_timing import collection_allowed,collection_contract


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--roster',type=Path,required=True)
    p.add_argument('--fallback',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--day',required=True);p.add_argument('--start',default='2026-09-04')
    p.add_argument('--active',type=Path);p.add_argument('--budget-seconds',type=int,default=900);a=p.parse_args()
    if a.budget_seconds<=0:p.error('positive budget required')
    from certalpha.forward_daily_service import exclusive
    with exclusive(a.out/'collector.lock') as acquired:
        if not acquired:print('ANOTHER_DATED_COLLECTOR_RUNNING');return 2
        return collect(a)


def collect(a):
    import pandas as pd
    from zoneinfo import ZoneInfo
    a.roster=a.roster.resolve();a.fallback=a.fallback.resolve();a.out=a.out.resolve()
    timing=collection_contract(getattr(a,'active',None),a.day)
    if not collection_allowed(a.day,datetime.now(timezone.utc),timing):raise ValueError('outside registered capture window')
    roster=read(a.roster)
    if roster['day']!=a.day:raise ValueError('wrong roster date')
    fallback=read(a.fallback);run=Path(fallback['run_path']);mapping={}
    for file in (run/'hithink').glob('catalog_*.json'):
        for r in envelope(read(file))['data']['item']:mapping[(r['ticker'],r['exchange'])]=r['thscode']
    codes={r['code']:mapping.get((r['code'],r['exchange'])) for r in roster['roster']}
    if None in codes.values():raise ValueError('unresolved security identity')
    a.out.mkdir(parents=True,exist_ok=True)
    plan=dict(day=a.day,start=a.start,roster_sha256=sha(a.roster),codes=codes,adjust='none',interval='1d')
    if (a.out/'plan.json').exists():
        if read(a.out/'plan.json')!=plan:raise ValueError('dated-bar plan changed')
    else:save(a.out/'plan.json',plan)
    selected={};failures=[]
    for code in codes:
        for receipt in sorted((a.out/code).glob('attempt_*/success.json')):
            r=read(receipt)
            if r['day']!=a.day or r['start']!=a.start or r['thscode']!=codes[code]:raise ValueError('dated receipt scope mismatch')
            if not all(sha(receipt.parent/n)==h for n,h in r['files'].items()):raise ValueError('dated capture changed')
            selected[code]=str(receipt.parent);break
    local=threading.local()
    def one(code):
        dest=a.out/code/('attempt_'+str(time.time_ns()));dest.mkdir(parents=True)
        args=dict(thscode=codes[code],interval='1d',adjust='none',
            start=int(pd.Timestamp(a.start,tz='Asia/Shanghai').timestamp()*1000),
            end=int((pd.Timestamp(a.day,tz='Asia/Shanghai')+pd.Timedelta(hours=23,minutes=59,seconds=59)).timestamp()*1000))
        try:
            if not hasattr(local,'client'):local.client=MCP('a-share')
            response=local.client.call('get_a_share_prices_historical',args)
            stamp=datetime.now(timezone.utc).isoformat()
            save(dest/'response.json',dict(request=args,response=response,observed_at_utc=stamp))
            body=envelope(response)
            frame=normalize_raw(body,code,a.start,a.day)
            if not collection_allowed(a.day,datetime.now(timezone.utc),timing):raise ValueError('capture crossed deadline')
            frame.to_parquet(dest/'raw.parquet',index=False)
            save(dest/'success.json',dict(day=a.day,start=a.start,thscode=codes[code],observed_at_utc=stamp,
                rows=len(frame),latest=str(frame.date.max()) if len(frame) else None,
                files={n:sha(dest/n) for n in ['response.json','raw.parquet']}))
            time.sleep(.08)
            return code,str(dest),None
        except Exception as exc:
            error=dict(code=code,error_type=type(exc).__name__,reason=str(exc)[:350],path=str(dest))
            save(dest/'failure.json',error);return code,None,error
    pending=iter(c for c in codes if c not in selected);deadline=time.monotonic()+a.budget_seconds
    with ThreadPoolExecutor(max_workers=2) as pool:
        running={}
        def enqueue():
            if time.monotonic()>=deadline:return
            code=next(pending,None)
            if code is not None:running[pool.submit(one,code)]=code
        enqueue();enqueue()
        while running:
            done,_=wait(running,return_when=FIRST_COMPLETED)
            for f in done:
                running.pop(f);code,folder,error=f.result()
                if folder:selected[code]=folder
                else:failures.append(error)
                enqueue()
            if len(selected)%100==0:print('dated captures',len(selected),'/',len(codes),flush=True)
    report=dict(day=a.day,start=a.start,requested=len(codes),captured=len(selected),selected=selected,
                missing=sorted(set(codes)-set(selected)),failures=failures,roster_sha256=sha(a.roster),
                status='CAPTURED' if len(selected)==len(codes) else 'PARTIAL')
    save(a.out/('report_'+str(time.time_ns())+'.json'),report)
    temp=a.out/'latest.tmp';temp.write_text(json.dumps(report,ensure_ascii=False),encoding='utf-8');os.replace(temp,a.out/'latest.json')
    print(json.dumps({k:v for k,v in report.items() if k not in ['selected','missing','failures']},ensure_ascii=False))
    return 0 if not report['missing'] else 2


if __name__=='__main__':raise SystemExit(main())
