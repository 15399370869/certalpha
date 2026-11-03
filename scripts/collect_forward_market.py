"""Resumable Baostock daily OHLCV, status, adjustment and corporate-action capture.

One bounded worker per batch shares a session. No parallel anonymous logins.
Failed/currently stale results are retained and retried in new attempt folders.
"""
from datetime import datetime, timezone
from datetime import timedelta
from pathlib import Path
import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,allow_nan=False)


def worker(a):
    sys.path.insert(0,str(a.deps));socket.setdefaulttimeout(25)
    import baostock as bs
    login=bs.login()
    if login.error_code!='0':raise ValueError(login.error_msg)
    def capture(name,fn,params):
        q=fn(**params);rows=[]
        while q.error_code=='0' and q.next():rows.append(q.get_row_data())
        body=dict(endpoint=fn.__name__,parameters=params,fields=q.fields,rows=rows,
                  error_code=q.error_code,error_msg=q.error_msg,observed_at_utc=datetime.now(timezone.utc).isoformat())
        save(a.out/(name+'.json'),body)
        if q.error_code!='0':raise ValueError(name+': '+q.error_msg)
        return body
    try:
        for year in range(int(a.start[:4]),int(a.day[:4])+1):
            name='calendar_'+str(year)
            if not (a.out/(name+'.json')).exists():
                capture(name,bs.query_trade_dates,dict(start_date=f'{year}-01-01',end_date=f'{year}-12-31'))
        previous=read(a.previous_report).get('selected',{}) if a.previous_report else {}
        for code in a.codes.split(','):
            folder=a.out/code
            if folder.exists():continue
            folder.mkdir()
            symbol=('sh.' if code.startswith('6') else 'sz.')+code
            try:
                cached=None;start=a.start
                if code in previous:
                    prior=Path(previous[code]);receipt=read(prior/'success.json')
                    if not all(digest(prior/n)==v for n,v in receipt['files'].items()):raise ValueError('cached source changed')
                    cached=read(prior/'bars.json')
                    end=max(r[0] for r in cached['rows'])
                    if end>=a.day:raise ValueError('cache is not prior-session data')
                    start=(datetime.fromisoformat(end)-timedelta(days=7)).date().isoformat()
                    save(folder/'bars_history.json',cached)
                bars=capture(code+('/bars_increment' if cached else '/bars'),bs.query_history_k_data_plus,dict(code=symbol,
                    fields='date,code,open,high,low,close,preclose,volume,amount,pctChg,tradestatus,isST',
                    start_date=start,end_date=a.day,frequency='d',adjustflag='3'))
                if cached:
                    if cached['fields']!=bars['fields']:raise ValueError('incremental schema drift')
                    history={r[0]:r for r in cached['rows']}
                    for row in bars['rows']:
                        if row[0] in history and history[row[0]]!=row:raise ValueError('vendor revised captured bar: '+row[0])
                        history[row[0]]=row
                    bars={**bars,'rows':[history[d] for d in sorted(history)],
                        'assembly':'exact unchanged overlap plus new sessions',
                        'input_sha256':{'history':digest(folder/'bars_history.json'),'increment':digest(folder/'bars_increment.json')}}
                    save(folder/'bars.json',bars)
                capture(code+'/adjust',bs.query_adjust_factor,dict(code=symbol,start_date=a.start,end_date=a.day))
                for year in range(int(a.start[:4]),int(a.day[:4])+1):
                    capture(code+'/dividends_'+str(year),bs.query_dividend_data,dict(code=symbol,year=str(year),yearType='operate'))
                latest=max((r[0] for r in bars['rows']),default=None)
                if latest!=a.day:raise ValueError('stale or missing latest bar: '+str(latest))
                save(folder/'success.json',{'day':a.day,'files':{p.name:digest(p) for p in folder.glob('*.json')}})
            except Exception as exc:
                save(folder/'failure.json',{'reason':type(exc).__name__+': '+str(exc)})
    finally:bs.logout()


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--roster',type=Path);p.add_argument('--day',required=True);p.add_argument('--start',default='2025-01-01')
    p.add_argument('--deps',type=Path,required=True);p.add_argument('--codes');p.add_argument('--max-stocks',type=int)
    p.add_argument('--budget-seconds',type=int,default=10800);p.add_argument('--previous-report',type=Path);a=p.parse_args()
    if a.codes:return worker(a)
    roster=read(a.roster);roster=roster.get('roster') if isinstance(roster,dict) else roster
    codes=sorted({r['code'] for r in roster if r['exchange'] in {'SH','SZ'}})
    # Removed names with existing holdings must be supplied by the orchestrator.
    a.out.mkdir(parents=True,exist_ok=True)
    plan=dict(day=a.day,start=a.start,codes=codes,roster_sha256=digest(a.roster))
    plan_path=a.out/'plan.json'
    if plan_path.exists() and read(plan_path)!=plan:raise ValueError('capture plan changed; use a new directory')
    if not plan_path.exists():save(plan_path,plan)
    selected={}
    for success in sorted(a.out.glob('attempt_*/[0-9]*/success.json')):
        r=read(success)
        if r['day']==a.day and all(digest(success.parent/n)==v for n,v in r['files'].items()):
            selected.setdefault(success.parent.name,str(success.parent.resolve()))
    pending=[c for c in codes if c not in selected]
    if a.max_stocks:pending=pending[:a.max_stocks]
    start=time.monotonic()
    for offset in range(0,len(pending),25):
        if time.monotonic()-start>=a.budget_seconds:break
        part=a.out/('attempt_'+str(time.time_ns()));part.mkdir()
        command=[sys.executable,'-u',str(Path(__file__).resolve()),'--out',str(part.resolve()),'--day',a.day,
            '--start',a.start,'--deps',str(a.deps),'--codes',','.join(pending[offset:offset+25])]
        if a.previous_report:command+=['--previous-report',str(a.previous_report)]
        with (part/'worker.log').open('w',encoding='utf-8') as log:
            try:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=min(300,max(1,a.budget_seconds-int(time.monotonic()-start))),
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),env={**os.environ,'PYTHONIOENCODING':'utf-8'})
            except subprocess.TimeoutExpired:save(part/'timeout.json',{'status':'BOUNDED_WORKER_TIMEOUT'})
        for success in part.glob('[0-9]*/success.json'):
            selected.setdefault(success.parent.name,str(success.parent.resolve()))
        print(f'captured {len(selected)}/{len(codes)}',flush=True)
    report=dict(day=a.day,requested=len(codes),captured=len(selected),selected=selected,
        missing=[c for c in codes if c not in selected],status='CAPTURED' if len(selected)==len(codes) else 'PARTIAL',
        observed_at_utc=datetime.now(timezone.utc).isoformat(),full_scope_requested=True)
    save(a.out/('report_'+str(time.time_ns())+'.json'),report)
    # This is a mutable convenience pointer, never the evidence itself.
    temp=a.out/'latest.tmp';temp.write_text(json.dumps(report,ensure_ascii=False),encoding='utf-8');os.replace(temp,a.out/'latest.json')
    print(json.dumps({k:v for k,v in report.items() if k not in ['selected','missing']},ensure_ascii=False))


if __name__=='__main__':main()
