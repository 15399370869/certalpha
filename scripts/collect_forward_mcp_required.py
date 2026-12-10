"""Collect only missing MCP action queries and historical gap windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from datetime import datetime,timezone
from pathlib import Path
import json,os,sys,threading,time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from collect_hithink_d2_increment import MCP
from certalpha.forward_daily_service import exclusive
from certalpha.forward_financial_snapshots import sha,save
from certalpha.forward_mcp_priority import read,action_observation,verified_receipt
from certalpha.forward_state_evidence import select_fallback
from certalpha.hithink_increment import envelope,normalize_raw
from certalpha.forward_signal_timing import collection_allowed,collection_contract


def collect(a):
    import pandas as pd
    a.out=a.out.resolve();a.roster=a.roster.resolve();a.campaign=a.campaign.resolve()
    day=a.day
    timing=collection_contract(getattr(a,'active',None),day,a.campaign)
    if not collection_allowed(day,datetime.now(timezone.utc),timing):raise ValueError('outside registered capture window')
    roster=read(a.roster)
    if roster['day']!=day:raise ValueError('roster day mismatch')
    fallback,_=select_fallback(a.campaign/'fallback_sources'/day,a.roster)
    run=Path(read(fallback)['run_path']);mapping={}
    for p in (run/'hithink').glob('catalog_*.json'):
        for r in envelope(read(p))['data']['item']:mapping[(r['ticker'],r['exchange'])]=r['thscode']
    symbols={r['code']:mapping[(r['code'],r['exchange'])] for r in roster['roster']}
    # Pin the first plan of the day; later admission reports must not erase work.
    plan_path=a.out/'plan.json'
    if plan_path.exists():
        plan=read(plan_path)
        if plan['day']!=day or plan['roster_sha256']!=sha(a.roster) or plan['symbols']!=symbols:raise ValueError('MCP plan scope changed')
    else:
        latest=read(a.campaign/'state_admissions'/day/'latest.json')
        readiness=read(latest['fallback_readiness']);stocks=read(readiness['stocks'])
        existing=read(a.campaign/'dated_sources'/day/'latest.json')
        older=sorted(r['code'] for r in stocks if any(d<existing['start'] for d in r['missing_listed_dates']))
        plan=dict(day=day,start=readiness['warmup_start'],symbols=symbols,history_codes=older,
            roster_sha256=sha(a.roster),initial_readiness_sha256=sha(latest['fallback_readiness']),
            source_precedence=['HITHINK_MCP','EXISTING_PRIMARY_COMPLEMENTS'],no_frozen_protocol_change=True)
        save(plan_path,plan)
    jobs=[('actions',c) for c in symbols]+[('history',c) for c in plan['history_codes']]
    # Historical holes first; known recent bars are already captured and reused.
    jobs.sort(key=lambda j:(j[0]!='history',j[1]));selected={};failures=[]
    for kind,code in jobs:
        key=kind+'/'+code
        for receipt in sorted((a.out/kind/code).glob('attempt_*/success.json')):
            r=verified_receipt(receipt.parent)
            if r['day']!=day or r['start']!=plan['start'] or r['symbol']!=symbols[code]:raise ValueError('MCP receipt scope changed')
            selected[key]=str(receipt.parent);break
    prior=read(a.out/'latest.json') if (a.out/'latest.json').exists() else {}
    prior_failures={r['key']:r for r in prior.get('failures',[]) if 'key' in r}
    blocked={}
    for kind,code in jobs:
        key=kind+'/'+code
        if key in selected:continue
        previous=prior_failures.get(key)
        attempts=len(list((a.out/kind/code).glob('attempt_*/failure_0.json')))
        if previous and (not previous.get('retryable') or attempts>=3):blocked[key]=previous
    local=threading.local();deadline=time.monotonic()+a.budget_seconds;rate_limited=threading.Event()
    def one(job):
        kind,code=job;dest=a.out/kind/code/('attempt_'+str(time.time_ns()));dest.mkdir(parents=True)
        symbol=symbols[code]
        args={'thscode':symbol,'from':plan['start'],'to':day} if kind=='actions' else dict(thscode=symbol,interval='1d',adjust='none',
            start=int(pd.Timestamp(plan['start'],tz='Asia/Shanghai').timestamp()*1000),
            end=int((pd.Timestamp(day,tz='Asia/Shanghai')+pd.Timedelta(hours=23,minutes=59,seconds=59)).timestamp()*1000))
        endpoint='get_a_share_corporate_actions_adjustment_factors' if kind=='actions' else 'get_a_share_prices_historical'
        for retry in range(3):
            try:
                if not hasattr(local,'client'):local.client=MCP('a-share')
                response=local.client.call(endpoint,args)
                save(dest/('response_'+str(retry)+'.json'),dict(request=args,response=response,observed_at_utc=datetime.now(timezone.utc).isoformat()))
                if kind=='actions':normalized=action_observation(response,symbol,plan['start'],day)
                else:
                    body=envelope(response)
                    if body['data']['thscode']!=symbol:raise ValueError('response exchange mismatch')
                    frame=normalize_raw(body,code,plan['start'],day);frame.to_parquet(dest/'raw.parquet',index=False)
                    normalized=dict(status='DATED_RAW_BARS_OBSERVED',rows=len(frame))
                if not collection_allowed(day,datetime.now(timezone.utc),timing):raise ValueError('capture crossed deadline')
                save(dest/'normalized.json',normalized)
                save(dest/'success.json',dict(day=day,start=plan['start'],symbol=symbol,kind=kind,
                    response_file='response_'+str(retry)+'.json',files={p.name:sha(p) for p in dest.iterdir() if p.is_file()}))
                time.sleep(.1);return kind+'/'+code,str(dest),None
            except Exception as exc:
                reason=str(exc)[:350];save(dest/('failure_'+str(retry)+'.json'),dict(type=type(exc).__name__,reason=reason))
                retryable=type(exc).__name__ in ('HTTPError','ConnectionError','ReadTimeout','ConnectTimeout') or '4001' in reason or '500' in reason
                if '4001' in reason:
                    rate_limited.set()
                    return kind+'/'+code,None,dict(key=kind+'/'+code,reason=reason,path=str(dest),retryable=True)
                if not retryable or retry==2 or time.monotonic()>=deadline:return kind+'/'+code,None,dict(key=kind+'/'+code,reason=reason,path=str(dest),retryable=retryable)
                if hasattr(local,'client'):del local.client
                time.sleep(2**retry)
    pending=iter(j for j in jobs if '/'.join(j) not in selected and '/'.join(j) not in blocked)
    workers=1 if prior.get('rate_limited') else 2
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running={};finished=0
        def enqueue():
            if time.monotonic()>=deadline or rate_limited.is_set():return
            job=next(pending,None)
            if job is not None:running[pool.submit(one,job)]=job
        for _ in range(workers):enqueue()
        while running:
            done,_=wait(running,return_when=FIRST_COMPLETED)
            for f in done:
                running.pop(f);key,folder,error=f.result();finished+=1
                if folder:selected[key]=folder
                else:failures.append(error)
                if finished%100==0:print('MCP required captures',len(selected),'/',len(jobs),flush=True)
                enqueue()
    report=dict(day=day,start=plan['start'],requested=len(jobs),captured=len(selected),selected=selected,
        missing=['/'.join(j) for j in jobs if '/'.join(j) not in selected],failures=[*blocked.values(),*failures],
        retry_blocked_jobs=sorted(blocked),retryable_remaining=len(jobs)-len(selected)-len(blocked),rate_limited=rate_limited.is_set(),
        status='CAPTURED' if len(selected)==len(jobs) else 'PARTIAL',
        roster_sha256=sha(a.roster),plan_sha256=sha(plan_path),new_requests_finished=finished,
        action_queries=sum(k.startswith('actions/') for k in selected),history_queries=sum(k.startswith('history/') for k in selected))
    save(a.out/('report_'+str(time.time_ns())+'.json'),report)
    tmp=a.out/'latest.tmp';tmp.write_text(json.dumps(report,ensure_ascii=False),encoding='utf-8');os.replace(tmp,a.out/'latest.json')
    print(json.dumps({k:v for k,v in report.items() if k not in ('selected','missing','failures')},ensure_ascii=False))
    return 0 if not report['missing'] else 2


def main():
    p=argparse.ArgumentParser();p.add_argument('--roster',type=Path,required=True);p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--day',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--budget-seconds',type=int,default=900)
    p.add_argument('--active',type=Path);a=p.parse_args()
    if a.budget_seconds<=0:p.error('positive budget required')
    with exclusive(a.out/'collector.lock') as acquired:
        if not acquired:print('ANOTHER_MCP_REQUIRED_COLLECTOR_RUNNING');return 2
        return collect(a)


if __name__=='__main__':raise SystemExit(main())
