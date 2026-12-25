"""Sequential, bounded complements for named MCP gaps; no full-universe loop."""
import argparse,json,os,socket,sys,time
from pathlib import Path
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.forward_daily_service import exclusive,now
from certalpha.forward_financial_snapshots import sha,save
from certalpha.forward_mcp_priority import read,verified_receipt
from certalpha.forward_signal_timing import collection_allowed


def collect(a):
    plan=read(a.plan);day=plan['day']
    contract=None
    if getattr(a,'active',None):
        from certalpha.forward_daily_service import checked_active
        contract=checked_active(a.active)[3]
    if not collection_allowed(day,now(),contract):raise ValueError('outside registered source capture window')
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    selected={};pending=[]
    for job in plan['jobs']:
        found=None
        for p in sorted((a.out/job['key']).glob('attempt_*/success.json')):
            r=verified_receipt(p.parent)
            if r['day']==day and r['job']=={k:v for k,v in job.items() if k!='reasons'}:found=p.parent;break
        if found:selected[job['key']]=str(found)
        else:pending.append(job)
    failures=[];attempted=0;deadline=time.monotonic()+a.budget_seconds
    if pending:
        sys.path.insert(0,str(a.deps));socket.setdefaulttimeout(20)
        import baostock as bs
        login=bs.login()
        if login.error_code!='0':failures.append(dict(stage='login',code=login.error_code,reason=login.error_msg))
        else:
            consecutive=0
            try:
                for job in pending:
                    if time.monotonic()>=deadline or consecutive>=3:break
                    folder=a.out/job['key']/('attempt_'+str(time.time_ns()));folder.mkdir(parents=True)
                    code=job['code'];symbol=('sh.' if code.startswith('6') else 'sz.')+code
                    params=dict(code=symbol)
                    if job['kind']=='bars':
                        endpoint='query_history_k_data_plus';params.update(fields='date,code,open,high,low,close,preclose,volume,amount,pctChg,tradestatus,isST',start_date=job['start'],end_date=day,frequency='d',adjustflag='3')
                    elif job['kind']=='adjust':endpoint='query_adjust_factor';params.update(start_date=job['start'],end_date=day)
                    else:endpoint='query_dividend_data';params.update(year=str(job['year']),yearType='operate')
                    attempted+=1
                    try:
                        q=getattr(bs,endpoint)(**params);rows=[]
                        while q.error_code=='0' and q.next():rows.append(q.get_row_data())
                        body=dict(endpoint=endpoint,parameters=params,fields=q.fields,rows=rows,error_code=q.error_code,error_msg=q.error_msg,observed_at_utc=datetime.now(timezone.utc).isoformat())
                        save(folder/'data.json',body)
                        if q.error_code!='0':raise ValueError(q.error_code+': '+q.error_msg)
                        if any(dict(zip(q.fields,r)).get('code')!=symbol for r in rows):raise ValueError('PRIMARY_RESPONSE_SECURITY_MISMATCH')
                        if not collection_allowed(day,now(),contract):raise ValueError('capture passed registered deadline')
                        save(folder/'success.json',dict(day=day,job={k:v for k,v in job.items() if k!='reasons'},files={'data.json':sha(folder/'data.json')}))
                        selected[job['key']]=str(folder);consecutive=0
                    except Exception as exc:
                        failure=dict(key=job['key'],reason=type(exc).__name__+': '+str(exc)[:300]);save(folder/'failure.json',failure);failures.append(failure)
                        # The SDK stream may be desynchronized after a timeout.
                        # End this connection; never consume a delayed reply as
                        # the next security's response.
                        consecutive=3
                    time.sleep(.5)
            finally:bs.logout()
    result=dict(day=day,requested=len(plan['jobs']),captured=len(selected),selected=selected,attempted=attempted,failures=failures,
        status='CAPTURED' if len(selected)==len(plan['jobs']) else 'WAITING_PRIMARY_COMPLEMENTS',plan=str(a.plan.resolve()),plan_sha256=sha(a.plan))
    save(a.out/('report_'+str(time.time_ns())+'.json'),result)
    tmp=a.out/'latest.tmp';tmp.write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8');os.replace(tmp,a.out/'latest.json')
    print(json.dumps({k:v for k,v in result.items() if k!='selected'},ensure_ascii=False))
    return 0 if result['status']=='CAPTURED' else 2


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--deps',type=Path,required=True);p.add_argument('--budget-seconds',type=int,default=600);p.add_argument('--active',type=Path);a=p.parse_args()
    if a.budget_seconds<=0:p.error('positive budget required')
    with exclusive(a.out/'collector.lock') as acquired:
        if not acquired:print('ANOTHER_PRIMARY_GAP_COLLECTOR_RUNNING');return 2
        with exclusive(a.out.resolve().parents[1]/'daily.lock') as idle:
            if not idle:print('ANOTHER_PRIMARY_MARKET_RUNNER_ACTIVE');return 2
            return collect(a)


if __name__=='__main__':raise SystemExit(main())
