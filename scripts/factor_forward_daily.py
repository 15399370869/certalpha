"""Explicit registration and one bounded, restart-safe daily forward attempt."""
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import json
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from certalpha import factor_forward_accounts as forward
from certalpha.forward_signal_timing import market_day,seal_allowed
from certalpha.current_shsz_universe import assemble_roster


def tick(root, inbox, deps=None, collect=False, csmar=None, budget_seconds=10800):
    c=forward.verified(root)
    local=forward.clock().astimezone(ZoneInfo('Asia/Shanghai'))
    day=market_day(c,local)
    if day<c['first_signal_date']:
        result={'status':'WAITING_FIRST_FORWARD_SESSION','first_signal_date':c['first_signal_date'],'accounts':c['factor_count']}
    elif day not in c['sessions']:
        result={'status':'NON_SESSION_OR_CALENDAR_NOT_COVERED','day':day}
    elif not seal_allowed(c,day,local):
        result={'status':'WAITING_AFTER_CLOSE','day':day}
    else:
        # Use an OS file lock to keep overlapping scheduled calls from starting
        # duplicate download subprocesses. SQLite separately serializes writes.
        import msvcrt
        lock_path=Path(root)/'daily.lock'
        with lock_path.open('a+b') as lock:
            if lock.tell()==0:lock.write(b'0');lock.flush()
            lock.seek(0)
            try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:return {'status':'ANOTHER_DAILY_ATTEMPT_RUNNING','day':day}
            try:
                captured=None
                if collect:
                    dest=Path(root)/'daily_sources'/day
                    command=[sys.executable,'-u',str(ROOT/'scripts/collect_shsz_current_states.py'),
                             '--out',str(dest),'--day',day,'--resume']
                    if deps:command+=['--deps',str(deps)]
                    dest.mkdir(parents=True,exist_ok=True)
                    log=dest/('runner_'+datetime.now(timezone.utc).strftime('%H%M%S%f')+'.log')
                    with log.open('x',encoding='utf-8') as stream:
                        process=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                            timeout=1300,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
                            env={**os.environ,'PYTHONIOENCODING':'utf-8'})
                    sources={}
                    for name in ['sh_main','sh_star','sz']:
                        body=json.loads((dest/name/'data.json').read_text(encoding='utf-8'))
                        receipt=json.loads((dest/name/'success.json').read_text(encoding='utf-8'))
                        if forward.sha(dest/name/'data.json')!=receipt['data_sha256']:raise ValueError('roster source changed')
                        if datetime.fromisoformat(body['retrieved_at']).astimezone(ZoneInfo('Asia/Shanghai')).date().isoformat()!=day:
                            raise ValueError('exchange roster is not a current-session observation')
                        t=body['table'];sources[name]=[dict(zip(t['columns'],r)) for r in t['data']]
                    roster,excluded=assemble_roster(sources,day)
                    record=dict(day=day,observed_at_utc=forward.clock().isoformat(),roster=roster,excluded=excluded,
                        sources={n:forward.sha(dest/n/'data.json') for n in sources})
                    output=dest/'current_roster.json'
                    if not output.exists():output.write_text(forward.dumps(record),encoding='utf-8')
                    captured={'stocks':len(roster),'path':str(output),'collection_exit':process.returncode}
                bundle=Path(inbox)/day/'bundle.json'
                admission=None
                if collect and not bundle.exists():
                    if not csmar or not deps:raise ValueError('automatic market assembly requires --csmar and --deps')
                    market=Path(root)/'market_sources'/day;market.mkdir(parents=True,exist_ok=True)
                    command=[sys.executable,'-u',str(ROOT/'scripts/collect_forward_market.py'),'--out',str(market),
                        '--roster',str(output),'--day',day,'--deps',str(deps),'--budget-seconds',str(budget_seconds)]
                    previous=sorted(p for p in (Path(root)/'market_sources').glob('*/latest.json') if p.parent.name<day)
                    if previous:command+=['--previous-report',str(previous[-1])]
                    with (market/('runner_'+datetime.now(timezone.utc).strftime('%H%M%S%f')+'.log')).open('x',encoding='utf-8') as stream:
                        process=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=budget_seconds+60,
                            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),env={**os.environ,'PYTHONIOENCODING':'utf-8'})
                    if process.returncode:raise ValueError('market collector failed; see '+str(market))
                    from certalpha.forward_market_inputs import assemble
                    with forward.connection(root) as db:
                        prior=db.execute('SELECT panel FROM inputs ORDER BY day DESC LIMIT 1').fetchone()
                    retained=list(forward.unpacked(prior[0])['close'].columns) if prior else []
                    assembled=Path(inbox)/day/('attempt_'+datetime.now(timezone.utc).strftime('%H%M%S%f'))
                    admission=assemble(market/'latest.json',output,csmar,assembled,warmup=c['warmup_sessions'],retained_codes=retained)
                    if admission['status']=='INPUT_ASSEMBLED':
                        bundle=Path(admission['bundle'])
                        # Publish a stable source-bound bundle for same-day retries.
                        stable=Path(inbox)/day/'bundle.json';stable.write_bytes(bundle.read_bytes());bundle=stable
                if not bundle.exists():
                    result={'status':'BLOCKED_MISSING_QUALIFIED_MARKET_BUNDLE','day':day,'current_roster':captured,
                        'required_bundle':str(bundle),'reason':'Need source-bound adjusted price history, daily trade states and corporate-action coverage; current roster alone is insufficient',
                        'admission':admission,'signals':0,'simulated_fills':0}
                else:
                    result={'day':day,'capture':forward.capture(root,bundle),'execution':forward.settle(root)}
                    result['status']=result['execution']['status']
                from certalpha.forward_account_metrics import export
                result['metrics']=export(root,Path(root)/'reports'/(day+'_'+datetime.now(timezone.utc).strftime('%H%M%S%f')))
            finally:
                lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
    forward.audit(root,result['status'],result)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['register','tick','status'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--calendar',type=Path)
    p.add_argument('--inbox',type=Path)
    p.add_argument('--deps',type=Path)
    p.add_argument('--collect',action='store_true')
    p.add_argument('--first-signal-date')
    p.add_argument('--derive-warmup',action='store_true')
    p.add_argument('--capital-cny',type=float,default=10_000_000)
    p.add_argument('--csmar',type=Path)
    p.add_argument('--budget-seconds',type=int,default=10800)
    a=p.parse_args()
    try:
        if a.command=='register':
            c=forward.register(a.root,a.manifest,a.calendar,first_signal_date=a.first_signal_date,capital_cny=a.capital_cny,
                derive_warmup=a.derive_warmup)
            result={'status':'REGISTERED_WAITING_FUTURE','accounts':c['factor_count'],'first_signal_date':c['first_signal_date'],'contract_sha256':c['sha256']}
        elif a.command=='status':result=forward.status(a.root)
        else:result=tick(a.root,a.inbox or a.root/'inbox',a.deps,a.collect,a.csmar,a.budget_seconds)
    except Exception as exc:
        result={'status':'BLOCKED','reason':type(exc).__name__+': '+str(exc)}
        if (a.root/'accounts.sqlite3').exists():forward.audit(a.root,'BLOCKED',result)
        print(forward.dumps(result));return 1
    print(forward.dumps(result))
    return 2 if ('BLOCKED' in result['status'] or result['status']=='PARTIAL_OR_BLOCKED') else 0


if __name__=='__main__':
    raise SystemExit(main())
