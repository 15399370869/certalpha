"""15:30 orchestration around the immutable per-factor runtime."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

TZ = ZoneInfo('Asia/Shanghai')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(TZ)


def checked_active(path):
    path = Path(path).resolve()
    active = read(path)
    runtime = (path.parent/active['runtime']).resolve()
    campaign = (path.parent/active['campaign']).resolve()
    for rel, expected in read(runtime/'runtime_manifest.json').items():
        if sha(runtime/rel) != expected:
            raise ValueError('frozen runtime changed: '+rel)
    contract = read(campaign/'contract.json')
    if contract['sha256'] != active['contract_sha256']:
        raise ValueError('active contract mismatch')
    from certalpha.evaluation_protocol import content_hash
    if contract['sha256'] != content_hash({k:v for k,v in contract.items() if k != 'sha256'}):
        raise ValueError('contract content changed')
    return active, runtime, campaign, contract


def session_state(contract, stamp):
    stamp = stamp.astimezone(TZ)
    day = stamp.date().isoformat()
    sessions = contract['sessions']
    if not sessions or day < sessions[0] or day > sessions[-1]:
        return 'BLOCKED_CALENDAR_NOT_COVERED'
    if day not in sessions:
        return 'NON_TRADING_DAY'
    if day < contract['first_signal_date']:
        return 'WAITING_FIRST_SIGNAL_DATE'
    if (stamp.hour, stamp.minute) < (15, 30):
        return 'WAITING_1530'
    if stamp.hour >= 23:
        return 'BLOCKED_DAILY_CUTOFF'
    return 'READY'


@contextmanager
def exclusive(path):
    import msvcrt
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0');stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            stream.seek(0);msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def ledger_status(campaign):
    with sqlite3.connect((Path(campaign)/'accounts.sqlite3').as_uri()+'?mode=ro', uri=True) as db:
        counts = {t:db.execute('SELECT COUNT(*) FROM '+t).fetchone()[0]
                  for t in ('accounts','inputs','signals','settlements')}
        counts['buys'] = counts['sells'] = 0
        for body, in db.execute('SELECT body FROM settlements'):
            for trade in json.loads(body).get('journal',{}).get('trades',[]):
                side = str(trade.get('side','')).lower()
                if side == 'buy':counts['buys'] += 1
                elif side == 'sell':counts['sells'] += 1
        latest=db.execute('SELECT at,status,body FROM audit ORDER BY seq DESC LIMIT 1').fetchone()
        if latest:
            body=json.loads(latest[2]);admission=body.get('admission') or {}
            counts['latest_audit']=dict(at=latest[0],status=latest[1],reason=body.get('reason'),
                expected_stocks=admission.get('expected'),
                issues=[dict(reason=i.get('reason'),count=len(i.get('codes',[])),examples=i.get('codes',[])[:5])
                        for i in admission.get('issues',[])],evidence=str(Path(campaign)/'accounts.sqlite3'))
        else:
            counts['latest_audit']=None
    return counts


def run_child(command, log_path, timeout):
    """Bound the whole child tree, not just a parent with surviving workers."""
    with Path(log_path).open('x',encoding='utf-8') as stream:
        proc=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),env={**os.environ,'PYTHONIOENCODING':'utf-8'})
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == 'nt':
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            else:
                proc.kill()
            proc.wait()
            return 124


def restore_retryable_roster(campaign, day):
    """Keep failed source attempts; retry into clean slots expected by frozen code."""
    root=campaign/'daily_sources'/day
    for name in ('sh_main','sh_star','sz','st','suspension','limit_up','limit_down','baostock_states'):
        folder=root/name
        if folder.exists() and not (folder/'success.json').exists():
            folder.rename(root/(name+'_failed_'+str(time.time_ns())))
        attempt=root/(name+'_attempt.json')
        if attempt.exists():
            attempt.rename(root/(name+'_attempt_'+str(time.time_ns())+'.json'))


def attempt(active_path, *, market_budget=600, financial_budget=600, runner=run_child):
    active,runtime,campaign,contract=checked_active(active_path)
    stamp=now();day=stamp.date().isoformat()
    state=session_state(contract,stamp)
    if state != 'READY':
        return dict(status=state,day=day,ledger=ledger_status(campaign))
    service=campaign/'after_close_service';service.mkdir(exist_ok=True)
    with exclusive(service/'service.lock') as acquired:
        if not acquired:
            return dict(status='ANOTHER_DAILY_SERVICE_RUNNING',day=day)
        # The old frozen entry has its own lock. Acquire it for maintenance only,
        # then release before invoking that entry so no two downloads overlap.
        with exclusive(campaign/'daily.lock') as market_idle:
            if not market_idle:
                return dict(status='ANOTHER_MARKET_ATTEMPT_RUNNING',day=day)
            restore_retryable_roster(campaign,day)
        run=service/day/('attempt_'+str(time.time_ns()));run.mkdir(parents=True)
        remaining=lambda:max(1,(stamp.replace(hour=23,minute=0,second=0,microsecond=0)-now()).total_seconds())
        repo=Path(__file__).resolve().parents[1]
        # Collection must never capture signals before the source-bound state gate.
        command=[sys.executable,'-u',str(repo/'scripts/prepare_forward_primary.py'),
            '--active',str(Path(active_path).resolve()),'--budget-seconds',str(market_budget)]
        market_rc=runner(command,run/'market.log',min(remaining(),market_budget+2000))
        financial_rc=None
        roster=campaign/'daily_sources'/day/'current_roster.json'
        fallback_rc=dated_rc=admission_rc=None
        if roster.exists() and now().date().isoformat()==day and now().hour<23:
            repo=Path(__file__).resolve().parents[1]
            command=[sys.executable,'-u',str(repo/'scripts/collect_forward_fallback.py'),
                '--roster',str(roster),'--day',day,'--out',str(campaign/'fallback_sources'/day)]
            from .forward_state_evidence import select_fallback
            try:
                fallback,_=select_fallback(campaign/'fallback_sources'/day,roster)
                (run/'fallback.log').write_text('REUSED_VERIFIED_SAME_DAY_SNAPSHOT '+str(fallback),encoding='utf-8')
                fallback_rc=0
            except (ValueError,KeyError,OSError):
                fallback_rc=runner(command,run/'fallback.log',min(remaining(),450))
                try:fallback,_=select_fallback(campaign/'fallback_sources'/day,roster)
                except (ValueError,KeyError,OSError):fallback=campaign/'fallback_sources'/day/'latest.json'
            if fallback.exists() and now().date().isoformat()==day and now().hour<23:
                command=[sys.executable,'-u',str(repo/'scripts/collect_forward_dated_bars.py'),
                    '--roster',str(roster),'--day',day,'--fallback',str(fallback),
                    '--out',str(campaign/'dated_sources'/day),'--budget-seconds',str(market_budget)]
                dated_rc=runner(command,run/'dated.log',min(remaining(),market_budget+180))
            if now().date().isoformat()==day and now().hour<23:
                command=[sys.executable,'-u',str(repo/'scripts/assemble_forward_state_bundle.py'),
                    '--active',str(Path(active_path).resolve()),'--publish']
                admission_rc=runner(command,run/'admission.log',min(remaining(),1200))
        if roster.exists() and now().date().isoformat()==day and now().hour<23:
            repo=Path(__file__).resolve().parents[1]
            command=[sys.executable,'-u',str(repo/'scripts/collect_forward_financials.py'),
                '--roster',str(roster),'--day',day,'--out',str(campaign/'financial_sources'/day),
                '--budget-seconds',str(financial_budget)]
            financial_rc=runner(command,run/'financial.log',min(remaining(),financial_budget+30))
        ledger=ledger_status(campaign)
        financial_path=campaign/'financial_sources'/day/'latest.json'
        financial=read(financial_path) if financial_path.exists() else None
        result=dict(day=day,observed_at_utc=datetime.now(timezone.utc).isoformat(),
            status='DAILY_COMPLETED' if admission_rc==0 and financial_rc==0 and financial else 'PARTIAL_OR_BLOCKED',
            market_returncode=market_rc,financial_returncode=financial_rc,ledger=ledger,
            dated_returncode=dated_rc,state_admission_returncode=admission_rc,
            state_admission_evidence=str(campaign/'state_admissions'/day/'latest.json'),
            fallback_returncode=fallback_rc,fallback_evidence=str(campaign/'fallback_sources'/day/'latest.json') if fallback_rc is not None else None,
            financial_summary={k:v for k,v in financial.items() if k not in ('selected','coverage')} if financial else None,
            financial_coverage_path=str(financial_path) if financial else None,
            run_path=str(run),formal_delta_u=None,live_trading_authorized=False)
        if result['status']=='DAILY_COMPLETED' and not financial.get('full_stock_period_coverage',False):
            result['status']='DAILY_COMPLETED_WITH_FINANCIAL_GAPS'
        (run/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        tmp=service/'latest.tmp';tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        os.replace(tmp,service/'latest.json')
        # Forward OOS automation: label maturity and cumulative returns follow every
        # attempt, but a refresh failure must never rewrite the collection verdict.
        try:
            from .forward_oos_automation import after_attempt
            automation=after_attempt(campaign)
        except Exception as exc:
            automation=dict(status='AUTOMATION_FAILED',error=type(exc).__name__+': '+str(exc))
        (run/'forward_oos_refresh.json').write_text(json.dumps(automation,ensure_ascii=False,indent=2),encoding='utf-8')
        return result
