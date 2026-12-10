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
    from .forward_signal_timing import market_day,overnight,seal_allowed,deadline
    day = market_day(contract,stamp)
    sessions = contract['sessions']
    if not sessions or day < sessions[0] or day > sessions[-1]:
        return 'BLOCKED_CALENDAR_NOT_COVERED'
    if day not in sessions:
        return 'NON_TRADING_DAY'
    if day < contract['first_signal_date']:
        return 'WAITING_FIRST_SIGNAL_DATE'
    if overnight(contract):
        if seal_allowed(contract,day,stamp):return 'READY'
        return 'WAITING_1530' if stamp<deadline(contract,day) else 'BLOCKED_DAILY_CUTOFF'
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
        db.execute("BEGIN")  # One read snapshot, including the latest cumulative journals.
        counts = {t:db.execute('SELECT COUNT(*) FROM '+t).fetchone()[0]
                  for t in ('accounts','inputs','signals','settlements')}
        counts['buys'] = counts['sells'] = 0
        counts['sealed_signals'] = counts['failed_signals'] = counts['unknown_signals'] = 0
        counts['first_sealed_day'] = None
        for status, n, first in db.execute(
                "SELECT json_extract(body,'$.status'), COUNT(*), MIN(day) FROM signals GROUP BY 1"):
            if status == 'SIGNAL_SEALED':
                counts['sealed_signals'], counts['first_sealed_day'] = n, first
            elif status in ('INSUFFICIENT_SIGNALS', 'FACTOR_ERROR'):
                counts['failed_signals'] += n
            else:
                counts['unknown_signals'] += n
        for body, in db.execute('''SELECT body FROM settlements WHERE (account,day) IN
                                (SELECT account,MAX(day) FROM settlements GROUP BY account)'''):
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
    from .forward_mcp_daily import attempt_mcp
    return attempt_mcp(active_path, market_budget=market_budget, financial_budget=financial_budget, runner=runner)
