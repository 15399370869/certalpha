"""Scheduled entry: actual exchange sessions at 15:30; bounded same-day retries."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from certalpha.forward_daily_service import attempt, checked_active, ledger_status, now, session_state
from certalpha.forward_signal_timing import market_day, deadline as signal_deadline


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--active',type=Path,default=ROOT/'certalpha_runs/factor_forward_accounts_20261103_v1/active.json')
    p.add_argument('--status',action='store_true');p.add_argument('--once',action='store_true')
    p.add_argument('--market-budget-seconds',type=int,default=600)
    p.add_argument('--financial-budget-seconds',type=int,default=600)
    p.add_argument('--retry-minutes',type=float,default=15)
    a=p.parse_args()
    if min(a.market_budget_seconds,a.financial_budget_seconds,a.retry_minutes)<=0:
        p.error('budgets and retry interval must be positive')
    active,runtime,campaign,contract=checked_active(a.active)
    if a.status:
        result=dict(ledger=ledger_status(campaign),session_state=session_state(contract,now()),
                    latest_service=str(campaign/'after_close_service/latest.json'))
        print(json.dumps(result,ensure_ascii=False));return 0
    initial_day=market_day(contract,now())
    while True:
        try:
            result=attempt(a.active,market_budget=a.market_budget_seconds,financial_budget=a.financial_budget_seconds)
        except Exception as exc:
            result=dict(status='BLOCKED_SERVICE_ERROR',reason=type(exc).__name__+': '+str(exc))
            dest=campaign/'after_close_service'/'errors';dest.mkdir(parents=True,exist_ok=True)
            (dest/(str(time.time_ns())+'.json')).write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8')
        print(json.dumps(result,ensure_ascii=False),flush=True)
        if a.once or result['status'] not in ('PARTIAL_OR_BLOCKED','BLOCKED_SERVICE_ERROR'):
            return 2 if 'BLOCKED' in result['status'] or result['status']=='WAITING_EVIDENCE' else 0
        deadline=signal_deadline(contract,initial_day)
        wake=time.monotonic()+min(a.retry_minutes*60,max(0,(deadline-now()).total_seconds()))
        while time.monotonic()<wake:
            time.sleep(min(30,wake-time.monotonic()))
        if market_day(contract,now())!=initial_day or now()>=deadline:
            return 2


if __name__=='__main__':
    raise SystemExit(main())
