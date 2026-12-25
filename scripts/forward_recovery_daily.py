"""Attempt current-session forward capture without revising missed sessions."""
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.forward_daily_service import checked_active, ledger_status, now, session_state
from certalpha.forward_signal_timing import market_day, seal_allowed
from certalpha.forward_publication import activate_sealed_candidate, pending_candidate
from certalpha.forward_candidate_registration import register_current_candidate


def main():
    active = ROOT / 'certalpha_runs/factor_forward_accounts_20261103_v1/active.json'
    primary = active
    activate_sealed_candidate(primary)
    _, _, _, active_contract = checked_active(primary)
    register_current_candidate(primary, market_day(active_contract, now()))
    pending = pending_candidate(primary)
    if pending is not None:
        pointer, _, _, candidate_contract = pending
        if seal_allowed(candidate_contract,candidate_contract['first_signal_date'],now()):
            active = pointer
    _, _, campaign, contract = checked_active(active)
    day = market_day(contract,now())
    if session_state(contract, now()) != 'READY':
        print(json.dumps({'status': 'SKIPPED_SESSION_GATE', 'day': day}), flush=True)
        return 0
    db_path=campaign/'accounts.sqlite3'
    with sqlite3.connect(db_path.resolve().as_uri()+'?mode=ro',uri=True) as db:
        daily={name:db.execute('SELECT COUNT(*) FROM '+name+' WHERE day=?',(day,)).fetchone()[0]
               for name in ('inputs','signals','settlements')}
    if (daily['inputs']==1 and daily['signals']==contract['factor_count']
            and daily['settlements']==contract['factor_count']):
        print(json.dumps({'status':'ALREADY_SEALED','day':day,'accounts':contract['factor_count']},ensure_ascii=False),flush=True)
        return 0
    ledger = ledger_status(campaign)
    if day > contract['first_signal_date'] and ledger['inputs'] == 0:
        print(json.dumps({'status': 'BLOCKED_MISSED_FIRST_SIGNAL', 'day': day,
                          'first_signal_date': contract['first_signal_date'],
                          'reason': 'register a new prospective version; never backdate or silently skip'}), flush=True)
        return 2
    command = [sys.executable, '-u', str(ROOT / 'scripts/forward_after_close.py'), '--active', str(active),
               '--market-budget-seconds', '1200', '--financial-budget-seconds', '600', '--once']
    result = subprocess.run(command, cwd=ROOT)
    if active != primary:
        activate_sealed_candidate(primary)
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
