"""Attempt current-session forward capture without revising missed sessions."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.forward_daily_service import checked_active, ledger_status, now, session_state
from certalpha.forward_signal_timing import market_day


def main():
    active = ROOT / 'certalpha_runs/factor_forward_accounts_20261103_v1/active.json'
    _, _, campaign, contract = checked_active(active)
    day = market_day(contract,now())
    if session_state(contract, now()) != 'READY':
        print(json.dumps({'status': 'SKIPPED_SESSION_GATE', 'day': day}), flush=True)
        return 0
    ledger = ledger_status(campaign)
    if day > contract['first_signal_date'] and ledger['inputs'] == 0:
        print(json.dumps({'status': 'BLOCKED_MISSED_FIRST_SIGNAL', 'day': day,
                          'first_signal_date': contract['first_signal_date'],
                          'reason': 'register a new prospective version; never backdate or silently skip'}), flush=True)
        return 2
    command = [sys.executable, '-u', str(ROOT / 'scripts/forward_after_close.py'), '--active', str(active),
               '--market-budget-seconds', '1200', '--financial-budget-seconds', '600']
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == '__main__':
    raise SystemExit(main())
