"""One-shot disclosure capture at the two user-selected daily checkpoints."""
import argparse
from datetime import datetime, timedelta
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.simulation_dashboard.disclosures import collect
from certalpha.forward_daily_service import exclusive


def scheduled_days(stamp, sessions):
    """Afternoon: session date; next morning: yesterday plus overnight releases."""
    stamp = stamp.astimezone(ZoneInfo('Asia/Shanghai'))
    today = stamp.date()
    if stamp.hour < 12:
        previous = (today - timedelta(days=1)).isoformat()
        return [previous, today.isoformat()] if previous in sessions else []
    return [today.isoformat()] if today.isoformat() in sessions else []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT / 'certalpha_runs/decision_reports')
    parser.add_argument('--day', default=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat())
    parser.add_argument('--scheduled', action='store_true', help='Use the frozen exchange calendar and morning/afternoon window')
    parser.add_argument('--active', type=Path, default=ROOT / 'certalpha_runs/factor_forward_accounts_20261103_v1/active.json')
    args = parser.parse_args()
    import json
    days = [args.day]
    if args.scheduled:
        from certalpha.forward_daily_service import checked_active
        _, _, _, contract = checked_active(args.active)
        stamp = datetime.now(ZoneInfo('Asia/Shanghai'))
        days = scheduled_days(stamp, contract['sessions'])
        if not days:
            print('SKIPPED_NO_RELEVANT_EXCHANGE_SESSION', flush=True)
            return 0
    results = []
    with exclusive(args.root / 'capture.lock') as acquired:
        if not acquired:
            print('ANOTHER_DISCLOSURE_CAPTURE_RUNNING', flush=True)
            return 0
        for day in days:
            result = collect(args.root, day)
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if all(r['status'] == 'COMPLETED' for r in results) else 2


if __name__ == '__main__':
    raise SystemExit(main())
