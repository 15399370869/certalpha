"""Daily incremental decision-disclosure capture, with optional evening follow-up."""
import argparse
from datetime import datetime
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.simulation_dashboard.disclosures import collect
from certalpha.forward_daily_service import exclusive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT / 'certalpha_runs/decision_reports')
    parser.add_argument('--day', default=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat())
    parser.add_argument('--watch-until', default='')
    parser.add_argument('--interval-minutes', type=float, default=30)
    args = parser.parse_args()
    if args.interval_minutes <= 0:
        parser.error('interval must be positive')
    cutoff = datetime.strptime(args.watch_until, '%H:%M').time() if args.watch_until else None
    import json
    while True:
        with exclusive(args.root / 'capture.lock') as acquired:
            if not acquired:
                print('ANOTHER_DISCLOSURE_CAPTURE_RUNNING', flush=True)
                return 0
            result = collect(args.root, args.day)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if not args.watch_until:
            return 0 if result['status'] == 'COMPLETED' else 2
        stamp = datetime.now(ZoneInfo('Asia/Shanghai'))
        deadline = datetime.combine(stamp.date(), cutoff, stamp.tzinfo)
        if stamp.date().isoformat() != args.day or stamp >= deadline:
            return 0 if result['status'] == 'COMPLETED' else 2
        time.sleep(min(args.interval_minutes * 60, (deadline - stamp).total_seconds()))


if __name__ == '__main__':
    raise SystemExit(main())
