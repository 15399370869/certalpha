"""Daily forward OOS refresh: seal labels, settle matured, update cumulative returns.

Usage:
    python scripts/forward_oos_daily.py <campaign-dir> [--json] [--no-settle]

Safe to schedule next to the 15:30 after-close task: it only reads sealed
signals and captured panels, appends an immutable snapshot, and never places
orders or backfills missing sessions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from certalpha.forward_oos_automation import refresh  # noqa: E402
from certalpha.forward_oos_validation import summary  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", help="forward account campaign directory")
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    parser.add_argument("--no-settle", action="store_true",
                        help="plan labels and snapshot without settling new labels")
    args = parser.parse_args(argv)
    result = refresh(args.campaign, settle=not args.no_settle)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    print(f"status      : {result['status']}")
    print(f"as_of       : {result.get('as_of')}")
    print(f"matured_now : {result.get('matured_now', 0)}  missing_now: {result.get('missing_now', 0)}"
          f"  pending: {result.get('pending', 0)}")
    for account, value in (result.get("accounts") or {}).items():
        print(f"  {account}: cumulative_net_return={value}")
    current = summary(args.campaign)
    if current["blockers"]:
        print("blockers    : " + "; ".join(current["blockers"]))
    print("note        : descriptive matured labels only; no profitability claim")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
