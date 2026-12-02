"""Read-only status of a real forward OOS campaign (no ledger writes).

Usage:
    python scripts/forward_oos_status.py <campaign-dir> [--json]

Prints capture as-of, sealed signal days, matured vs pending label counts and
calendar gaps.  It never settles, never fills missing data and never places orders.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from certalpha.forward_oos_validation import inspect  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", help="forward account campaign directory")
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    args = parser.parse_args(argv)
    report = inspect(args.campaign)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    print(f"campaign      : {report['campaign']}")
    print(f"forward_as_of : {report['forward_as_of']}")
    print(f"sessions      : {report['captured_sessions']} captured, "
          f"{len(report['gaps'])} gap(s)")
    print(f"signals       : {report['sealed_signal_days']} day(s), "
          f"latest {report['latest_signal_day']}")
    print(f"labels        : {report['matured_labels']} matured, "
          f"{report['pending_labels']} pending (horizon {report['label_horizon']})")
    if report["gaps"]:
        print("gaps          : " + ", ".join(report["gaps"][:10]))
    print("note          : " + report["claim"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
