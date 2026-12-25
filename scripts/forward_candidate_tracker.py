#!/usr/bin/env python
"""Freeze, append to, or inspect a prospective candidate ledger."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from certalpha.forward_campaign import (
    freeze, record_outcomes, record_signals, status,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--roster", required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    for name in ("record-signals", "record-outcomes"):
        q = sub.add_parser(name)
        q.add_argument("--artifact", required=True)
    sub.add_parser("status")
    args = parser.parse_args()
    if args.action == "freeze":
        result = freeze(args.directory, args.roster,
                        start_date=args.start, end_date=args.end)
    elif args.action == "record-signals":
        result = record_signals(args.directory, args.artifact)
    elif args.action == "record-outcomes":
        result = record_outcomes(args.directory, args.artifact)
    else:
        result = status(args.directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
