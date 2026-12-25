#!/usr/bin/env python
"""Prepare or execute the write-once CSMAR candidate campaign."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from certalpha.frozen_campaign import execute, finalize, prepare


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default="2022-09-30")
    p.add_argument("--independence-audit")
    sub.add_parser("execute")
    sub.add_parser("finalize")
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(args.output, start=args.start, end=args.end,
                         independence_audit=args.independence_audit)
    elif args.action == "execute":
        result = execute(args.output)
    else:
        result = finalize(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
