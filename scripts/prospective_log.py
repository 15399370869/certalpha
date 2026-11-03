#!/usr/bin/env python
"""Register a prospective contract, record a daily signal, or show status."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha import prospective_log as ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--contract", required=True)
    record = sub.add_parser("record")
    for name in ("artifact", "signal-date", "data-max-date", "code-sha256", "protocol-sha256"):
        record.add_argument("--" + name, required=True)
    sub.add_parser("status")
    args = parser.parse_args()
    if args.action == "freeze":
        result = ledger.freeze(args.directory, json.loads(Path(args.contract).read_text(encoding="utf-8")))
    elif args.action == "record":
        result = ledger.record_signal(args.directory, args.artifact, args.signal_date,
                                      args.data_max_date, args.code_sha256, args.protocol_sha256)
    else:
        result = ledger.status(args.directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
