"""Audit an existing ledger. Only --reconcile updates the derived checkpoint."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True,
                        help="Existing ledger directory containing trial_events.jsonl")
    parser.add_argument("--details", action="store_true", help="Include conflict and unbound row lists")
    parser.add_argument("--trace", action="store_true", help="Show candidate trials, without changing bindings")
    parser.add_argument("--evidence", action="append", type=Path, default=[],
                        help="Repeat for each historical result JSON or JSONL file to cross-check")
    parser.add_argument("--reconcile", action="store_true", help="Rebuild the counter only")
    args = parser.parse_args()
    if args.evidence:
        args.trace = True
    if args.trace and args.reconcile:
        parser.error("Tracing is read-only and cannot be combined with --reconcile")
    directory = args.directory.resolve()
    if not (directory / "trial_events.jsonl").is_file():
        parser.error("trial_events.jsonl missing in target directory")
    os.environ["CERTALPHA_LOCKS"] = str(directory)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from certalpha import trial_ledger as ledger
    if (Path(ledger.TRIAL_EVENTS_FILE).resolve().parent != directory
            or Path(ledger.TRIAL_LEDGER_FILE).resolve().parent != directory):
        parser.error("Resolved ledger paths do not match --directory")
    try:
        if args.reconcile:
            ledger.reconcile_checkpoint()
        result = ledger.audit(trace=args.trace)
        if args.evidence:
            from certalpha.ledger_review import attach_evidence
            result["sources"] = attach_evidence(result["unresolved_observations"], args.evidence)
    except (ledger.LedgerError, OSError, ValueError, TypeError, AttributeError) as exc:
        parser.exit(1, str(exc) + "\n")
    if not args.details:
        result.pop("conflicts")
        if not args.trace:
            result.pop("unresolved_observations")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
