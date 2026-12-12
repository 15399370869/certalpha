"""Prewarm a Python replica, or rehash a saved experiment without running it."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.experiment_runtime import freeze_runtime
from certalpha.experiment_snapshot import STORE, verify_receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true", help="copy this interpreter and its packages")
    action.add_argument("--receipt", type=Path)
    parser.add_argument("--sha256", help="expected receipt_sha256 from the saved report")
    args = parser.parse_args()
    if args.prepare:
        runtime = freeze_runtime(STORE / "runtime", sys.executable)
        result = dict(runtime_sha256=runtime.sha256, **runtime.details, packages=len(runtime.packages()))
    else:
        if not args.sha256:
            parser.error("--receipt requires --sha256 from the report")
        data = verify_receipt(args.receipt, expected_sha256=args.sha256)
        result = {k: data[k] for k in ("run_id", "code_sha256", "source_sha256", "runtime_sha256",
                                       "environment_sha256")}
    print(json.dumps(dict(ok=True, **result), ensure_ascii=False))


if __name__ == "__main__":
    main()
