#!/usr/bin/env python3
"""Evaluate the platform submission gate from a JSON metrics file.

    python scripts/factor_submission_gate.py --input metrics.json
    python scripts/factor_submission_gate.py --input metrics.json --json

This is submission eligibility, not a factor verdict or trading authorization.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Platform submission gate")
    parser.add_argument("--input", required=True, type=Path,
                        help="JSON metrics object")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    from certalpha.submission_gate import evaluate_submission, render_submission_gate

    try:
        metrics = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(metrics, dict):
            raise ValueError("metrics JSON must be an object")
        report = evaluate_submission(metrics)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"submission gate input error: {exc}", file=sys.stderr)
        return 2
    text = (json.dumps(report, ensure_ascii=False, indent=2)
            if args.json else render_submission_gate(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
