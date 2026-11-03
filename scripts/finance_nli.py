#!/usr/bin/env python
"""Validate/train/predict/adjudicate CertAlpha financial NLI artifacts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from certalpha.finance_nli import (  # noqa: E402
    adjudicate_financial_nli,
    evaluate_model,
    predict_local_cross_encoder,
    predict_sklearn_baseline,
    read_jsonl,
    train_sklearn_baseline,
    validate_training_records,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate-data")
    validate.add_argument("--input", required=True)
    train = sub.add_parser("train-baseline")
    train.add_argument("--input", required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--min-per-label", type=int, default=20)
    train.add_argument("--min-per-hard-family", type=int, default=5)
    predict = sub.add_parser("predict")
    predict.add_argument("--backend", choices=["sklearn", "cross-encoder"],
                         default="sklearn")
    predict.add_argument("--model", required=True)
    predict.add_argument("--premise", required=True)
    predict.add_argument("--hypothesis", required=True)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--backend", choices=["sklearn", "cross-encoder"],
                          default="sklearn")
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--input", required=True,
                          help="independent held-out JSONL; never the training file")
    adjudicate = sub.add_parser("adjudicate")
    adjudicate.add_argument("--evaluation", required=True)
    adjudicate.add_argument("--premise", required=True)
    adjudicate.add_argument("--hypothesis", required=True)
    adjudicate.add_argument("--expression", required=True)
    args = parser.parse_args()

    if args.command == "validate-data":
        result = validate_training_records(read_jsonl(args.input))
    elif args.command == "train-baseline":
        result = train_sklearn_baseline(
            read_jsonl(args.input), args.out,
            min_per_label=args.min_per_label,
            min_per_hard_family=args.min_per_hard_family)
    elif args.command == "predict":
        backend = (predict_sklearn_baseline if args.backend == "sklearn"
                   else predict_local_cross_encoder)
        result = backend(args.model, premise=args.premise,
                         hypothesis=args.hypothesis)
    elif args.command == "evaluate":
        result = evaluate_model(
            args.model, read_jsonl(args.input), backend=args.backend)
    else:
        evaluation = json.loads(Path(args.evaluation).read_text(encoding="utf-8"))
        result = adjudicate_financial_nli(
            premise=args.premise, hypothesis=args.hypothesis,
            expression=args.expression, evaluation=evaluation)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
