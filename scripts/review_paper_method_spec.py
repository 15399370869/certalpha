"""Record an auditable human decision for one paper method specification."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from certalpha.paper_method_spec import (
    LIST_FIELDS, NOT_STATED, SCALAR_FIELDS, append_method_spec_review,
    read_paper_method_spec,
    request_interactive_method_spec_review_authorization,
    validate_paper_method_spec,
)


def _legacy_main() -> None:
    parser = argparse.ArgumentParser(description="复核结构化论文方法规格")
    parser.add_argument("spec", help="*.method_spec.json")
    parser.add_argument("--page-store", required=True, help="同 PDF 的 *.pages.json")
    parser.add_argument("--reviewer", required=True, help="复核人真实标识")
    parser.add_argument("--decision", required=True,
                        choices=("HUMAN_APPROVED", "HUMAN_REJECTED", "NEEDS_REVISION"))
    parser.add_argument("--note", default="")
    parser.add_argument("--ledger", default="",
                        help="缺省为规格同目录 method_spec_reviews.jsonl")
    args = parser.parse_args()

    spec_path = Path(args.spec).resolve()
    page_store = Path(args.page_store).resolve()
    spec = read_paper_method_spec(spec_path)
    report = validate_paper_method_spec(spec, page_store=page_store)
    if not report["ok"]:
        raise SystemExit(f"规格完整性未通过，禁止复核: {report['errors']}")
    ledger = Path(args.ledger).resolve() if args.ledger else (
        spec_path.parent / "method_spec_reviews.jsonl")
    event = append_method_spec_review(
        ledger, spec, reviewer=args.reviewer,
        decision=args.decision, note=args.note)
    print(json.dumps({"ok": True, "ledger": str(ledger), "event": event},
                     ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactively review a hash-bound paper method spec")
    parser.add_argument("spec", help="*.method_spec.json")
    parser.add_argument("--page-store", required=True,
                        help="the matching PDF *.pages.json")
    parser.add_argument("--reviewer", required=True,
                        help="stable human reviewer identity")
    parser.add_argument(
        "--decision", required=True,
        choices=("HUMAN_APPROVED", "HUMAN_REJECTED", "NEEDS_REVISION"))
    parser.add_argument("--note", default="")
    parser.add_argument(
        "--ledger", default="",
        help="default: method_spec_reviews.jsonl beside the spec")
    args = parser.parse_args()

    spec_path = Path(args.spec).resolve()
    page_store = Path(args.page_store).resolve()
    spec = read_paper_method_spec(spec_path)
    report = validate_paper_method_spec(spec, page_store=page_store)
    if not report["ok"]:
        raise SystemExit(
            f"Method spec validation failed; review aborted: {report['errors']}")
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit(
            "Trusted review requires an interactive terminal; redirected stdin, "
            "pipes, notebooks and unattended jobs are refused.")

    missing = [field for field in SCALAR_FIELDS
               if spec.get(field) == NOT_STATED]
    missing.extend(field for field in LIST_FIELDS if not spec.get(field))
    critical = {
        field: spec.get(field) for field in (
            "research_question", "asset_class", "universe", "sample_period",
            "prediction_target", "horizon", "model", "loss_function",
            "training_scheme", "portfolio_construction", "cost_assumptions",
        )
    }
    print(json.dumps({
        "paper_id": spec.get("paper_id"),
        "paper_title": spec.get("paper_title"),
        "pdf_sha256": spec.get("pdf_sha256"),
        "spec_sha256": spec.get("spec_sha256"),
        "extraction_status": spec.get("extraction_status"),
        "critical_fields": critical,
        "missing_fields": missing,
        "requested_decision": args.decision,
        "reviewer": args.reviewer,
    }, ensure_ascii=False, indent=2))
    authorization = request_interactive_method_spec_review_authorization(
        spec, reviewer=args.reviewer, decision=args.decision)
    ledger = Path(args.ledger).resolve() if args.ledger else (
        spec_path.parent / "method_spec_reviews.jsonl")
    event = append_method_spec_review(
        ledger, spec, reviewer=args.reviewer,
        decision=args.decision, note=args.note,
        interactive_authorization=authorization)
    print(json.dumps({"ok": True, "ledger": str(ledger), "event": event},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
