#!/usr/bin/env python
"""Record a real human claim review and write a new reviewed contract file."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from certalpha.knowledge_model import (  # noqa: E402
    PAPER_TYPES, append_claim_review, read_claim_reviews,
    request_interactive_claim_review_authorization, validate_claim,
)
from certalpha.finance_nli import (verify_model_artifact,  # noqa: E402
                                   verify_model_prediction)


def _human_challenge(claim: dict, decision: str) -> str:
    pdf_short = str(claim.get("pdf_sha256") or "NO_PDF")[:12]
    page = claim.get("page_number")
    return f"{decision} {claim.get('claim_id')} {pdf_short} p{page}"


def _require_interactive_human(claim: dict, decision: str) -> None:
    if not sys.stdin.isatty():
        raise SystemExit(
            "human review requires an interactive terminal; "
            "AI/web/background processes cannot approve claims")
    expected = _human_challenge(claim, decision)
    typed = input(f"请对照原 PDF 后输入以下确认短语：\n{expected}\n> ").strip()
    if typed != expected:
        raise SystemExit("confirmation phrase mismatch; no review was recorded")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True)
    parser.add_argument("--claim-id", required=True)
    parser.add_argument("--decision", required=True,
                        choices=["HUMAN_APPROVED", "HUMAN_REJECTED",
                                 "NEEDS_REVISION"])
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--note", default="")
    parser.add_argument("--ledger",
                        default="certalpha_runs/claim_human_reviews.jsonl")
    parser.add_argument("--out", required=True,
                        help="new reviewed contract; existing files are not overwritten")
    args = parser.parse_args()
    if not sys.stdin.isatty():
        raise SystemExit(
            "human review requires an interactive terminal; "
            "AI/web/background processes cannot approve claims")
    src = Path(args.contract)
    contract = json.loads(src.read_text(encoding="utf-8"))
    claims = ((contract.get("knowledge_model") or {}).get("claims") or [])
    matches = [c for c in claims if str(c.get("claim_id") or "") == args.claim_id]
    if len(matches) != 1:
        raise SystemExit("claim-id must resolve to exactly one knowledge claim")
    claim = matches[0]
    context = contract.get("knowledge_context") or {}
    contract["knowledge_context"] = context
    raw_stores = context.get("page_stores") or {}
    page_stores = {}
    for paper_id, relative in raw_stores.items():
        candidate = (ROOT / str(relative)).resolve()
        if not candidate.is_relative_to(ROOT.resolve()):
            raise SystemExit("knowledge page store must stay inside the project")
        page_stores[str(paper_id)] = candidate
    validation = validate_claim(
        claim, page_stores=page_stores, human_reviews={},
        expression=str(contract.get("expression") or ""))
    nli_artifact = None
    model_output = ((claim.get("financial_nli") or {}).get("model_output") or {})
    if model_output:
        model_id = str(model_output.get("model_id") or "")
        relative = (context.get("nli_models") or {}).get(model_id)
        if relative:
            model_path = (ROOT / str(relative)).resolve()
            if not model_path.is_relative_to(ROOT.resolve()):
                raise SystemExit("finance NLI model must stay inside the project")
            try:
                nli_artifact = verify_model_artifact(
                    model_path, expected_model_id=model_id,
                    expected_sha256=str(model_output.get("model_sha256") or ""))
                verify_model_prediction(
                    model_path, premise=str(claim.get("quote") or ""),
                    hypothesis=str(claim.get("claim_text") or ""),
                    cited_output=model_output)
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                validation.setdefault("errors", []).append(
                    f"finance_nli_model_artifact_invalid:{type(exc).__name__}:{exc}")
        else:
            validation.setdefault("errors", []).append(
                f"finance_nli_model_path_missing:{model_id}")
    print(json.dumps({
        "claim_id": claim.get("claim_id"), "claim_text": claim.get("claim_text"),
        "paper_id": claim.get("paper_id"), "pdf_sha256": claim.get("pdf_sha256"),
        "page_number": claim.get("page_number"), "section": claim.get("section"),
        "quote": claim.get("quote"), "quote_offsets": claim.get("quote_offsets"),
        "financial_nli_adjudication": validation.get("financial_nli"),
        "financial_nli_artifact": nli_artifact,
        "pre_review_errors": validation.get("errors"),
        "requested_decision": args.decision,
    }, ensure_ascii=False, indent=2))
    if args.decision == "HUMAN_APPROVED":
        blocking = [error for error in validation.get("errors", [])
                    if error != "paper_claim_not_human_approved"]
        if blocking:
            raise SystemExit(
                f"claim cannot be approved before deterministic/NLI/PDF gates pass: {blocking}")
    authorization = request_interactive_claim_review_authorization(
        claim, reviewer=args.reviewer, decision=args.decision)
    ledger_path = (ROOT / args.ledger).resolve()
    if not ledger_path.is_relative_to(ROOT.resolve()):
        raise SystemExit("claim review ledger must stay inside the project")
    event = append_claim_review(ledger_path, claim,
                                reviewer=args.reviewer,
                                decision=args.decision, note=args.note,
                                interactive_authorization=authorization)
    claim["human_review_status"] = args.decision
    review_state = read_claim_reviews(ledger_path)
    context["human_review_ledger"] = ledger_path.relative_to(
        ROOT.resolve()).as_posix()
    context["human_review_ledger_head_sha256"] = review_state["head_sha256"]
    frozen_claim_proofs = {}
    for candidate in claims:
        if (not isinstance(candidate, dict)
                or candidate.get("claim_type") not in PAPER_TYPES
                or candidate.get("human_review_status") != "HUMAN_APPROVED"):
            continue
        candidate_report = validate_claim(
            candidate, page_stores=page_stores,
            human_reviews=review_state["latest"],
            expression=str(contract.get("expression") or ""))
        if candidate_report.get("human_approval_trusted"):
            frozen_claim_proofs[str(candidate.get("claim_id") or "")] = {
                key: candidate_report[key] for key in (
                    "claim_review_key", "review_event_sha256",
                    "review_proof_sha256")
            }
    context["claim_review_proofs"] = frozen_claim_proofs
    out = Path(args.out)
    if out.exists():
        raise SystemExit("out already exists; review revisions are append-only")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(json.dumps({"passed": True, "out": str(out),
                      "review_event_sha256": event["event_sha256"],
                      "review_ledger_head_sha256":
                          review_state["head_sha256"],
                      "claim_review_proofs": frozen_claim_proofs},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
