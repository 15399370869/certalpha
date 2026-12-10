#!/usr/bin/env python3
"""Read-only cross-encoder NLI conflict audit for RAG evidence.

    python scripts/rag_conflicts.py --query "动量因子失效" --root data
    python scripts/rag_conflicts.py --query "..." --json --out conflicts.json

The audit scores candidate claim pairs.  It never deletes, demotes, reranks or
rewrites corpus content; every finding is review-only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only cross-encoder NLI conflict audit")
    parser.add_argument("--query", required=True)
    parser.add_argument("--root", default=None,
                        help="data directory (defaults to certalpha data)")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-claims", type=int, default=40)
    parser.add_argument("--max-per-doc", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=50)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--model",
                        default="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--same-doc", action="store_true",
                        help="also compare claims from the same document")
    parser.add_argument("--no-bidirectional", action="store_true",
                        help="score only claim_a -> claim_b")
    parser.add_argument("--include-all", action="store_true",
                        help="include ENTAILED/NEUTRAL scored pairs in JSON")
    parser.add_argument("--include-weak", action="store_true",
                        help="include weak lexical leads")
    parser.add_argument("--fusion", action="store_true",
                        help="enable synonym expansion + RRF")
    parser.add_argument("--json", action="store_true", help="print JSON")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    from certalpha.rag_conflicts import (CrossEncoderNLI, NLIUnavailable,
                                         audit_conflicts,
                                         render_conflict_report)
    from certalpha.rag_evidence import build_evidence_packet, get_index

    root = args.root
    if root is None:
        from certalpha._paths import NOTES_DIR
        root = NOTES_DIR
    index = get_index(root, literature_only=True)
    packet = build_evidence_packet(args.query, index, top_k=args.top_k,
                                   include_weak=args.include_weak,
                                   fusion=args.fusion)
    try:
        scorer = CrossEncoderNLI(args.model, device=args.device)
    except NLIUnavailable as exc:
        print(f"NLI unavailable: {exc}", file=sys.stderr)
        return 2
    report = audit_conflicts(
        packet, scorer, threshold=args.threshold,
        max_claims=args.max_claims, max_per_doc=args.max_per_doc,
        max_pairs=args.max_pairs, same_doc=args.same_doc,
        bidirectional=not args.no_bidirectional,
        include_all=args.include_all)
    text = (json.dumps(report, ensure_ascii=False, indent=2)
            if args.json else render_conflict_report(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
