#!/usr/bin/env python3
"""Build a read-only candidate claim table from RAG evidence.

    python scripts/rag_claims.py --query "动量因子在下跌末端反转" --root data
    python scripts/rag_claims.py --query "..." --root data --json --out claims.json

Every row is verbatim, offset-anchored and marked NOT_CHECKED.  This script does
not validate entailment, write to the corpus, or grant formal support.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only RAG candidate claims")
    parser.add_argument("--query", required=True)
    parser.add_argument("--root", default=None,
                        help="data directory (defaults to certalpha data)")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--max-claims", type=int, default=100)
    parser.add_argument("--max-per-doc", type=int, default=8)
    parser.add_argument("--include-weak", action="store_true",
                        help="include weak lexical leads in the candidate table")
    parser.add_argument("--fusion", action="store_true",
                        help="enable synonym expansion + RRF")
    parser.add_argument("--json", action="store_true", help="print JSON, not text")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    from certalpha.rag_claims import build_claim_table, render_claim_table
    from certalpha.rag_evidence import build_evidence_packet, get_index

    root = args.root
    if root is None:
        from certalpha._paths import NOTES_DIR
        root = NOTES_DIR
    index = get_index(root, literature_only=True)
    packet = build_evidence_packet(args.query, index, top_k=args.top_k,
                                   include_weak=args.include_weak,
                                   fusion=args.fusion)
    table = build_claim_table(packet, max_claims=args.max_claims,
                              max_per_doc=args.max_per_doc)
    text = (json.dumps(table, ensure_ascii=False, indent=2)
            if args.json else render_claim_table(table))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
