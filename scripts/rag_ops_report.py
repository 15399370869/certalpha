#!/usr/bin/env python3
"""Read-only RAG operations report: corpus hygiene + near-duplicates + logs.

    python scripts/rag_ops_report.py --root data
    python scripts/rag_ops_report.py --root data --log retrieval.jsonl --out report.json

This script builds the same literature index used by retrieval, so it can be
slow on a cold cache.  It never deletes files or changes source permissions.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))


def build_report(root: str, *, log_path: str | None = None,
                 near_threshold: float = 0.85, top_n: int = 20) -> dict:
    from certalpha.rag_evidence import get_index
    from certalpha.rag_hygiene import corpus_report, near_duplicate_pairs
    from certalpha.rag_log import analyze_logs

    index = get_index(root, literature_only=True)
    docs = {chunk.doc for chunk in index.chunks}
    return {
        "schema": "rag-ops-report/v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "notes_dir": str(Path(root).resolve()),
        "corpus": corpus_report(root),
        "index": {
            "documents": len(docs),
            "chunks": len(index.chunks),
            "corpus_version": getattr(index, "corpus_version", ""),
            "dedupe_stats": getattr(index, "dedupe_stats", {}),
            "summary_stats": getattr(index, "summary_stats", {}),
        },
        "near_duplicates": near_duplicate_pairs(
            index.chunks, threshold=near_threshold, max_pairs=max(50, top_n * 10)),
        "retrieval_log": (analyze_logs(log_path, top_n=top_n)
                          if log_path else None),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only RAG operations report")
    parser.add_argument("--root", default=None,
                        help="data directory (defaults to certalpha data)")
    parser.add_argument("--log", default=None,
                        help="retrieval JSONL log (defaults to CERTALPHA_RAG_LOG)")
    parser.add_argument("--out", type=Path, default=None,
                        help="write JSON report to this path")
    parser.add_argument("--near-threshold", type=float, default=0.85)
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args(argv)

    if args.root:
        root = args.root
    else:
        from certalpha._paths import NOTES_DIR
        root = NOTES_DIR
    log_path = args.log
    if log_path is None:
        import os
        log_path = os.environ.get("CERTALPHA_RAG_LOG") or None

    report = build_report(root, log_path=log_path,
                          near_threshold=args.near_threshold,
                          top_n=args.top_n)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
