#!/usr/bin/env python3
"""Label-driven RAG evaluation (no synthetic scores, no silent thresholds).

Usage
-----
    python scripts/rag_eval.py --emit-template --out rag_eval_seed.jsonl
    python scripts/rag_eval.py --eval-set rag_eval_seed.jsonl

A record is only scored when it carries a human label:

    {"id": "q001", "query": "...", "expected_docs": ["ht_kb/ht08.md"],
     "labeled": true, "label_source": "human"}

`expected_docs: []` means "no answer is expected" (abstention case).  Records
without `labeled: true` are skipped and counted, never guessed.

Metrics are document-level: Recall@k, MRR, nDCG@10 and abstention accuracy.
They describe retrieval against *this* labelled set and corpus version only;
they are not evidence of factor validity or formal-claim support.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))


def _load_records(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8")
    if raw.lstrip().startswith("["):
        data = json.loads(raw)
    else:
        data = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not isinstance(data, list):
        raise ValueError("evaluation set must be a JSON array or JSONL")
    return [row for row in data if isinstance(row, dict)]


def evaluate(path: Path, *, root: str | None = None, k: int = 4,
             top_n: int = 10, fusion: bool = False) -> dict:
    from certalpha.rag_evidence import build_evidence_packet, get_index

    if root is None:
        from certalpha._paths import NOTES_DIR
        root = NOTES_DIR
    index = get_index(str(root), literature_only=True)
    records = _load_records(path)

    scored, skipped = [], 0
    for row in records:
        if row.get("labeled") is not True:
            skipped += 1
            continue
        expected = row.get("expected_docs")
        if expected is None and "expected_doc" in row:
            expected = [row["expected_doc"]] if row["expected_doc"] else []
        if not isinstance(expected, list):
            skipped += 1
            continue
        packet = build_evidence_packet(row.get("query", ""), index,
                                       top_k=top_n, fusion=fusion)
        docs = packet["retrieved_docs"]
        ranks = [docs.index(doc) + 1 for doc in expected if doc in docs]
        scored.append({
            "id": row.get("id", ""),
            "query": row.get("query", ""),
            "expected_docs": expected,
            "retrieved_docs": docs,
            "recall_at_k": (sum(1 for doc in expected if doc in docs[:k]) / len(expected)
                            if expected else None),
            "mrr": (1 / min(ranks)) if ranks else 0.0 if expected else None,
            "ndcg_at_10": _ndcg(expected, docs, top_n),
            "abstained": not docs,
            "abstention_correct": (not docs) if not expected else (bool(docs)),
        })

    positives = [r for r in scored if r["expected_docs"]]
    negatives = [r for r in scored if not r["expected_docs"]]
    return {
        "schema": "rag-eval/v1",
        "corpus_version": getattr(index, "corpus_version", ""),
        "corpus_docs": len({c.doc for c in index.chunks}),
        "corpus_chunks": len(index.chunks),
        "dedupe_stats": getattr(index, "dedupe_stats", {}),
        "fusion": bool(fusion),
        "query_count": len(scored),
        "skipped_unlabeled": skipped,
        "positive_count": len(positives),
        "negative_count": len(negatives),
        "recall_at_k": _mean([r["recall_at_k"] for r in positives]),
        "mrr": _mean([r["mrr"] for r in positives]),
        "ndcg_at_10": _mean([r["ndcg_at_10"] for r in positives]),
        "abstention_accuracy": (_mean([1.0 if r["abstention_correct"] else 0.0
                                       for r in negatives])
                                if negatives else None),
        "k": k,
        "results": scored,
    }


def _mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def _ndcg(expected: list[str], retrieved: list[str], top_n: int) -> float:
    gains = [1.0 if doc in expected else 0.0 for doc in retrieved[:top_n]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(expected), top_n)))
    return round(dcg / ideal, 4) if ideal else 0.0


def emit_template(root: str | None, out: Path, n: int = 30) -> dict:
    """Emit candidate queries for human labelling; never invent labels."""
    from certalpha.rag_evidence import get_index

    if root is None:
        from certalpha._paths import NOTES_DIR
        root = NOTES_DIR
    index = get_index(str(root), literature_only=True)
    seen, rows = set(), []
    for chunk in index.chunks:
        heading = (chunk.heading or "").strip()
        if len(heading) < 6 or heading.lower() in seen:
            continue
        seen.add(heading.lower())
        rows.append({"id": f"cand-{len(rows)+1:03d}", "query": heading,
                     "expected_docs": [], "labeled": False,
                     "label_source": "", "label_status": "UNLABELED"})
        if len(rows) >= n:
            break
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                   encoding="utf-8")
    return {"written": len(rows), "path": str(out),
            "note": "Fill expected_docs and set labeled=true before scoring."}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Label-driven RAG evaluation")
    parser.add_argument("--eval-set", type=Path)
    parser.add_argument("--emit-template", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("rag_eval_seed.jsonl"))
    parser.add_argument("--root", default=None)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--fusion", action="store_true",
                        help="enable synonym expansion + RRF for this evaluation")
    parser.add_argument("--template-size", type=int, default=30)
    args = parser.parse_args(argv)

    if args.emit_template:
        print(json.dumps(emit_template(args.root, args.out, args.template_size),
                         ensure_ascii=False, indent=2))
        return 0
    if not args.eval_set:
        parser.error("--eval-set or --emit-template is required")
    report = evaluate(args.eval_set, root=args.root, k=args.k, fusion=args.fusion)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
