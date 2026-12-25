"""Offline fixed-fixture RAG evaluation. No LLM, market data, or trial writes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.kb_rag import TfidfIndex, split_markdown
from certalpha.rag_evidence import build_evidence_packet, _excerpt


def evaluate(path: Path) -> dict:
    raw = path.read_bytes()
    fixture = json.loads(raw)
    chunks = [c for d in fixture['documents'] for c in split_markdown(d['text'], d['doc'])]
    index = TfidfIndex(chunks)
    results, latencies, permissions = [], [], 0
    for case in fixture['queries']:
        start = time.perf_counter()
        packet = build_evidence_packet(case['query'], index)
        permissions += sum(e['permissions']['formal_claim_support'] for e in packet['entries'])
        latencies.append((time.perf_counter() - start) * 1000)
        expected = case.get('expected_doc')
        selected = next((e for e in packet['entries'] if e['doc'] == expected), None)
        old = index.search(case['query'], top_k=4)
        old_selected = next((c for c, _ in old if c.doc == expected), None)
        required = case.get('required_context', [])
        retained = sum(term in selected['excerpt'] for term in required) if selected else 0
        legacy_retained = sum(term in old_selected.text[:260] for term in required) if old_selected else 0
        # Separate diagnostic: ranking before the unchanged production threshold.
        # This does NOT feed context to the generator or count as a retrieval pass.
        unfiltered = index.search(case['query'], top_k=4, min_score=0, rel_floor=0)
        ranked = any(c.doc == expected for c, _ in unfiltered) if expected else None
        # Oracle-hit context test isolates compression from retrieval availability.
        gold = next((c for c in chunks if c.doc == expected), None)
        oracle = _excerpt(gold, case['query'], 1200)['excerpt'] if gold else ''
        results.append(dict(id=case['id'], expected_doc=expected,
                            retrieved_docs=packet['retrieved_docs'],
                            correct=bool(selected) if expected else not packet['entries'],
                            unfiltered_rank_hit=ranked,
                            oracle_context_retained=sum(t in oracle for t in required),
                            oracle_legacy_prefix_retained=sum(t in gold.text[:260] for t in required) if gold else 0,
                            required_context_count=len(required), context_retained=retained,
                            legacy_prefix_context_retained=legacy_retained))
    positive = [r for r in results if r['expected_doc']]
    negative = [r for r in results if not r['expected_doc']]
    denominator = sum(r['required_context_count'] for r in results)
    return dict(schema='rag-evaluation/v1', fixture_sha256=hashlib.sha256(raw).hexdigest(),
                scope='synthetic engineering fixture; not production relevance or investment evidence',
                query_count=len(results), positive_count=len(positive), negative_count=len(negative),
                recall_at_4=sum(r['correct'] for r in positive) / len(positive) if positive else None,
                no_answer_accuracy=sum(r['correct'] for r in negative) / len(negative) if negative else None,
                context_retention=sum(r['context_retained'] for r in results)/denominator if denominator else None,
                legacy_prefix_context_retention=sum(r['legacy_prefix_context_retained'] for r in results)/denominator if denominator else None,
                unfiltered_rank_recall_at_4=sum(bool(r['unfiltered_rank_hit']) for r in positive)/len(positive) if positive else None,
                oracle_context_retention=sum(r['oracle_context_retained'] for r in results)/denominator if denominator else None,
                oracle_legacy_prefix_retention=sum(r['oracle_legacy_prefix_retained'] for r in results)/denominator if denominator else None,
                latency_ms_median=statistics.median(latencies),
                latency_ms_p95=sorted(latencies)[max(0, int(len(latencies)*.95)-1)],
                formal_permissions_granted=permissions, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, default=Path(__file__).resolve().parents[1] /
                        'tests/fixtures/rag_evidence_v1.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = evaluate(args.fixture)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'results'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
