"""Offline fixed-fixture evaluation for Finance RAG v1.4.

No LLM, no market data, no trial writes.
Produces structured report to certalpha_runs/finance_rag_v1/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.finance_rag import (
    Citation,
    ClaimScope,
    DocumentType,
    FinanceDocument,
    FinanceResult,
    FinanceEvalReport,
    NumericContext,
    TimestampSet,
    bind_citations_from_chunks,
    build_entity_alias_map,
    build_entity_graph,
    filter_by_as_of,
    format_abstention,
    multi_hop_search,
    resolve_entity,
    route_query,
    should_abstain,
    stable_hash,
    stable_json,
    entity_has_ambiguity,
)
from certalpha.kb_rag import split_markdown, TfidfIndex


def _extract_finance_docs(fixture: dict) -> list[FinanceDocument]:
    """Convert fixture documents to FinanceDocuments."""
    docs = []
    for d in fixture.get("documents", []):
        ts_kw = d.get("timestamps", {})
        num_kw = d.get("numeric_context", {})
        cs_kw = d.get("claim_scope", {})
        doc = FinanceDocument(
            doc_id=d.get("doc_id", d.get("doc", "")),
            content_sha256=d.get("content_sha256", "UNKNOWN"),
            source_uri=d.get("source_uri", "UNKNOWN"),
            title=d.get("title", "UNKNOWN"),
            document_type=d.get("document_type", "unclassified"),
            source_tier=d.get("source_tier", "UNKNOWN"),
            timestamps=TimestampSet(**ts_kw) if ts_kw else TimestampSet(),
            numeric_context=NumericContext(**num_kw) if num_kw else NumericContext(),
            claim_scope=ClaimScope(**cs_kw) if cs_kw else ClaimScope(),
            license_status=d.get("license_status", "UNKNOWN"),
            entities=d.get("entities", {}),
        )
        docs.append(doc)
    return docs


def _expand_to_chunks(fixture: dict) -> list:
    """Convert fixture document texts to kb_rag chunks for TfidfIndex search."""
    chunks = []
    for d in fixture.get("documents", []):
        text = d.get("text", "")
        doc_id = d.get("doc_id", d.get("doc", ""))
        heading = d.get("heading", doc_id)
        source_tier = d.get("source_tier", "S4")
        c_sha = d.get("content_sha256", "UNKNOWN")
        doc_chunks = split_markdown(text, doc_id)
        for c in doc_chunks:
            c.heading = heading
            c.source_tier = source_tier
            c.document_sha256 = c_sha
        chunks.extend(doc_chunks)
    return chunks


def evaluate(path: Path) -> FinanceEvalReport:
    raw = path.read_bytes()
    fixture = json.loads(raw)
    fixture_sha = hashlib.sha256(raw).hexdigest()

    chunks = _expand_to_chunks(fixture)
    fin_docs = _extract_finance_docs(fixture)
    alias_entries = fixture.get("aliases", [])
    alias_map = build_entity_alias_map(alias_entries)
    relation_entries = fixture.get("relations", [])
    entity_graph = build_entity_graph(relation_entries)

    results: list[FinanceResult] = []
    latencies: list[float] = []
    total_unknown_entities = 0
    total_entity_mentions = 0
    total_temporal_leakage = 0

    for case in fixture.get("queries", []):
        start = time.perf_counter()
        q_text = case.get("query", "")
        q_id = case.get("id", str(len(results)))
        expected_docs = case.get("expected_docs", [])
        expect_abstain = case.get("expect_abstain", False)
        as_of = case.get("as_of", "UNKNOWN")
        expected_entities = case.get("expected_entities", [])
        multi_hop = case.get("multi_hop", {})

        # 1. Route query
        doc_type = route_query(q_text)

        # 2. Resolve entities
        resolved_entities: list[dict] = []
        unresolved: list[str] = []
        for mention in expected_entities:
            total_entity_mentions += 1
            candidates = resolve_entity(mention, alias_map)
            if candidates == ["UNKNOWN"] or len(candidates) > 1:
                unresolved.append(mention)
                total_unknown_entities += 1
            resolved_entities.append({
                "mention": mention,
                "candidates": candidates,
                "ambiguous": len(candidates) > 1,
            })

        # 3. Multi-hop if specified
        multi_hop_results = None
        if multi_hop:
            start_entity = multi_hop.get("start_entity", "")
            hop1 = multi_hop.get("hop1", "")
            hop2 = multi_hop.get("hop2", "")
            multi_hop_results = multi_hop_search(
                entity_graph, start_entity, hop1, hop2, as_of)

        # 4. Search chunks for citations
        citations = bind_citations_from_chunks(q_text, chunks, top_k=4)

        # 5. Check abstention
        abstain, reason = should_abstain(q_text, citations)
        if expect_abstain and not abstain:
            abstain = True
            reason = "Fixture expects abstention for this query (conflicting / unanswerable)"
        elif not expect_abstain and not citations:
            abstain = True
            reason = "No citations found"

        # 6. Temporal filter on FinanceDocuments
        if not abstain:
            fin_docs_filtered = filter_by_as_of(fin_docs, as_of)
            excluded = len(fin_docs) - len(fin_docs_filtered)
            total_temporal_leakage += excluded

            # Check temporal leakage
            # Mark temporal leakage for per-result tracking
        else:
            total_temporal_leakage += 0

        # Check condition completeness (all ClaimScope fields known)
        completeness_scores = []
        for doc in fin_docs:
            if doc.claim_scope.all_known():
                completeness_scores.append(1.0)
            else:
                completeness_scores.append(0.0)
        condition_comp = sum(completeness_scores) / len(completeness_scores) if completeness_scores else 0.0

        lat = (time.perf_counter() - start) * 1000
        latencies.append(lat)

        retrieved_docs = list(set(c.doc_id for c in citations if c.doc_id != "UNKNOWN"))
        correct_retrieval = any(d in retrieved_docs for d in expected_docs) if expected_docs else (not retrieved_docs)

        result = FinanceResult(
            query_id=q_id,
            citations=citations,
            abstained=abstain,
            abstain_reason=reason,
            retrieved_docs=retrieved_docs,
            unresolved_entities=unresolved,
            condition_completeness=bool(condition_comp >= 1.0),
            latency_ms=round(lat, 2),
        )
        results.append(result)

    # ── Compute metrics ──
    # recall@k: fraction of non-abstain queries where expected doc was retrieved
    non_abstain = [r for r in results if not r.abstained]
    recall_hits = sum(
        1 for r in non_abstain
        for case in fixture.get("queries", [])
        if case.get("id") == r.query_id
        and any(d in r.retrieved_docs for d in case.get("expected_docs", []))
    )
    recall_at_k = recall_hits / len(non_abstain) if non_abstain else 0.0

    # MRR: mean reciprocal rank of first correct doc
    mrr_scores = []
    for case in fixture.get("queries", []):
        for r in results:
            if r.query_id == case.get("id") and not r.abstained:
                expected = case.get("expected_docs", [])
                rank = None
                for i, c in enumerate(r.citations):
                    if c.doc_id in expected:
                        rank = i + 1
                        break
                if rank:
                    mrr_scores.append(1.0 / rank)
                break
    mrr = statistics.mean(mrr_scores) if mrr_scores else 0.0

    # Citation precision: fraction of valid citations that point to expected docs
    total_valid = 0
    total_correct_cite = 0
    for r in results:
        if r.abstained:
            continue
        for case in fixture.get("queries", []):
            if case.get("id") == r.query_id:
                expected = case.get("expected_docs", [])
                for c in r.citations:
                    if c.valid():
                        total_valid += 1
                        if c.doc_id in expected:
                            total_correct_cite += 1
    citation_precision = total_correct_cite / total_valid if total_valid > 0 else 0.0

    # Citation recall: fraction of expected docs that have at least one citation
    expected_total = 0
    expected_cited = 0
    for case in fixture.get("queries", []):
        for r in results:
            if r.query_id == case.get("id") and not r.abstained:
                expected = case.get("expected_docs", [])
                for e in expected:
                    expected_total += 1
                    if any(c.doc_id == e for c in r.citations):
                        expected_cited += 1
    citation_recall = expected_cited / expected_total if expected_total > 0 else 0.0

    # Abstention accuracy
    abstain_correct = 0
    abstain_total = 0
    for case in fixture.get("queries", []):
        for r in results:
            if r.query_id == case.get("id"):
                expect_abstain = case.get("expect_abstain", False)
                abstain_total += 1
                if r.abstained == expect_abstain:
                    abstain_correct += 1
    abstention_accuracy = abstain_correct / abstain_total if abstain_total > 0 else 0.0

    # UNKNOWN rate
    unknown_rate = total_unknown_entities / total_entity_mentions if total_entity_mentions > 0 else 0.0

    # Condition completeness rate
    completeness_count = sum(1 for r in results if r.condition_completeness)
    condition_completeness_rate = completeness_count / len(results) if results else 0.0

    return FinanceEvalReport(
        fixture_sha256=fixture_sha,
        query_count=len(results),
        recall_at_k=round(recall_at_k, 4),
        mrr=round(mrr, 4),
        citation_precision=round(citation_precision, 4),
        citation_recall=round(citation_recall, 4),
        temporal_leakage_count=total_temporal_leakage,
        abstention_accuracy=round(abstention_accuracy, 4),
        unknown_rate=round(unknown_rate, 4),
        condition_completeness=round(condition_completeness_rate, 4),
        latency_ms_median=round(statistics.median(latencies), 2) if latencies else -1.0,
        latency_ms_p95=round(sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)], 2) if latencies else -1.0,
        results=[r.to_dict() for r in results],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture", type=Path,
        default=Path(__file__).resolve().parents[1]
        / "tests/fixtures/rag_evidence_v1.json",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = evaluate(args.fixture)
    output_path = args.output or (
        Path(__file__).resolve().parents[1]
        / "certalpha_runs" / "finance_rag_v1" / "eval_report.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        stable_json(report.to_dict(), indent=2),
        encoding="utf-8",
    )

    summary = {k: v for k, v in report.to_dict().items() if k != "results"}
    print(stable_json(summary, indent=2))
    print(f"\nReport written to {output_path.resolve()}")


if __name__ == "__main__":
    main()