#!/usr/bin/env python3
"""Diagnostic evaluation of Finance RAG v1.4 — PIT-secured retrieval with
full stage-level diagnostics.

This is a NON-DESTRUCTIVE diagnostic wrapper.  It uses FinanceRetrievalAdapter
to add PIT pre-filtering and record stage-level counters.
No existing function signature is changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from certalpha.finance_rag import (
    UNKNOWN,
    Citation,
    FinanceDocument,
    FinanceResult,
    build_entity_alias_map,
    build_entity_graph,
    check_numeric_preservation,
    filter_by_as_of,
    format_abstention,
    infer_intent,
    multi_hop_search,
    resolve_entity,
    resolve_relation,
    route_query,
    should_abstain,
    stable_hash,
)
from certalpha.finance_rag_ptw import FinanceRetrievalAdapter, RetrievalDiagnostics
from certalpha.kb_rag import Chunk, split_markdown


# ── Data Models ─────────────────────────────────────────────────────────

@dataclass
class DiagEvalReport:
    """Evaluation report with per-stage diagnostics."""
    fixture_sha256: str = ""
    query_count: int = 0
    recall_at_k: float = 0.0
    mrr: float = 0.0
    citation_precision: float = 0.0
    citation_recall: float = 0.0
    temporal_leakage_count: int = 0
    abstention_accuracy: float = 0.0
    unknown_rate: float = 0.0
    condition_completeness: float = 0.0
    latency_ms_median: float = -1.0
    latency_ms_p95: float = -1.0
    pit_filter_avg_pct: float = 0.0        # avg % of chunks removed by PIT
    pit_filter_records: list[dict] = field(default_factory=list)
    results: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ── Fixture helpers ─────────────────────────────────────────────────────

def _expand_to_chunks(fixture: dict, content_sha256_map: dict[str, str] | None = None) -> list[Chunk]:
    """Expand fixture documents to kb_rag Chunks, injecting content_sha256.

    Mirrors the original eval's _expand_to_chunks but propagates real SHA-256.
    """
    chunks: list[Chunk] = []
    for doc_entry in fixture.get("documents", []):
        text = doc_entry.get("text", "")
        rel_path = doc_entry.get("doc", "")
        heading = doc_entry.get("heading", rel_path)
        source_tier = doc_entry.get("source_tier", "S4")
        content_sha256 = doc_entry.get("content_sha256", "UNKNOWN")
        if content_sha256_map is not None:
            content_sha256_map[rel_path] = content_sha256
        parsed = split_markdown(text, rel_path)
        for chunk in parsed:
            chunk.heading = heading
            chunk.source_tier = source_tier
            chunk.document_sha256 = content_sha256
        chunks.extend(parsed)
    return chunks


def _extract_finance_docs(fixture: dict) -> list[FinanceDocument]:
    """Extract FinanceDocument list from fixture."""
    from certalpha.finance_rag import adapt_chunk_to_finance_doc
    docs: list[FinanceDocument] = []
    chunks = _expand_to_chunks(fixture)
    for doc_entry in fixture.get("documents", []):
        rel_path = doc_entry.get("doc", "")
        content_sha256 = doc_entry.get("content_sha256", "UNKNOWN")
        source_tier = doc_entry.get("source_tier", "UNKNOWN")
        published_at = doc_entry.get("available_at", "UNKNOWN")
        chunk_for_doc = next((c for c in chunks if c.doc == rel_path), None)
        if chunk_for_doc:
            fd = adapt_chunk_to_finance_doc(chunk_for_doc, content_sha256=content_sha256, source_path=rel_path)
        else:
            from certalpha.finance_rag import TimestampSet
            fd = FinanceDocument(doc_id=rel_path, content_sha256=content_sha256,
                                 timestamps=TimestampSet(
                                     published_at=published_at,
                                     available_at=published_at,
                                     effective_at=published_at,
                                 ))
        fd.source_tier = source_tier
        if chunk_for_doc:
            # Recreate timestamps since TimestampSet is frozen
            from certalpha.finance_rag import TimestampSet
            fd.timestamps = TimestampSet(
                published_at=published_at,
                available_at=published_at,
                effective_at=published_at,
            )
        docs.append(fd)
    return docs


# ── Diagnostics-Recording Pipeline ─────────────────────────────────────


def _resolve_expected(case: dict) -> list[str]:
    """Return expected_docs list, supporting both singular and plural keys."""
    docs = case.get("expected_docs", []) or [case.get("expected_doc", "")] or []
    return [d for d in docs if d]

def _build_content_sha256_map(fixture: dict) -> dict[str, str]:
    """doc_id → content_sha256."""
    m: dict[str, str] = {}
    for doc_entry in fixture.get("documents", []):
        doc = doc_entry.get("doc", "")
        sha = doc_entry.get("content_sha256", "UNKNOWN")
        m[doc] = sha
    return m


def evaluate(fixture_path: Path) -> DiagEvalReport:
    """Full evaluation with PIT-secured retrieval + diagnostics."""
    raw = fixture_path.read_bytes()
    fixture = json.loads(raw)
    fixture_sha = hashlib.sha256(raw).hexdigest()

    # ── Build mapping and chunk pool ──
    content_sha256_map = _build_content_sha256_map(fixture)
    chunks = _expand_to_chunks(fixture, content_sha256_map)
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
    pit_filter_pcts: list[float] = []
    pit_filter_records: list[dict] = []

    for case in fixture.get("queries", []):
        start = time.perf_counter()
        q_text = case.get("query", "")
        q_id = case.get("id", str(len(results)))
        expected_docs = _resolve_expected(case) or [case.get("expected_doc", "")] or []
        expected_docs = [d for d in expected_docs if d]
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

        # 4. PIT-secured search via adapter
        adapter = FinanceRetrievalAdapter(
            chunks, fin_docs=fin_docs, content_sha256_map=content_sha256_map,
        )
        # Thresholding disabled in adapter — bind_citations_from_chunks handles it
        hits, diag = adapter.search(
            q_text,
            display_k=4,
            candidate_k=100,
            min_score=0.0,
            rel_floor=0.0,
            as_of=as_of,
        )

        # Record PIT filter stats
        pit_filter_pcts.append(
            (diag.pit_filter_removed / diag.total_chunks * 100)
            if diag.total_chunks > 0 else 0.0
        )
        pit_filter_records.append({
            "query_id": q_id,
            "as_of": as_of,
            "total_chunks": diag.total_chunks,
            "pit_removed": diag.pit_filter_removed,
            "pit_removed_by_field": diag.pit_filter_removed_by_field,
            "candidate_k": diag.candidate_k,
            "final_k": diag.final_candidates,
            "zero_reason": diag.zero_reason,
        })

        # 5. Build citations from surviving chunks
        from certalpha.finance_rag import bind_citations_from_chunks
        citations = bind_citations_from_chunks(q_text, [c for c, _ in hits], top_k=4)

        # 6. Check abstention
        abstain, abstain_reason = should_abstain(q_text, citations)

        # 7. Dependency check
        condition_ok = True

        # 8. Temporal leakage check (post-hoc, for reporting)
        fin_docs_filtered = filter_by_as_of(fin_docs, as_of)
        retrieved_docs_in = set(c.doc_id for c in citations)
        found_future = any(
            fd.timestamps.published_at != UNKNOWN
            and as_of != UNKNOWN
            and fd.timestamps.published_at > as_of
            for fd in fin_docs_filtered
            if fd.doc_id in retrieved_docs_in
        )
        if found_future:
            total_temporal_leakage += 1

        for dep in case.get("dependency_checks", []):
            if dep.get("predicate") == "is_before" and dep.get("subject"):
                c_text = " ".join(c.excerpt for c in citations)
                if dep["subject"] not in q_text and dep["subject"] not in c_text:
                    condition_ok = False

        # Build FinanceResult
        retrieved_docs = list(set(c.doc_id for c in citations))
        result = FinanceResult(
            query_id=q_id,
            citations=citations,
            abstained=abstain,
            abstain_reason=abstain_reason,
            retrieved_docs=retrieved_docs,
            unresolved_entities=unresolved,
            temporal_leakage=found_future,
            numeric_context_preserved=check_numeric_preservation(q_text, citations),
            condition_completeness=condition_ok,
        )

        elapsed = (time.perf_counter() - start) * 1000
        result.latency_ms = round(elapsed, 2)
        latencies.append(elapsed)
        results.append(result)

    # ── Compute metrics ──
    non_abstain = [r for r in results if not r.abstained]
    recall_hits = sum(
        1 for r in non_abstain
        for case in fixture.get("queries", [])
        if case.get("id") == r.query_id
        and any(d in r.retrieved_docs for d in _resolve_expected(case))
    )
    recall_at_k = recall_hits / len(non_abstain) if non_abstain else 0.0

    # MRR
    mrr_scores = []
    for case in fixture.get("queries", []):
        for r in results:
            if r.query_id == case.get("id") and not r.abstained:
                expected = _resolve_expected(case)
                rank = None
                for i, c in enumerate(r.citations):
                    if c.doc_id in expected:
                        rank = i + 1
                        break
                if rank:
                    mrr_scores.append(1.0 / rank)
                break
    mrr = statistics.mean(mrr_scores) if mrr_scores else 0.0

    # Citation precision
    total_valid = 0
    total_correct_cite = 0
    for r in results:
        if r.abstained:
            continue
        for case in fixture.get("queries", []):
            if case.get("id") == r.query_id:
                expected = _resolve_expected(case)
                for c in r.citations:
                    if c.valid():
                        total_valid += 1
                        if c.doc_id in expected:
                            total_correct_cite += 1
    citation_precision = total_correct_cite / total_valid if total_valid > 0 else 0.0

    # Citation recall
    expected_total = 0
    expected_cited = 0
    for case in fixture.get("queries", []):
        for r in results:
            if r.query_id == case.get("id") and not r.abstained:
                expected = _resolve_expected(case)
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

    unknown_rate = total_unknown_entities / total_entity_mentions if total_entity_mentions > 0 else 0.0
    completeness_count = sum(1 for r in results if r.condition_completeness)
    condition_completeness_rate = completeness_count / len(results) if results else 0.0

    pit_filter_avg_pct = statistics.mean(pit_filter_pcts) if pit_filter_pcts else 0.0

    return DiagEvalReport(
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
        pit_filter_avg_pct=round(pit_filter_avg_pct, 2),
        pit_filter_records=pit_filter_records,
        results=[r.to_dict() for r in results],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = evaluate(args.fixture)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Report written to {args.output}")
    print(f"  Queries: {report.query_count}")
    print(f"  Recall@k: {report.recall_at_k}")
    print(f"  MRR: {report.mrr}")
    print(f"  Abstention accuracy: {report.abstention_accuracy}")
    print(f"  Temporal leakage: {report.temporal_leakage_count}")
    print(f"  PIT filter avg: {report.pit_filter_avg_pct}%")
    print(f"  Citation precision: {report.citation_precision}")
    print(f"  Citation recall: {report.citation_recall}")


if __name__ == "__main__":
    main()