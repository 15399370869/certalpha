"""Tests for certalpha.finance_rag — v1.4 financial-domain RAG module.

Synthetic fixture only; no production data touched.
"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from certalpha.finance_rag import (
    UNKNOWN,
    Citation,
    ClaimScope,
    DocumentType,
    EntityAlias,
    EvidencePath,
    FinanceDocument,
    FinanceQuery,
    FinanceResult,
    NumericContext,
    RelationType,
    SourceTier,
    TimestampSet,
    adapt_chunk_to_finance_doc,
    bind_citations_from_chunks,
    build_entity_alias_map,
    build_entity_graph,
    check_numeric_preservation,
    entity_has_ambiguity,
    filter_by_as_of,
    format_abstention,
    format_citations_block,
    infer_intent,
    multi_hop_search,
    resolve_entity,
    resolve_relation,
    route_query,
    should_abstain,
    stable_hash,
    stable_json,
)
from certalpha.kb_rag import Chunk as KbChunk, split_markdown


# ═══════════════════════════════════════════════════════════════════════════
# §1  Contract & Serialization
# ═══════════════════════════════════════════════════════════════════════════

class TestSentinels:
    def test_unknown_is_always_string(self):
        assert UNKNOWN == "UNKNOWN"
        assert isinstance(UNKNOWN, str)


class TestDocumentTypeEnum:
    def test_all_values_are_strings(self):
        for t in DocumentType:
            assert isinstance(t.value, str)

    def test_mixed_is_present(self):
        assert DocumentType.MIXED.value == "mixed"


class TestSourceTierEnum:
    def test_unknown_tier(self):
        assert SourceTier.UNKNOWN_TIER.value == "UNKNOWN"

    def test_s4_is_unverified(self):
        assert SourceTier.S4_UNVERIFIED.value == "S4"


class TestTimestampSet:
    def test_default_all_unknown(self):
        ts = TimestampSet()
        assert ts.all_unknown()

    def test_partial_known(self):
        ts = TimestampSet(published_at="2024-01-15")
        assert not ts.all_unknown()
        assert ts.published_at == "2024-01-15"

    def test_roundtrip_dict(self):
        ts = TimestampSet(published_at="2024-06-01", available_at="2024-06-05")
        d = ts.to_dict()
        assert d["published_at"] == "2024-06-01"
        assert d["available_at"] == "2024-06-05"


class TestClaimScope:
    def test_default_not_all_known(self):
        cs = ClaimScope()
        assert not cs.all_known()

    def test_all_known(self):
        cs = ClaimScope(interval="2020-2024", universe="HS300",
                        cost="0.3%", protocol="月度调仓",
                        data_version="v3.2", code_version="r1.4")
        assert cs.all_known()

    def test_missing_one(self):
        cs = ClaimScope(interval="2020-2024", universe="HS300",
                        cost="0.3%", protocol="月度调仓",
                        data_version="v3.2")
        assert not cs.all_known()


class TestNumericContext:
    def test_preserves_unit(self):
        nc = NumericContext(original_value="12.5", unit="%", currency="CNY",
                            period="FY2024")
        assert nc.unit == "%"
        assert nc.currency == "CNY"


class TestFinanceDocument:
    def test_from_dict_roundtrip(self):
        d = {
            "doc_id": "test_doc",
            "content_sha256": "a" * 64,
            "source_uri": "https://example.com",
            "title": "Test",
            "document_type": "research_paper",
            "source_tier": "S1",
            "timestamps": {"published_at": "2024-01-01"},
            "numeric_context": {"unit": "%"},
            "claim_scope": {"interval": "2020-2024"},
            "extracted_text": True,
            "license_status": "open",
            "entities": {"苹果": "AAPL"},
        }
        doc = FinanceDocument.from_dict(d)
        assert doc.doc_id == "test_doc"
        assert doc.content_sha256 == "a" * 64
        assert doc.timestamps.published_at == "2024-01-01"
        assert doc.numeric_context.unit == "%"
        assert doc.claim_scope.interval == "2020-2024"
        assert doc.entities["苹果"] == "AAPL"

    def test_to_dict(self):
        doc = FinanceDocument(
            doc_id="d1",
            document_type="factor_note",
            source_tier="S3",
            entities={"平安": "601318.SH"},
        )
        d = doc.to_dict()
        assert d["doc_id"] == "d1"
        assert d["document_type"] == "factor_note"
        assert d["entities"]["平安"] == "601318.SH"


class TestCitation:
    def test_valid_citation(self):
        c = Citation(
            source_sha256="a" * 64,
            doc_id="test.md",
            heading_path="root / section",
            excerpt="some text",
            char_start=10,
            char_end=50,
            chunk_id="chunk_001",
        )
        assert c.valid()

    def test_invalid_without_sha(self):
        c = Citation(
            source_sha256=UNKNOWN,
            doc_id="test.md",
            char_start=0,
            char_end=10,
        )
        assert not c.valid()

    def test_invalid_negative_start(self):
        c = Citation(
            source_sha256="a" * 64,
            doc_id="test.md",
            char_start=-1,
            char_end=5,
        )
        assert not c.valid()


class TestStableJson:
    def test_sorted_keys(self):
        a = stable_json({"b": 1, "a": 2})
        b = stable_json({"a": 2, "b": 1})
        assert a == b

    def test_enum_serializes_to_value(self):
        d = {"type": DocumentType.FACTOR_NOTE}
        s = stable_json(d)
        assert '"factor_note"' in s

    def test_path_serializes(self):
        s = stable_json({"p": Path("a/b/c")})
        assert "a/b/c" in s

    def test_no_nan(self):
        with pytest.raises(ValueError):
            stable_json({"x": float("nan")})


class TestStableHash:
    def test_deterministic(self):
        a = stable_hash({"a": 1, "b": [2, 3]})
        b = stable_hash({"b": [2, 3], "a": 1})
        assert a == b

    def test_sha256_length(self):
        h = stable_hash("test")
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)


# ═══════════════════════════════════════════════════════════════════════════
# §2  Intent Router
# ═══════════════════════════════════════════════════════════════════════════

class TestRouteQuery:
    def test_financial_report(self):
        r = route_query("2024年年报营收")
        assert r == DocumentType.FINANCIAL_REPORT.value

    def test_factor_note(self):
        r = route_query("动量因子测试结果")
        assert r == DocumentType.FACTOR_NOTE.value

    def test_research_paper(self):
        r = route_query("这个因子机制在论文中有支撑吗")
        assert r == DocumentType.RESEARCH_PAPER.value

    def test_regulatory_filing(self):
        r = route_query("查看最新公告")
        assert r == DocumentType.REGULATORY_FILING.value

    def test_mixed_fallback(self):
        r = route_query("完全无关的内容")
        assert r == DocumentType.MIXED.value

    def test_company_disclosure(self):
        r = route_query("公司投资者路演")
        assert r == DocumentType.COMPANY_DISCLOSURE.value


class TestInferIntent:
    def test_numeric_detected(self):
        assert infer_intent("年化收益15%") == "numeric"

    def test_factual_detected(self):
        assert infer_intent("什么是动量因子") == "factual"

    def test_comparison_detected(self):
        assert infer_intent("A和B哪个因子更优") == "comparison"

    def test_mixed_fallback(self):
        assert infer_intent("随便看看") == "mixed"


# ═══════════════════════════════════════════════════════════════════════════
# §3  Entity Alias Resolution
# ═══════════════════════════════════════════════════════════════════════════

class TestEntityAlias:
    ALIAS_ENTRIES = [
        {"ticker": "601318.SH", "canonical_name": "中国平安",
         "aliases": ["平安", "平安集团"], "entity_id": "601318.SH"},
        {"ticker": "000001.SZ", "canonical_name": "平安银行",
         "aliases": ["平安银行"], "entity_id": "000001.SZ"},
        {"ticker": "600519.SH", "canonical_name": "贵州茅台",
         "aliases": ["茅台", "贵州茅台酒"], "entity_id": "600519.SH"},
    ]

    def test_build_map(self):
        m = build_entity_alias_map(self.ALIAS_ENTRIES)
        assert "中国平安" in m
        assert "平安" in m
        assert "平安银行" in m
        assert "600519.sh" in m or "600519.SH" in m

    def test_resolve_exact(self):
        m = build_entity_alias_map(self.ALIAS_ENTRIES)
        r = resolve_entity("中国平安", m)
        assert "601318.SH" in r

    def test_resolve_ambiguous(self):
        m = build_entity_alias_map(self.ALIAS_ENTRIES)
        # "平安" maps to both 601318.SH and 000001.SZ
        r = resolve_entity("平安", m)
        assert len(r) > 1

    def test_ambiguity_detected(self):
        m = build_entity_alias_map(self.ALIAS_ENTRIES)
        assert entity_has_ambiguity("平安", m)

    def test_no_ambiguity(self):
        m = build_entity_alias_map(self.ALIAS_ENTRIES)
        assert not entity_has_ambiguity("贵州茅台", m)

    def test_unknown_entity(self):
        m = build_entity_alias_map(self.ALIAS_ENTRIES)
        r = resolve_entity("不存在的公司", m)
        assert r == [UNKNOWN]


# ═══════════════════════════════════════════════════════════════════════════
# §4  Time Filter (PIT)
# ═══════════════════════════════════════════════════════════════════════════

class TestFilterByAsOf:
    def make_docs(self):
        return [
            FinanceDocument(doc_id="past", timestamps=TimestampSet(published_at="2024-01-01")),
            FinanceDocument(doc_id="future", timestamps=TimestampSet(published_at="2025-06-01")),
            FinanceDocument(doc_id="unknown_ts", timestamps=TimestampSet()),
        ]

    def test_future_excluded(self):
        docs = self.make_docs()
        filtered = filter_by_as_of(docs, "2024-06-01")
        ids = [d.doc_id for d in filtered]
        assert "past" in ids
        assert "future" not in ids

    def test_unknown_timestamps_kept(self):
        docs = self.make_docs()
        filtered = filter_by_as_of(docs, "2024-06-01")
        ids = [d.doc_id for d in filtered]
        assert "unknown_ts" in ids

    def test_no_as_of_no_filter(self):
        docs = self.make_docs()
        filtered = filter_by_as_of(docs, UNKNOWN)
        assert len(filtered) == 3

    def test_all_past(self):
        docs = [
            FinanceDocument(doc_id="d1", timestamps=TimestampSet(published_at="2023-01-01")),
            FinanceDocument(doc_id="d2", timestamps=TimestampSet(available_at="2024-03-01")),
        ]
        filtered = filter_by_as_of(docs, "2024-06-01")
        assert len(filtered) == 2


# ═══════════════════════════════════════════════════════════════════════════
# §5  Citation Binding & Abstention
# ═══════════════════════════════════════════════════════════════════════════

class TestShouldAbstain:
    def test_no_citations_abstains(self):
        abstain, reason = should_abstain("test query", [])
        assert abstain
        assert "No traceable evidence" in reason

    def test_valid_citations_no_abstain(self):
        c = Citation(source_sha256="a" * 64, doc_id="test.md",
                     char_start=0, char_end=10)
        abstain, reason = should_abstain("test query", [c])
        assert not abstain

    def test_future_prediction_abstains(self):
        c = Citation(source_sha256="a" * 64, doc_id="test.md",
                     char_start=0, char_end=10)
        abstain, reason = should_abstain("预测下季度收益", [c])
        assert abstain
        assert "forward-looking" in reason


class TestCheckNumericPreservation:
    def test_value_found(self):
        c = Citation(source_sha256="a" * 64, doc_id="test.md",
                     excerpt="收益12.5%", char_start=0, char_end=20)
        assert check_numeric_preservation("12.5", [c], "12.5")

    def test_value_not_found(self):
        c = Citation(source_sha256="a" * 64, doc_id="test.md",
                     excerpt="收益有所提升", char_start=0, char_end=20)
        assert not check_numeric_preservation("12.5", [c], "12.5")


class TestFormatCitations:
    def test_only_valid_returned(self):
        valid = Citation(source_sha256="a" * 64, doc_id="d1",
                         char_start=0, char_end=5)
        invalid = Citation(source_sha256=UNKNOWN, doc_id="d2",
                           char_start=-1, char_end=0)
        block = format_citations_block([valid, invalid])
        assert len(block) == 1
        assert block[0]["doc_id"] == "d1"


class TestFormatAbstention:
    def test_abstention_result(self):
        r = format_abstention("test query", "no evidence")
        assert r.abstained
        assert r.abstain_reason == "no evidence"
        assert r.query_id == UNKNOWN


# ═══════════════════════════════════════════════════════════════════════════
# §6  Multi-hop Relation
# ═══════════════════════════════════════════════════════════════════════════

class TestBuildEntityGraph:
    RELATIONS = [
        {"subject": "AAPL", "predicate": "reports", "object": "2024Q3 10-Q"},
        {"subject": "AAPL", "predicate": "reports", "object": "2024 Annual Report"},
        {"subject": "2024Q3 10-Q", "predicate": "mentions", "object": "operating margin"},
        {"subject": "2024Q3 10-Q", "predicate": "mentions", "object": "revenue"},
    ]

    def test_build_and_query(self):
        g = build_entity_graph(self.RELATIONS)
        assert "AAPL" in g
        assert "reports" in g["AAPL"]
        assert "2024Q3 10-Q" in g["AAPL"]["reports"]

    def test_empty_input(self):
        g = build_entity_graph([])
        assert g == {}


class TestResolveRelation:
    RELATIONS = [
        {"subject": "AAPL", "predicate": "reports", "object": "2024Q3 10-Q"},
        {"subject": "2024Q3 10-Q", "predicate": "mentions", "object": "operating margin"},
    ]

    def test_resolve_exact(self):
        g = build_entity_graph(self.RELATIONS)
        r = resolve_relation(g, "AAPL", "reports")
        assert "2024Q3 10-Q" in r

    def test_case_insensitive(self):
        g = build_entity_graph(self.RELATIONS)
        r = resolve_relation(g, "aapl", "reports")
        assert "2024Q3 10-Q" in r

    def test_no_match(self):
        g = build_entity_graph(self.RELATIONS)
        r = resolve_relation(g, "NONEXISTENT", "anything")
        assert r == []


class TestMultiHopSearch:
    RELATIONS = [
        {"subject": "AAPL", "predicate": "reports", "object": "2024Q3 10-Q"},
        {"subject": "2024Q3 10-Q", "predicate": "mentions", "object": "operating margin"},
        {"subject": "2024Q3 10-Q", "predicate": "mentions", "object": "revenue"},
    ]

    def test_two_hop_success(self):
        g = build_entity_graph(self.RELATIONS)
        path = multi_hop_search(g, "AAPL", "reports", "mentions")
        assert path.confidence == "HIGH"
        # Check that operating margin is in a hop
        hop_found = any("operating margin" in str(h) for h in path.hops)
        assert hop_found, f"Expected 'operating margin' in hops, got {path.hops}"

    def test_broken_chain_returns_low(self):
        g = build_entity_graph(self.RELATIONS)
        path = multi_hop_search(g, "AAPL", "reports", "cites")
        assert path.confidence == "LOW"

    def test_nonexistent_start(self):
        g = build_entity_graph(self.RELATIONS)
        path = multi_hop_search(g, "NONEXISTENT", "reports", "mentions")
        assert path.confidence == "LOW"


# ═══════════════════════════════════════════════════════════════════════════
# §7  Adapter
# ═══════════════════════════════════════════════════════════════════════════

class TestAdaptChunk:
    def _make_chunk(self, doc="test_note.md", heading="因子测试 / 动量因子",
                    text="测试文本", source_tier="S3", char_start=0, char_end=8):
        c = KbChunk(doc=doc, heading=heading, text=text,
                    source_tier=source_tier, char_start=char_start,
                    char_end=char_end, chunk_id="ck_001")
        c.document_sha256 = "a" * 64
        return c

    def test_converts_chunk(self):
        chunk = self._make_chunk()
        fd = adapt_chunk_to_finance_doc(chunk)
        assert fd.doc_id == "test_note.md"
        assert fd.title == "动量因子"
        assert fd.source_tier == "S3"

    def test_rejects_non_chunk(self):
        with pytest.raises(TypeError, match="kb_rag.Chunk"):
            adapt_chunk_to_finance_doc("not a chunk")

    def test_heading_path_handled(self):
        chunk = self._make_chunk(heading="a / b / c")
        fd = adapt_chunk_to_finance_doc(chunk)
        assert fd.title == "c"


# ═══════════════════════════════════════════════════════════════════════════
# §8  Integration — Citation retrieval via kb_rag chunks
# ═══════════════════════════════════════════════════════════════════════════

class TestBindCitationsFromChunks:
    SAMPLE_DOCS = [
        {
            "doc": "factor_note.md",
            "heading": "因子测试 / 动量因子",
            "text": "动量因子在2015-2024年间年化收益12.5%。区间覆盖HS300，月度换仓。"
                    "夏普比率0.8，最大回撤-15%。数据版本v3.2。",
            "source_tier": "S3",
        },
        {
            "doc": "research_paper.md",
            "heading": "论文 / 因子研究",
            "text": "本论文研究了A股市场动量因子的有效性。样本区间2005-2024年。"
                    "研究发现动量因子在HS300成分股中年化超额收益8.3%。",
            "source_tier": "S1",
        },
    ]

    def test_search_returns_citations(self):
        chunks = []
        for d in self.SAMPLE_DOCS:
            for c in split_markdown(d["text"], d["doc"]):
                c.heading = d["heading"]
                c.source_tier = d["source_tier"]
                c.document_sha256 = "a" * 64
                chunks.append(c)

        citations = bind_citations_from_chunks("动量因子年化收益", chunks)
        assert len(citations) > 0
        assert any(c.doc_id == "factor_note.md" for c in citations)

    def test_no_match_returns_empty(self):
        citations = bind_citations_from_chunks("zzz完全不存在的术语qqq", [], top_k=1)
        assert citations == []


# ═══════════════════════════════════════════════════════════════════════════
# §9  Edge cases
# ═══════════════════════════════════════════════════════════════════════════

class TestEdgeCases:
    def test_empty_entity_map(self):
        m = build_entity_alias_map([])
        assert m == {}

    def test_document_with_unknown_all(self):
        doc = FinanceDocument()
        assert doc.doc_id == UNKNOWN
        assert doc.timestamps.all_unknown()
        assert doc.source_tier == "UNKNOWN"

    def test_finance_result_unknown_query(self):
        r = FinanceResult(query_id=UNKNOWN)
        assert r.query_id == UNKNOWN
        assert not r.abstained

    def test_citation_char_range(self):
        c = Citation(source_sha256="a" * 64, doc_id="test.md",
                     char_start=10, char_end=10)
        assert not c.valid()

    def test_relation_type_enum(self):
        assert RelationType.ISSUES.value == "issues"


# ═══════════════════════════════════════════════════════════════════════════
# §10  Existing regression — rag_evidence_v1
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.regression
class TestExistingEvalNotBroken:
    """Verify the finance_rag module can load and process the existing v1 fixture
    without raising, and produces expected schema fields."""

    FIXTURE_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "rag_evidence_v1.json"

    def test_load_existing_fixture(self):
        if not self.FIXTURE_PATH.exists():
            pytest.skip("Fixture not found; not a regression failure")
        raw = self.FIXTURE_PATH.read_bytes()
        fixture = json.loads(raw)
        assert "queries" in fixture
        assert "documents" in fixture

    def test_process_existing_fixture(self):
        if not self.FIXTURE_PATH.exists():
            pytest.skip("Fixture not found; not a regression failure")
        from scripts.evaluate_finance_rag_v1 import evaluate
        report = evaluate(self.FIXTURE_PATH)
        assert report.query_count > 0
        assert report.recall_at_k >= 0.0
        assert report.temporal_leakage_count >= 0
        assert report.fixture_sha256 is not None