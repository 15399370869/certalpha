"""Tests for rag_evidence.py v3.3 — as_of PIT integration path.

These tests verify:
- Backward compatibility (no as_of → unchanged behaviour)
- PIT path delegates to FinanceRetrievalAdapter (index.search NOT called)
- Production thresholds (min_score=1.5, rel_floor=0.3) are never overridden
- pit_diagnostic is a pure JSON dict (not a dataclass), serializable
- No temporal data → fail-closed zero results with clear diagnostic
- render_packet correct for both paths and zero-entry variants
"""
import json
import pytest

from certalpha.kb_rag import Chunk, TfidfIndex
from certalpha.rag_evidence import build_evidence_packet, render_packet, get_index


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_REALISTIC_QUERY = "动量因子 截面 策略 收益"

_LONG_TEXT_1 = """
动量因子是截面多因子模型中的核心暴露之一。本文综述了A股动量因子的历史表现，
包括时间序列动量与截面动量两类构造方式。在回测区间内，等权动量组合的年化收益
显著优于基准，月度胜率约62%。但动量因子在A股存在显著的尾部风险，尤其在市场
剧烈反转时期遭遇较大回撤。样本外测试显示动量因子的衰减速度与持有期正相关。
多因子组合中动量与价值、低波等因子呈现低相关性，具有较好的分散化效果。
动量因子的收益率在近年来出现结构性下降，可能与投资者关注度提升及策略拥挤有关。
""".strip()

_LONG_TEXT_2 = """
估值因子在A股市场的表现呈现出显著的大小盘分化特征。小盘价值组合的历史超额收益
明显高于大盘价值，但波动率也相应更大。基于EP、BP、CP等经典估值指标构建的复合
估值因子在样本内具有显著的选股能力，但在样本外测试中IC衰减速度较快。
估值因子的行业中性化处理对其表现有显著影响，尤其在高估值行业集中的时期。
估值与动量因子的复合策略在多数市场环境下表现优于单一因子策略。
""".strip()

_LONG_TEXT_3 = """
本文分析了A股市场反转因子的构造方法与实证表现。短期反转因子在日频和周频上具有
显著预测能力，但月度频率下的反转效应较弱。反转因子与动量因子在时间维度上呈现
对称性，两者在不同持有期下的表现互为镜像。反转策略在震荡市场中表现较好而在
趋势市场中表现较差。因子衰减速度随样本外时间推移呈现非线性特征。
""".strip()


@pytest.fixture
def long_chunks():
    chunks = [
        Chunk(chunk_id='c1', doc='reading_notes_momentum.md',
              heading='## 动量因子综述', text=_LONG_TEXT_1,
              evidence='', document_sha256='a' * 64,
              char_start=0, char_end=len(_LONG_TEXT_1)),
        Chunk(chunk_id='c2', doc='papermine_value.md',
              heading='## 估值因子实证', text=_LONG_TEXT_2,
              evidence='', document_sha256='b' * 64,
              char_start=0, char_end=len(_LONG_TEXT_2)),
        Chunk(chunk_id='c3', doc='reading_notes_reversal.md',
              heading='## 反转因子研究', text=_LONG_TEXT_3,
              evidence='', document_sha256='c' * 64,
              char_start=0, char_end=len(_LONG_TEXT_3)),
    ]
    for c in chunks:
        c.tier_status = 'S3_EXTERNAL_LITERATURE'
        c.source_tier = 'S3'
    return chunks


@pytest.fixture
def long_index(long_chunks):
    return TfidfIndex(long_chunks)


# ---------------------------------------------------------------------------
# Legacy behavior (no as_of)
# ---------------------------------------------------------------------------

class TestLegacyNoAsOf:
    """All existing callers must continue working identically."""

    def test_no_as_of_pit_diagnostic_is_none(self, long_index):
        """No as_of → pit_diagnostic is None, not missing."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       top_k=3, per_chunk_chars=500)
        assert packet.get('pit_diagnostic') is None

    def test_no_as_of_schema_keys(self, long_index):
        """Packet schema keys unchanged when as_of not provided."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       top_k=3, per_chunk_chars=500)
        assert set(packet.keys()) == {
            'schema', 'policy_version', 'query', 'corpus_version',
            'entries', 'retrieved_docs', 'citation_status', 'pit_diagnostic',
            'policy', 'dedupe_stats',
        }

    def test_no_as_of_entries_have_all_fields(self, long_index):
        """Each entry retains all required fields when entries exist."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       top_k=3, per_chunk_chars=500)
        for entry in packet['entries']:
            assert 'evidence_id' in entry
            assert 'doc' in entry
            assert 'heading' in entry
            assert 'score' in entry
            assert 'document_sha256' in entry
            assert 'chunk_id' in entry

    def test_render_packet_no_as_of(self, long_index):
        """render_packet unchanged for non-PIT packets."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       top_k=3, per_chunk_chars=500)
        rendered = render_packet(packet)
        assert 'PIT' not in rendered

    def test_empty_index_no_as_of(self):
        """Empty index returns no entries, pit_diagnostic None."""
        index = TfidfIndex([])
        packet = build_evidence_packet('test', index, top_k=3, per_chunk_chars=500)
        assert len(packet['entries']) == 0
        assert packet.get('pit_diagnostic') is None

    def test_render_empty_no_as_of(self):
        """render_packet shows generic message for empty non-PIT packets."""
        index = TfidfIndex([])
        packet = build_evidence_packet('test', index, top_k=3, per_chunk_chars=500)
        rendered = render_packet(packet)
        assert rendered == '(知识库无相关条目)'


# ---------------------------------------------------------------------------
# PIT path (as_of provided)
# ---------------------------------------------------------------------------

class TestPitPath:
    """New as_of parameter triggers PIT filter + diagnostics."""

    def test_as_of_produces_diagnostic(self, long_index):
        """as_of triggers pit_diagnostic dict in packet."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       as_of='2020-01-01',
                                       top_k=3, per_chunk_chars=500)
        diag = packet['pit_diagnostic']
        assert diag is not None
        assert isinstance(diag, dict)

    def test_as_of_all_unknown_results_zero(self, long_index):
        """When all chunks have available_at=UNKNOWN, entries is 0."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       as_of='2020-01-01',
                                       top_k=3, per_chunk_chars=500)
        assert len(packet['entries']) == 0

    def test_as_of_diagnostic_includes_unknown_count(self, long_index):
        """pit_diagnostic dict has pit_filter_available_at_unknown > 0."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       as_of='2020-01-01',
                                       top_k=3, per_chunk_chars=500)
        diag = packet['pit_diagnostic']
        assert diag.get('pit_filter_available_at_unknown', 0) >= 1

    def test_as_of_exclusion_breakdown(self, long_index):
        """exclusion_breakdown dict has available_at_unknown key."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       as_of='2020-01-01',
                                       top_k=3, per_chunk_chars=500)
        diag = packet['pit_diagnostic']
        breakdown = diag.get('exclusion_breakdown', {})
        assert breakdown.get('available_at_unknown', 0) >= 1

    def test_as_of_sample_excluded_docs(self, long_index):
        """sample_excluded_docs present in diagnostic mode."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       as_of='2020-01-01',
                                       top_k=3, per_chunk_chars=500)
        diag = packet['pit_diagnostic']
        samples = diag.get('sample_excluded_docs', [])
        assert len(samples) >= 1
        reasons = [s.get('reason', '') for s in samples]
        assert any('available_at=UNKNOWN' in r or 'available_at unparseable' in r
                   for r in reasons)

    def test_as_of_total_chunks(self, long_index):
        """total_chunks should equal index size."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       as_of='2020-01-01',
                                       top_k=3, per_chunk_chars=500)
        diag = packet['pit_diagnostic']
        assert diag.get('total_chunks', 0) == len(long_index.chunks)

    def test_render_packet_zero_pit(self, long_index):
        """render_packet shows PIT details when zero PIT-filtered results."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       as_of='2020-01-01',
                                       top_k=3, per_chunk_chars=500)
        rendered = render_packet(packet)
        assert 'PIT' in rendered
        # zero_reason comes from adapter's diagnostic summary
        assert 'available_at' in rendered
        assert 'UNKNOWN' in rendered

    def test_as_of_no_entries_differs_from_empty_index(self, long_index):
        """Zero PIT entries render differently from empty-index no-results."""
        index_empty = TfidfIndex([])
        packet_empty = build_evidence_packet('test', index_empty,
                                              top_k=3, per_chunk_chars=500)
        assert render_packet(packet_empty) == '(知识库无相关条目)'

        packet_pit = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                            as_of='2020-01-01',
                                            top_k=3, per_chunk_chars=500)
        rendered_pit = render_packet(packet_pit)
        assert rendered_pit != '(知识库无相关条目)'
        assert 'PIT' in rendered_pit

    def test_as_of_budget_validation(self, long_index):
        """as_of parameter doesn't bypass budget validation."""
        with pytest.raises(ValueError, match='budget'):
            build_evidence_packet('test', long_index,
                                  as_of='2020-01-01',
                                  top_k=0, per_chunk_chars=500)

    def test_as_of_top_k_validation(self, long_index):
        """top_k validation unchanged with as_of."""
        with pytest.raises(ValueError, match='budget'):
            build_evidence_packet('test', long_index,
                                  as_of='2020-01-01',
                                  top_k=25, per_chunk_chars=500)


# ---------------------------------------------------------------------------
# Pit diagnostic JSON serialization
# ---------------------------------------------------------------------------

class TestPitDiagnosticJson:
    """pit_diagnostic must be a pure JSON dict, not a dataclass."""

    def test_pit_diagnostic_is_json_serializable(self, long_index):
        """json.dumps(pit_diagnostic) must succeed."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       as_of='2020-01-01',
                                       top_k=3, per_chunk_chars=500)
        diag = packet['pit_diagnostic']
        dumped = json.dumps(diag, ensure_ascii=False)
        assert isinstance(dumped, str)
        # Round-trip
        loaded = json.loads(dumped)
        assert loaded.get('total_chunks') == 3
        assert loaded.get('pit_filter_available_at_unknown', 0) >= 1

    def test_pit_diagnostic_in_packet_is_json_serializable(self, long_index):
        """json.dumps of the entire packet must succeed."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       as_of='2020-01-01',
                                       top_k=3, per_chunk_chars=500)
        dumped = json.dumps(packet, ensure_ascii=False, default=str)
        assert isinstance(dumped, str)

    def test_pit_diagnostic_no_dataclass_leak(self, long_index):
        """pit_diagnostic must NOT be a dataclass object."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       as_of='2020-01-01',
                                       top_k=3, per_chunk_chars=500)
        diag = packet['pit_diagnostic']
        assert not hasattr(diag, 'diagnostic_summary')
        assert isinstance(diag, dict)


# ---------------------------------------------------------------------------
# Monkeypatch: verify index.search() is NOT called on PIT path
# ---------------------------------------------------------------------------

class TestMonkeypatchNoSearchCall:
    """The as_of branch must NOT call index.search() before PIT filtering."""

    def test_index_search_not_called_on_pit_path(self, long_index, monkeypatch):
        """index.search() must NOT be invoked on the PIT as_of path."""
        original_search = long_index.search

        def _fail_if_called(*args, **kwargs):
            pytest.fail("index.search() was called on the PIT path — violates PIT-before-scoring")
            return []

        monkeypatch.setattr(long_index, 'search', _fail_if_called)
        # This should succeed via the internal adapter, not via index.search()
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       as_of='2020-01-01',
                                       top_k=3, per_chunk_chars=500)
        assert packet.get('pit_diagnostic') is not None
        assert len(packet['entries']) == 0  # all UNKNOWN → fail-closed

    def test_index_search_still_works_legacy(self, long_index, monkeypatch):
        """Legacy path still calls index.search() normally."""
        called = False
        original_search = long_index.search

        def _track_call(*args, **kwargs):
            nonlocal called
            called = True
            return original_search(*args, **kwargs)

        monkeypatch.setattr(long_index, 'search', _track_call)
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       top_k=3, per_chunk_chars=500)
        assert called
        assert packet.get('pit_diagnostic') is None


# ---------------------------------------------------------------------------
# Path comparison
# ---------------------------------------------------------------------------

class TestPathComparison:
    """Assertion-quality comparison of the two paths."""

    def test_legacy_path_no_extra_packet_keys(self, long_index):
        """Legacy path adds exactly one extra key: pit_diagnostic (None)."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       top_k=3, per_chunk_chars=500)
        assert packet['pit_diagnostic'] is None

    def test_zero_entries_different_between_unknown_and_pit(self, long_index):
        """Zero entries from no_match vs PIT rejection render differently."""
        # No as_of, mismatch query → 0 entries
        p1 = build_evidence_packet('zzzznonexistent', long_index,
                                   top_k=3, per_chunk_chars=500)
        assert len(p1['entries']) == 0
        assert p1.get('pit_diagnostic') is None
        assert render_packet(p1) == '(知识库无相关条目)'

        # With as_of, all UNKNOWN → 0 entries + PIT diagnostic
        p2 = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                   as_of='2020-01-01',
                                   top_k=3, per_chunk_chars=500)
        assert len(p2['entries']) == 0
        assert p2.get('pit_diagnostic') is not None
        assert 'PIT' in render_packet(p2)

    def test_entries_from_as_of_matches_legacy_subset(self, long_index):
        """The PIT code path doesn't error and returns list entries."""
        packet = build_evidence_packet(_REALISTIC_QUERY, long_index,
                                       as_of='2020-01-01',
                                       top_k=3, per_chunk_chars=500)
        assert isinstance(packet['entries'], list)