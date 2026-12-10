"""Query expansion and RRF are discovery aids, not new evidence."""
from certalpha.kb_rag import Chunk, TfidfIndex
from certalpha.rag_fusion import expand_query, fused_candidates
from certalpha.rag_policy import DEFAULT_POLICY, RetrievalPolicy

RELAXED = RetrievalPolicy(floor=0.01, cjk_strong_score=0.01,
                          latin_strong_score=0.01, include_weak=False)


def _chunk(cid, doc, heading, text):
    return Chunk(chunk_id=cid, doc=doc, heading=heading, text=text,
                 document_sha256="sha-" + doc)


def _index():
    return TfidfIndex([
        _chunk("c1", "a.md", "动量", "动量 反转 因子 在样本区间内出现反转效应。" * 4),
        _chunk("c2", "b.md", "Momentum",
               "momentum reversal factor in the sample period " * 6),
        _chunk("c3", "c.md", "价值", "价值 因子 长期 溢价 与 估值 修复。" * 4),
    ])


def test_expand_query_is_bidirectional_and_bounded():
    zh = expand_query("动量因子")
    assert zh[0] == "动量因子"
    assert any("momentum" in v and "factor" in v for v in zh)
    assert len(zh) <= 4

    en = expand_query("factor momentum")
    assert any("因子" in v and "动量" in v for v in en)
    assert len(en) <= 4


def test_expand_query_keeps_nonsense_unchanged():
    assert expand_query("zzz完全不存在的术语qqq") == ["zzz完全不存在的术语qqq"]


def test_fused_candidates_finds_cross_language_document_once():
    index = _index()
    hits = fused_candidates(index, "动量", policy=RELAXED, top_k=5)
    docs = [hit.chunk.doc for hit in hits]
    assert "a.md" in docs and "b.md" in docs
    assert len(docs) == len(set(docs))


def test_summary_match_promotes_document_but_not_summary_text():
    index = _index()
    summary_index = TfidfIndex([
        _chunk("s3", "c.md", "文档摘要", "价值 因子 长期 溢价 与 现金流 折现 讨论。"),
    ])
    index.summary_index = summary_index
    hits = fused_candidates(index, "现金流折现", policy=RELAXED, top_k=5)
    promoted = next(hit for hit in hits if hit.chunk.doc == "c.md")
    assert promoted.via_summary is True
    assert promoted.chunk.chunk_id == "c3"
    assert promoted.chunk.heading != "文档摘要"


def test_fusion_rejects_zero_score_noise():
    index = _index()
    hits = fused_candidates(index, "zzz完全不存在的术语qqq", policy=DEFAULT_POLICY, top_k=5)
    assert hits == []
