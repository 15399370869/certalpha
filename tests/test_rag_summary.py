"""Document summaries are extractive, deterministic retrieval aids."""
from certalpha.kb_rag import Chunk
from certalpha.rag_summary import build_doc_summaries, build_summary_index


def _chunk(cid, doc, heading, text, start=0):
    return Chunk(chunk_id=cid, doc=doc, heading=heading, text=text,
                 document_sha256="sha-" + doc, char_start=start,
                 char_end=start + len(text))


def test_summary_uses_headings_and_condition_lines():
    chunks = [
        _chunk("c1", "ht_kb/a.md", "动量 / 摘要",
               "## 摘要\n结论: 动量因子在下跌末端出现反转。\n样本区间 2015-2024。"),
        _chunk("c2", "ht_kb/a.md", "动量 / 风险",
               "## 风险\n局限: 未考虑交易成本与停牌。\n补充说明文字。", 50),
    ]
    summaries = build_doc_summaries(chunks)
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary.doc == "ht_kb/a.md"
    assert summary.heading == "文档摘要"
    assert getattr(summary, "is_summary") is True
    assert "动量" in summary.text and "结论" in summary.text
    assert "局限" in summary.text and "2015-2024" in summary.text
    assert len(summary.text) <= 700
    # Deterministic: same input, same bytes.
    assert build_doc_summaries(chunks)[0].text == summary.text


def test_tiny_document_has_no_summary():
    chunks = [_chunk("c1", "x.md", "短", "短")]
    assert build_doc_summaries(chunks) == []


def test_summary_index_stats_and_isolation():
    chunks = [
        _chunk("c1", "ht_kb/a.md", "动量 / 摘要",
               "## 摘要\n结论: 动量因子在样本区间内有效。"),
        _chunk("c2", "gf_kb/b.md", "价值 / 摘要",
               "## 摘要\n结论: 价值因子存在长期溢价。"),
    ]
    index, stats = build_summary_index(chunks)
    assert stats["documents"] == 2
    assert len(index.chunks) == 2
    assert all(getattr(c, "is_summary", False) for c in index.chunks)
    # Summaries are not in the section index; only the auxiliary index sees them.
    assert all(not getattr(c, "is_summary", False) for c in chunks)
