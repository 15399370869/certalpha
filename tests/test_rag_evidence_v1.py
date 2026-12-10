import hashlib
import json

import pytest

from certalpha.kb_rag import split_markdown
from certalpha.kb_rag import TfidfIndex, ST_SELF, build_kb_digest
from certalpha.rag_evidence import get_index, build_evidence_packet, render_packet


class RankedFixture:
    """Context tests provide ranked hits; real lexical thresholds tested separately."""
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, top_k=4):
        return [(c, 3.0) for c in self.chunks[:top_k]]


def test_duplicate_heading_identity_and_parent():
    body = "重复结果的正文足够长以保留有效信息。" * 5
    text = f"# A\n## Result\n{body}\n# B\n## Result\n{body}"
    chunks = split_markdown(text, "gf_kb/example.md")
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert any(c.heading == "A / Result" for c in chunks)
    assert any(c.heading == "B / Result" for c in chunks)


def test_content_version_changes_identity():
    a = split_markdown("# 结果\n" + "动量条件观察。" * 15, "a.md")[0]
    b = split_markdown("# 结果\n" + "反转条件观察。" * 15, "a.md")[0]
    assert a.chunk_id != b.chunk_id


def test_exact_offsets_and_bounded_chunks():
    text = "前言信息。" * 10 + "\n# A\n\n" + "条件与限制不能消失。" * 160
    chunks = split_markdown(text, "a.md", max_chars=150)
    assert chunks
    for c in chunks:
        assert c.text == text[c.char_start:c.char_end]
        assert len(c.text) <= 150
        assert c.document_sha256 == hashlib.sha256(text.encode()).hexdigest()


def write_doc(root, text=None, name='ht_kb/example.md'):
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    if not (root / "kb_corpus.json").exists():
        (root / "kb_corpus.json").write_text('{"dirs":[{"dir":"."}]}', encoding="utf-8")
    p.write_text(text or '# 流动性研究\n流动性换手特征与交易冲击。\n' * 5, encoding='utf-8')
    return p


def test_cache_reuses_and_refreshes_content_same_size_mtime(tmp_path):
    import os
    p = write_doc(tmp_path)
    first = get_index(str(tmp_path))
    assert get_index(str(tmp_path)) is first
    stat = p.stat()
    p.write_bytes(p.read_bytes().replace('流动'.encode(), '动量'.encode()))
    os.utime(p, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    second = get_index(str(tmp_path))
    assert second is not first
    assert second.corpus_version != first.corpus_version
    assert all(c.document_sha256 == hashlib.sha256(p.read_bytes()).hexdigest() for c in second.chunks)


def test_cache_refreshes_backfill_registry_and_deletion(tmp_path):
    p = write_doc(tmp_path)
    a = get_index(str(tmp_path))
    (tmp_path / 'kb_source_backfills.jsonl').write_text(json.dumps(dict(
        doc='ht_kb/example.md', publisher='fixture', source_tier='S3', url='https://example.org')),
        encoding='utf-8')
    b = get_index(str(tmp_path))
    assert a.corpus_version != b.corpus_version
    packet = build_evidence_packet('流动性', RankedFixture(b.chunks))
    assert packet['entries']
    assert not packet['entries'][0]['permissions']['formal_claim_support']
    (tmp_path / 'kb_corpus.json').write_text('{"dirs":[{"dir":"empty"}]}', encoding='utf-8')
    assert get_index(str(tmp_path)).chunks == []
    (tmp_path / 'kb_corpus.json').unlink()
    p.unlink()
    with pytest.raises(FileNotFoundError):
        get_index(str(tmp_path))


@pytest.mark.parametrize('control,value', [('kb_corpus.json','bad'),
    ('kb_source_backfills.jsonl','bad'), ('kb_corpus.json','{"dirs":null}')])
def test_corrupt_controls_fail_closed(tmp_path, control, value):
    write_doc(tmp_path)
    get_index(str(tmp_path))
    (tmp_path / control).write_text(value, encoding='utf-8')
    with pytest.raises(ValueError):
        get_index(str(tmp_path))


def test_corpus_missing_fail_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_index(str(tmp_path / 'absent'))


def test_registry_escape_rejected(tmp_path):
    write_doc(tmp_path / 'outside')
    inner = tmp_path / 'inner'
    inner.mkdir()
    (inner / 'kb_corpus.json').write_text('{"dirs":[{"dir":"../outside"}]}', encoding='utf-8')
    with pytest.raises(ValueError):
        get_index(str(inner))


def test_generation_never_reads_arbitrary_notes_or_self(tmp_path):
    write_doc(tmp_path)
    write_doc(tmp_path, name='final_holdout.md')
    write_doc(tmp_path, name='ht_kb/learning_confirm.md')
    (tmp_path / 'kb_source_backfills.jsonl').write_text(json.dumps(dict(
        doc='ht_kb/learning_confirm.md', publisher='fixture', source_tier='S3',
        url='https://example.org')), encoding='utf-8')
    index = get_index(str(tmp_path))
    assert {c.doc for c in index.chunks} == {'ht_kb/example.md'}


def test_parent_conditions_formula_and_exact_fragment_offsets():
    text = ('# 流动性研究\n区间：2020—2021；股票池：合成股票池；成本：合成成本。\n'
            '协议：fixture；代码版本：v1；数据版本：fixture。\n'
            '## 公式\n' + '背景介绍，不能代替研究结论。\n' * 40 +
            '公式：rank(ts_mean(volume, 20))\n限制：仅在合成区间观察，不代表市场证据。\n')
    chunks = split_markdown(text, 'ht_kb/liquidity.md')
    packet = build_evidence_packet('流动性公式', RankedFixture(chunks[1:]), per_chunk_chars=400)
    item = packet['entries'][0]
    assert '股票池' in item['excerpt']
    assert '限制' in item['excerpt']
    assert 'rank(ts_mean(volume, 20))' in item['excerpt']
    assert not item['scope_missing']
    for fragment in item['fragments']:
        assert text[fragment['char_start']:fragment['char_end']] == fragment['text']
    assert item['page_number'] is None


def test_budget_marks_omitted_conditions():
    text = '# 动量\n' + '区间限制：' + '不能省略的重要条件。' * 50 + '\n动量算子用于提出待检验方案。\n'
    packet = build_evidence_packet('动量', RankedFixture(split_markdown(text, 'a.md')), per_chunk_chars=80)
    item = packet['entries'][0]
    assert not item['conditions_complete']
    assert item['truncated']
    assert item['scope_status'] == '待补全'
    assert len(item['excerpt']) <= 80


def test_diversity_and_compatibility_wrapper():
    chunks = split_markdown('# 动量\n动量时间序列公式。\n' * 5, 'a.md')
    chunks += split_markdown('# 动量\n动量截面研究。\n', 'b.md')
    idx = RankedFixture(chunks)
    packet = build_evidence_packet('动量', idx)
    assert packet['retrieved_docs'] == list(dict.fromkeys(packet['retrieved_docs']))
    assert set(packet['retrieved_docs']) == {'a.md', 'b.md'}
    digest, docs = build_kb_digest('动量', index=idx)
    assert docs == packet['retrieved_docs']
    assert '数值/结论可引用' not in digest
    assert '探索' in digest


def test_empty_and_unknown_query():
    assert build_evidence_packet('unknown', TfidfIndex([]))['entries'] == []
    idx = TfidfIndex(split_markdown('# 动量\n动量观察。', 'a.md'))
    p = build_evidence_packet('zzqqxx', idx)
    assert p['entries'] == []
    assert render_packet(p) == '(知识库无相关条目)'


def test_fenced_hash_not_heading():
    chunks = split_markdown('# 公式\n```python\n# comment\nx = 1\n```\n', 'a.md')
    assert len(chunks) == 1
    assert chunks[0].heading == '公式'


def test_empty_heading_not_ranked_and_supplied_index_cannot_promote_self():
    chunks = split_markdown('# 空标题\n## 子节\n有效正文。', 'a.md')
    assert len(chunks) == 1
    assert chunks[0].heading == '空标题 / 子节'
    self_chunks = split_markdown('# 动量\n内部实验内容。', 'learning_confirm.md',
        backfill=dict(source_tier='S3', publisher='fixture', url='https://example.org'))
    assert build_evidence_packet('动量', RankedFixture(self_chunks))['entries'] == []


def agent_with_corpus(tmp_path, monkeypatch, web=None):
    from certalpha.llm_adapter import HypothesisAgent
    from certalpha import kb_indexer
    monkeypatch.setattr(kb_indexer, 'load_profile', lambda: {})
    # Isolate attribution/cache behavior from scores calibrated to the real corpus.
    monkeypatch.setattr(TfidfIndex, 'search', lambda self, q, top_k=4:
                        [(c, 3.0) for c in self.chunks[:top_k] if q in c.text])
    write_doc(tmp_path)
    agent = HypothesisAgent(None, notes_dir=str(tmp_path))
    monkeypatch.setattr(agent, '_fetch_web_evidence', lambda q: web or [])
    return agent


def test_agent_local_and_web_attribution_separate(tmp_path, monkeypatch):
    web = [dict(title='Web Paper', url='https://example.org/paper', abstract='流动性研究摘要')]
    agent = agent_with_corpus(tmp_path, monkeypatch, web)
    ctx = agent.build_context([], query='流动性')
    assert '数值/结论可引用' not in ctx
    assert agent.last_cited_docs == []
    assert set(agent.last_retrieved_docs) == {'ht_kb/example.md', 'Web Paper | https://example.org/paper'}
    payload = dict(expression='rank(close)', hypothesis='fixture', economic_rationale='待检验',
                   params={}, kb_docs=['ht_kb/example.md', 'https://example.org/paper'])
    spec = agent._spec_from_dict(payload, 1, '20261103')
    assert spec.source.kb_docs == ['ht_kb/example.md', 'Web Paper | https://example.org/paper']
    assert len(spec.params['rag_evidence']['local_evidence']) == 1
    assert spec.params['rag_evidence']['claim_validation'] == 'NOT_CHECKED'


def test_agent_actual_citation_not_autofilled_and_unknown_rejected(tmp_path, monkeypatch):
    agent = agent_with_corpus(tmp_path, monkeypatch)
    agent.build_context([], query='流动性')
    payload = dict(expression='rank(close)', hypothesis='fixture', economic_rationale='待检验', params={})
    spec = agent._spec_from_dict(payload, 1, '20261103')
    assert spec.source.kb_docs == []
    with pytest.raises(ValueError, match='not retrieved'):
        agent._spec_from_dict(dict(payload, kb_docs=['invented-paper']), 1, '20261103')


def test_same_agent_refresh_and_no_prior_citation_reuse(tmp_path, monkeypatch):
    agent = agent_with_corpus(tmp_path, monkeypatch)
    agent.build_context([], query='流动性')
    version = agent.last_rag_evidence['corpus_version']
    write_doc(tmp_path, '# 新版本\n低波动信息。\n' * 5)
    agent.build_context([], query='低波动')
    assert version != agent.last_rag_evidence['corpus_version']
    agent.build_context([], query='zzqqxx')
    assert agent.last_retrieved_docs == []
    assert agent.last_evidence_insufficient
    assert agent._citation_allowlist == {}


def test_strict_empty_blocks(tmp_path, monkeypatch):
    agent = agent_with_corpus(tmp_path, monkeypatch)
    agent.rag_strict = True
    with pytest.raises(RuntimeError, match='严格模式阻断'):
        agent.build_context([], query='zzqqxx')


def test_context_cache_is_bounded(tmp_path):
    from certalpha.rag_evidence import _CACHE
    for i in range(6):
        root = tmp_path / str(i)
        write_doc(root)
        get_index(str(root))
    assert len(_CACHE) <= 4


def test_unreadable_corpus_does_not_reuse_old_index(tmp_path, monkeypatch):
    from pathlib import Path
    p = write_doc(tmp_path)
    get_index(str(tmp_path))
    original = Path.read_bytes
    def fail(path):
        if path == p:
            raise PermissionError('fixture unreadable')
        return original(path)
    monkeypatch.setattr(Path, 'read_bytes', fail)
    with pytest.raises(PermissionError):
        get_index(str(tmp_path))


def test_fixed_fixture_context_and_production_threshold_are_reported_separately():
    from pathlib import Path
    from scripts.evaluate_rag_evidence import evaluate
    report = evaluate(Path(__file__).parent / 'fixtures/rag_evidence_v1.json')
    assert report['query_count'] == 50
    assert report['oracle_context_retention'] == 1
    assert report['oracle_legacy_prefix_retention'] == 0
    assert report['formal_permissions_granted'] == 0
    # Do not silently substitute unfiltered ranking for thresholded recall.
    assert 'recall_at_4' in report and 'unfiltered_rank_recall_at_4' in report
