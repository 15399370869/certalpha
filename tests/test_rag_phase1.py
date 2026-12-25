"""Regressions for incremental RAG, restricted snapshots and field lookups."""
from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3
from unittest.mock import MagicMock

import pytest

from certalpha import rag_lexical, rag_evidence, _paths
from certalpha.finance_rag_ptw import RestrictedIndexCache
from certalpha.kb_rag import TfidfIndex
from certalpha.rag_evidence import build_evidence_packet, get_index
from certalpha.rag_fusion import fused_candidates
from certalpha.rag_policy import RetrievalPolicy


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_lexical, "_CACHE", tmp_path / "cache")
    root = tmp_path / "literature"
    root.mkdir()
    (root / "kb_corpus.json").write_text('{"dirs":[{"dir":"."}]}', encoding="utf8")
    (root / "papermine_a.md").write_text(
        "# 研究甲\n股票池：沪深 300\nRankIC = −0.021\n公式：rank(close, 20)\n"
        "## 研究乙\n中证1000 的换手率较高。\n", encoding="utf8")
    (root / "papermine_b.md").write_text(
        "# 研究丙\n股票池：中证1000\nRankIC = 0.021\n低波动行业动量", encoding="utf8")
    return root


def test_sqlite_reopen_incremental_delete_and_revert(library):
    a = get_index(library)
    assert a.store.stats["rebuilt"] == 3
    original = a.store.bm25("动量", 10)
    assert len(original) == 1
    rag_evidence._CACHE.clear()
    b = get_index(library)
    assert b.store.stats == dict(reused=3, rebuilt=0, removed=0)
    assert b.store.bm25("动量", 10) == original
    source = library / "papermine_b.md"
    old = source.read_bytes()
    source.write_text("# 丙\n波动新样本", encoding="utf8")
    c = get_index(library)
    assert c.store.stats == dict(reused=2, rebuilt=1, removed=1)
    assert not c.store.bm25("动量", 10)
    assert not b.store.bm25("波动", 10)  # cannot mix versions
    assert c.rank_all("波动") == TfidfIndex(c.chunks).rank_all("波动")
    source.unlink()
    assert get_index(library).store.stats == dict(reused=2, rebuilt=0, removed=1)
    source.write_bytes(old)
    assert get_index(library).store.bm25("动量", 10) == original


def test_cache_checksum_and_readonly_fallback(library, monkeypatch):
    ix = get_index(library)
    with sqlite3.connect(ix.store.path) as db:
        db.execute("UPDATE vectors SET counts=x'1234' WHERE id=1")
    rag_evidence._CACHE.clear()
    assert get_index(library).store.stats["rebuilt"] == 1
    rag_evidence._CACHE.clear()
    monkeypatch.setattr(rag_lexical, "_CACHE", library / "kb_corpus.json")
    baseline = get_index(library)
    assert baseline.store is None and baseline.rank_all("动量") == ix.rank_all("动量")


def test_edit_one_section_refreshes_other_citation_without_retokenizing(library):
    before = get_index(library)
    old = before.store.bm25("换手率", 1)
    path = library / "papermine_a.md"
    path.write_bytes(path.read_bytes().replace(b"0.021", b"0.0367"))
    after = get_index(library)
    new = after.store.bm25("换手率", 1)
    assert old and new and old != new and new[0] in after.positions
    assert after.store.stats == dict(reused=2, rebuilt=1, removed=1)


def test_usage_scopes_and_revocation(library):
    def update(level):
        registry = dict(dirs=[dict(dir=".")], usage=dict(
            schema="rag-usage/v1", documents={"papermine_b.md": level}))
        (library / "kb_corpus.json").write_text(json.dumps(registry), encoding="utf8")
    update("model_excerpt")
    sent = get_index(library)
    local = get_index(library, purpose="local_index")
    assert sent.store.path != local.store.path
    assert sent.store.bm25("动量", 10)
    update("local_index")
    revoked = get_index(library)
    assert not revoked.chunks and not revoked.store.bm25("动量", 10)
    assert not build_evidence_packet("指标:RankIC", revoked)["entries"]


def test_structured_numeric_direction_offsets_and_scope(library):
    ix = get_index(library)
    def lookup(q, **kwargs):
        return build_evidence_packet(q, ix, fusion=True, **kwargs)["entries"]
    [hit] = lookup("股票池:沪深300 RankIC:-0.021")
    assert hit["retrieval_confidence"] == "exact_fields"
    assert not hit["permissions"]["formal_claim_support"]
    text = (library / hit["doc"]).read_bytes().decode("utf8")
    for fragment in hit["fragments"]:
        assert text[fragment["char_start"]:fragment["char_end"]] == fragment["text"]
    assert not lookup("股票池:沪深300 RankIC:0.021")
    assert not lookup("股票池:沪深300 指标:换手率")
    assert not lookup("股票池:中证1000 RankIC:-0.021")
    assert lookup('公式:"rank(close, 20)"')[0]["doc"] == hit["doc"]
    assert not lookup("指标:RankIC", as_of="2023-01-01")


def test_restricted_index_key_and_parallel_reads(library):
    ix = get_index(library)
    cache = RestrictedIndexCache()
    with ThreadPoolExecutor(max_workers=4) as pool:
        copies = list(pool.map(lambda _: cache.get("2023-01-01", ix.chunks), range(8)))
    assert all(x is copies[0] for x in copies)
    assert cache.get("2023-01-02", ix.chunks) is not copies[0]
    restricted = cache.get("2023-01-01", ix.chunks[:-1])
    assert restricted is not copies[0] and not restricted.rank_all("动量")
    assert restricted.store is None
    assert not build_evidence_packet("指标:RankIC", restricted, as_of="2022-01-01")["entries"]


def test_bm25_contributes_rank_without_replacing_lexical_score(library):
    ix = get_index(library)
    policy = RetrievalPolicy(floor=.01, include_weak=True)
    hits = fused_candidates(ix, "行业动量", policy=policy)
    assert hits and hits[0].bm25_rank == 1
    assert hits[0].raw_score == ix.rank_all("行业动量")[0][1]
    assert not ix.store.bm25('""" OR * () !', 0)


def test_chat_uses_fields_without_a_model_call(library, monkeypatch):
    from certalpha.research_chat import ChatSession
    monkeypatch.setattr(_paths, "NOTES_DIR", str(library))
    client = MagicMock()
    chat = ChatSession(client, bridge=MagicMock())
    reply = chat.send("查研报 股票池:沪深300 指标:RankIC")
    assert "−0.021" in reply and "papermine_b.md" not in reply
    client.chat.assert_not_called()
