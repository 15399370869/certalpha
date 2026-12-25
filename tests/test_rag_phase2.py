"""Offline discovery must not widen PIT, usage, formal claims or feedback permissions."""
from unittest.mock import MagicMock
import json

import pytest

from certalpha import _paths, rag_lexical
from certalpha.llm_adapter import HypothesisAgent
from certalpha.rag_discovery import caution_sentence, concepts, source_family
from certalpha.rag_evidence import build_evidence_packet, get_index
from certalpha.rag_fields import formula_key
from certalpha.research_chat import ChatSession
from certalpha.research_feedback import ResearchFeedback, render_feedback


@pytest.fixture
def notes(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_lexical, "_CACHE", tmp_path / "cache")
    root = tmp_path / "notes"
    root.mkdir()
    (root / "kb_corpus.json").write_text('{"dirs":[{"dir":"."}]}', encoding="utf8")
    (root / "papermine_a.md").write_text(
        "# Volume contraction\nVolume contraction fails to predict returns.\n", encoding="utf8")
    (root / "papermine_b.md").write_text(
        "# 价格研究\n公式：(close-delay(close,20))/delay(close,20)\n", encoding="utf8")
    return root


def leads(ix, q, **kwargs):
    return build_evidence_packet(q, ix, fusion=True, discovery=True, include_weak=True,
                                 **kwargs)["entries"]


def test_semantic_only_stays_exploratory(notes):
    ix = get_index(notes)
    assert not build_evidence_packet("量能萎缩", ix, discovery=True)["entries"]
    assert not leads(ix, "量能萎缩", as_of="2020-02-01")
    assert "concept_index" not in vars(ix)
    [entry] = leads(ix, "量能萎缩")
    assert entry["score_kind"] == "concept" and entry["retrieval_confidence"] == "weak"
    assert not entry["permissions"]["formal_claim_support"]
    assert "fails to predict" in entry["caution_excerpt"]
    raw = (notes / entry["doc"]).read_bytes().decode("utf-8")
    for line in entry["fragments"]:
        assert raw[line["char_start"]:line["char_end"]] == line["text"]
    assert not leads(ix, "无关事件与天气预报")


def test_no_cross_sentence_inference_or_silent_family_merging():
    wanted = concepts("low volatility")
    assert not caution_sentence("低波动。动量失效。", wanted)
    assert not caution_sentence("风险提示：低波动可能失效。", wanted)
    assert caution_sentence("样本外低波动不显著。", wanted) == "样本外低波动不显著"
    assert concepts("非流动性").isdisjoint(concepts("流动性"))
    assert source_family("ht_kb/ht09.md") == source_family("ht_digests/ht09_digest.txt")
    assert source_family("ht_kb/ht09.md") != source_family("gf_kb/gf09.md")


def test_split_terms_and_negative_cues(notes):
    (notes / "papermine_c.md").write_text(
        "# 反转因子再优化，识别拐点\n拐点识别用于反转信号。", encoding="utf8")
    hits = leads(get_index(notes), "拐点反转")
    assert hits[0]["doc"] == "papermine_c.md"
    assert not caution_sentence("- **风险提示** 反转因子可能失效", concepts("反转"))


def test_single_technical_term_needs_the_specific_concept(notes):
    (notes / "papermine_c.md").write_text(
        "# Neural Network\nNeural network and neural network model", encoding="utf8")
    (notes / "papermine_d.md").write_text(
        "# 循环神经网络\n使用循环神经网络提取特征。", encoding="utf8")
    [match] = leads(get_index(notes), "recurrent neural network")
    assert match["doc"] == "papermine_d.md"


def test_discovery_does_not_use_revoked_index(notes):
    assert leads(get_index(notes), "量能萎缩")
    registry = dict(dirs=[dict(dir=".")], usage=dict(
        schema="rag-usage/v1", documents={"papermine_a.md": "local_index"}))
    (notes / "kb_corpus.json").write_text(json.dumps(registry), encoding="utf8")
    assert not leads(get_index(notes), "量能萎缩")


def test_one_slot_per_report_and_risk_in_top_two(notes):
    (notes / "kb_corpus.json").write_text(json.dumps({"dirs":[{"dir":"ht_kb"},
        {"dir":"ht_digests"}, {"dir":"gf_kb"}]}), encoding="utf8")
    for doc, body in [
        ("ht_kb/ht09.md", "缩量反转与量能萎缩"),
        ("ht_digests/ht09_digest.txt", "量能萎缩伴随缩量反转"),
        ("ht_kb/ht12.md", "量能萎缩与市场冲击"),
        ("gf_kb/gf04.md", "缩量在样本外失效。")]:
        target = notes / doc
        target.parent.mkdir(exist_ok=True)
        target.write_text(body, encoding="utf8")
    results = leads(get_index(notes), "量能萎缩")
    assert any(r["caution_excerpt"] for r in results[:2])
    assert len(results) == len({source_family(r["doc"]) for r in results}) == 3


def test_formula_structure_is_opt_in(notes):
    ix = get_index(notes)
    target = '"close / delay(close,20) - 1"'
    assert not leads(ix, "公式:" + target)
    [hit] = leads(ix, "等价公式:" + target)
    assert "(close-delay(close,20))" in hit["excerpt"]
    assert hit["retrieval_confidence"] == "exact_fields"
    assert not leads(ix, "等价公式:" + target.replace("20", "21"))
    assert not leads(ix, "等价公式:" + target.replace("- 1", "+ 1"))
    assert formula_key("a*b+c") == formula_key("c+b*a")
    assert formula_key("(x-y)/z") != formula_key("x/z-1")
    assert formula_key("f(close,window=10)") is None
    assert formula_key("close/1e500") is None
    assert formula_key("__import__('sys').exit()") is None
    assert formula_key("x+" * 300 + "x") is None


def test_chat_and_generation_use_local_leads(notes, monkeypatch):
    monkeypatch.setattr(_paths, "NOTES_DIR", str(notes))
    client = MagicMock()
    chat = ChatSession(client, verbose=False)
    reply = chat.send("查研报 量能萎缩")
    assert "[KB1]" in reply and "弱线索" in reply and "fails to predict" in reply
    assert "非零分母" in chat.send('查研报 等价公式:"close / delay(close,20) - 1"')
    client.chat.assert_not_called()
    agent = HypothesisAgent(client=client, notes_dir=str(notes))
    monkeypatch.setattr(agent, "_fetch_web_evidence", lambda q: [])
    monkeypatch.setattr("certalpha.kb_indexer.load_profile", lambda: None)
    ctx = agent.build_context([], query="量能萎缩")
    assert "fails to predict" in ctx and "可能被否定" in ctx
    assert agent.last_retrieved_docs == ["papermine_a.md"]
    assert agent.last_rag_evidence["discovery_version"]
    agent.rag_discovery = False
    assert "fails to predict" not in agent.build_context([], query="量能萎缩")


def test_recall_old_permitted_failure_preserves_pool_checks():
    day = "2020-01-02"
    scope = dict(data_source="fixture", data_start=day, data_end=day, metric_start=day,
                 metric_end=day, universe="fixture", protocol_name="protocol", protocol_version="1",
                 protocol_hash="x"*64, code_version="fixture", data_version="fixture", phase="exploration",
                 exploration_cutoff=day, label_available=day, feedback_allowed=True, holdout_touched=False)
    pool = "a"*64
    def previous(name, fingerprint=pool, partition="exploration"):
        return ResearchFeedback(name, scope=scope, partition=partition, baseline_pool_hash=fingerprint,
                                evidence_ids=["d"*64], research_hypothesis="volume contraction",
                                failure_category="statistical_insufficient")
    recent = [ResearchFeedback(str(i), partition="implementation") for i in range(8)]
    records = [previous("older"), previous("different", "b"*64),
               previous("sealed", partition="holdout")] + recent
    def ids(key):
        return [row["candidate_id"] for row in json.loads(
            render_feedback(records, query="量能萎缩", pool_hash=key))]
    assert ids(pool) == ["older"] + [str(i) for i in range(1,8)]
    assert ids("") == [str(i) for i in range(8)]
    recent[0].baseline_pool_hash = "c"*64
    assert ids(pool)[0] == "0"
