"""Cross-encoder conflict audit is review-only and never mutates the packet."""
from __future__ import annotations

import copy

import pytest

from certalpha.rag_conflicts import (NLIUnavailable, WARNING, _canonical_label,
                                     audit_conflicts, render_conflict_report)


class FakeScorer:
    def __init__(self):
        self.calls = []

    def score_pairs(self, pairs):
        self.calls.append(list(pairs))
        out = []
        for premise, hypothesis in pairs:
            if (("为正" in premise and "为负" in hypothesis)
                    or ("为负" in premise and "为正" in hypothesis)
                    or ("失效" in premise and "有效" in hypothesis)
                    or ("有效" in premise and "失效" in hypothesis)):
                scores = {"ENTAILED": 0.02, "NEUTRAL": 0.03,
                          "CONTRADICTED": 0.95}
            else:
                scores = {"ENTAILED": 0.02, "NEUTRAL": 0.94,
                          "CONTRADICTED": 0.04}
            out.append({
                "label": max(scores, key=scores.get),
                "scores": scores,
                "model_id": "fake-nli",
                "model_revision": "rev-1",
                "model_fingerprint": "fake-nli@rev-1",
            })
        return out

    def metadata(self):
        return {"backend": "fake_cross_encoder", "model_id": "fake-nli",
                "model_revision": "rev-1",
                "model_fingerprint": "fake-nli@rev-1",
                "labels": ["ENTAILED", "NEUTRAL", "CONTRADICTED"]}


def _packet(*texts, docs=None):
    docs = docs or [f"doc{i}.md" for i in range(len(texts))]
    return {
        "schema": "rag-evidence/v1",
        "query": "动量因子失效",
        "corpus_version": "corpus-sha",
        "policy_version": "exploration-literature/v1",
        "entries": [{
            "evidence_id": f"KB{i + 1}",
            "chunk_id": f"chunk-{i}",
            "doc": doc,
            "heading": "结论",
            "score": 5.0 - i,
            "retrieval_confidence": "strong",
            "document_sha256": f"{i + 1:064x}",
            "page_number": None,
            "page_locator": "",
            "page_verified": False,
            "source_tier": "S4",
            "source_status": "LOCAL_UNVERIFIED_RESEARCH",
            "evidence_grade": "B",
            "scope_missing": ["interval"],
            "conditions_complete": True,
            "formulas_complete": True,
            "truncated": False,
            "fragments": [{"text": text, "char_start": 10 + i * 100}],
        } for i, (text, doc) in enumerate(zip(texts, docs))]
    }


def test_cross_doc_contradiction_is_flagged_but_not_filtered():
    packet = _packet(
        "结论：动量因子在样本外收益显著为正。",
        "结论：动量因子在样本外收益显著为负。")
    before = copy.deepcopy(packet)
    scorer = FakeScorer()
    report = audit_conflicts(packet, scorer, threshold=0.5)
    assert packet == before
    assert report["status"] == "CONTRADICTION_FOUND"
    assert report["contradiction_count"] == 1
    assert report["findings"][0]["label"] == "CONTRADICTED"
    finding = report["findings"][0]
    assert finding["retrieval_action"] == "NONE"
    assert finding["review_required"] is True
    assert report["permissions"]["corpus_mutation"] is False
    assert report["permissions"]["retrieval_rerank"] is False
    assert len(scorer.calls) == 2  # bidirectional by default


def test_same_document_pairs_are_skipped_unless_requested():
    packet = _packet(
        "结论：动量因子在样本外收益显著为正。",
        "结论：动量因子在样本外收益显著为负。",
        docs=["same.md", "same.md"])
    default = audit_conflicts(packet, FakeScorer())
    assert default["pair_count"] == 0
    enabled = audit_conflicts(packet, FakeScorer(), same_doc=True)
    assert enabled["pair_count"] == 1
    assert enabled["contradiction_count"] == 1


def test_threshold_and_pair_cap_are_explicit():
    packet = _packet(
        "结论：动量因子在样本外收益显著为正。",
        "结论：动量因子在样本外收益显著为负。",
        "结论：动量因子在样本外区间表现中性。")
    strict = audit_conflicts(packet, FakeScorer(), threshold=0.99,
                             max_pairs=2)
    assert strict["pair_count"] == 2
    assert strict["pairs_truncated"] is True
    assert strict["contradiction_count"] == 0


def test_pair_ids_are_stable_and_include_all_is_opt_in():
    packet = _packet(
        "结论：动量因子在样本外收益显著为正。",
        "结论：动量因子在样本外收益显著为负。")
    first = audit_conflicts(packet, FakeScorer())
    again = audit_conflicts(packet, FakeScorer())
    assert first["findings"][0]["pair_id"] == again["findings"][0]["pair_id"]
    assert first["scored_pairs"] is None
    full = audit_conflicts(packet, FakeScorer(), include_all=True)
    assert len(full["scored_pairs"]) == 1


def test_no_claims_returns_empty_report_without_calling_model():
    scorer = FakeScorer()
    report = audit_conflicts({"query": "empty", "entries": []}, scorer)
    assert report["claim_count"] == 0
    assert report["pair_count"] == 0
    assert report["status"] == "NO_CONTRADICTION"
    assert scorer.calls == []


def test_render_keeps_warning_and_review_only_language():
    packet = _packet(
        "结论：动量因子在样本外收益显著为正。",
        "结论：动量因子在样本外收益显著为负。")
    text = render_conflict_report(audit_conflicts(packet, FakeScorer()))
    assert WARNING in text
    assert "仅人工复核" in text
    assert "不自动删除" in text


def test_risk_caveat_is_reported_separately_from_direct_contradiction():
    packet = _packet(
        "风险提示：动量因子在样本外可能失效并出现回撤。",
        "结论：动量因子在样本外仍然有效且收益稳定。")
    report = audit_conflicts(packet, FakeScorer())
    assert report["contradiction_count"] == 0
    assert report["caveat_count"] == 1
    assert report["status"] == "NO_CONTRADICTION"
    assert report["findings"] == []
    caveat = report["conditional_caveats"][0]
    assert caveat["label"] == "CONDITIONAL_CAVEAT"
    assert caveat["nli_label"] == "CONTRADICTED"
    assert caveat["retrieval_action"] == "NONE"


def test_unsupported_label_is_rejected_not_guessed():
    assert _canonical_label("contradiction", model_name="m") == "CONTRADICTED"
    with pytest.raises(NLIUnavailable):
        _canonical_label("LABEL_0", model_name="m")
