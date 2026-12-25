"""Candidate claims are verbatim, offset-anchored and never validated."""
from certalpha.rag_claims import WARNING, build_claim_table, render_claim_table


def _packet(page=3):
    return {
        "schema": "rag-evidence/v1",
        "query": "动量因子失效",
        "corpus_version": "corpus-sha",
        "policy_version": "exploration-literature/v1",
        "entries": [{
            "evidence_id": "KB1",
            "chunk_id": "chunk-1",
            "doc": "ht_kb/a.md",
            "heading": "动量 / 结论",
            "score": 4.2,
            "retrieval_confidence": "strong",
            "document_sha256": "a" * 64,
            "page_number": page,
            "page_locator": "pdf_sidecar_text_match:80" if page else "",
            "page_verified": False,
            "source_tier": "S4",
            "source_status": "LOCAL_UNVERIFIED_RESEARCH",
            "evidence_grade": "B",
            "scope_missing": ["interval"],
            "conditions_complete": True,
            "formulas_complete": True,
            "truncated": False,
            "fragments": [{
                "text": "结论: 动量因子在样本区间内出现反转。\n风险: 未考虑交易成本与停牌冲击。",
                "char_start": 50,
            }],
        }],
    }


def test_claims_preserve_offsets_and_role():
    table = build_claim_table(_packet())
    assert table["schema"] == "rag-claim-table/v1"
    assert table["claim_count"] == 2
    first, second = table["claims"]
    assert first["quote_offsets"][0] == 50
    assert first["quote"] == "结论: 动量因子在样本区间内出现反转。"
    assert first["claim_role"] in {"DATA_SCOPE", "EMPIRICAL_RESULT"}
    assert second["claim_role"] == "FAILURE_CONDITION"
    assert "停牌" in second["quote"]
    assert first["page_number"] == 3
    assert first["page_verified"] is False
    assert first["retrieval_score"] == 1.0
    assert first["raw_retrieval_score"] == 4.2


def test_claims_are_not_validated_or_formal_support():
    claim = build_claim_table(_packet())[ "claims"][0]
    assert claim["claim_validation"] == "NOT_CHECKED"
    assert claim["entailment_label"] == "NOT_CHECKED"
    assert claim["human_review_status"] == "PENDING"
    assert claim["knowledge_claim_ready"] is False
    assert claim["permissions"]["formal_claim_support"] is False
    assert claim["pdf_sha256"] == ""
    assert claim["document_sha256"] == "a" * 64


def test_metadata_and_short_fragments_are_not_claims():
    packet = _packet()
    packet["entries"][0]["fragments"].append({
        "text": "**发布日期**: 2017-11-23 ｜ **作者**: 林晓明\nTensorFlow实现;\n"
                "**PDF**: `paper.pdf`（28页）\n[摘要级] 这是一条摘要级转述不能作为直接证据。\n"
                "★ 教程级完整推导但属于笔记脚手架。",
        "char_start": 200,
    })
    table = build_claim_table(packet)
    texts = [c["claim_text"] for c in table["claims"]]
    assert not any("发布日期" in text for text in texts)
    assert not any(text.startswith("TensorFlow实现") for text in texts)
    assert not any("摘要级" in text for text in texts)
    assert not any(text.startswith("★") for text in texts)


def test_per_document_quota_prevents_one_doc_domination():
    packet = _packet()
    packet["entries"][0]["fragments"] = [
        {"text": f"结论: 第{i}个足够长的候选主张用于测试配额限制。",
         "char_start": 300 + i * 40} for i in range(12)
    ]
    table = build_claim_table(packet, max_claims=50, max_per_doc=3)
    assert table["claim_count"] == 3


def test_missing_page_is_reported_not_guessed():
    claim = build_claim_table(_packet(page=None))["claims"][0]
    assert claim["page_number"] is None
    assert "page_number_missing" in claim["blocking_reasons"]


def test_claim_ids_are_stable_and_text_sensitive():
    first = build_claim_table(_packet())["claims"][0]
    again = build_claim_table(_packet())["claims"][0]
    assert first["claim_id"] == again["claim_id"]
    packet = _packet()
    packet["entries"][0]["fragments"][0]["text"] = "结论: 另一个版本的主张在样本外失效。"
    changed = build_claim_table(packet)["claims"][0]
    assert changed["claim_id"] != first["claim_id"]


def test_duplicate_sentences_are_collapsed_and_limited():
    packet = _packet()
    packet["entries"][0]["fragments"].append({
        "text": "结论: 动量因子在样本区间内出现反转。", "char_start": 100})
    table = build_claim_table(packet, max_claims=1)
    assert table["claim_count"] == 1
    assert table["truncated"] is True


def test_render_keeps_warning_visible():
    text = render_claim_table(build_claim_table(_packet()))
    assert WARNING in text
    assert "NOT_CHECKED" in text
    assert "ht_kb/a.md" in text
