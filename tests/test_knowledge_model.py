from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pytest

from certalpha.confirmation_runtime import (
    ConfirmationRuntimeError,
    verify_contract_knowledge_model,
)
from certalpha.finance_nli import NLI_LABELS
from certalpha.knowledge_model import (
    InteractiveClaimReviewAuthorization,
    append_claim_review,
    claim_review_challenge,
    claim_review_key,
    expression_node_inventory,
    read_claim_reviews,
    read_pdf_page_store,
    request_interactive_claim_review_authorization,
    validate_claim,
    validate_knowledge_model,
    write_pdf_page_store,
)


class _TTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def _authorize(monkeypatch: pytest.MonkeyPatch, claim: dict, *,
               reviewer: str, decision: str):
    nonce = "abcdef123456"
    monkeypatch.setenv(
        "CERTALPHA_CLAIM_REVIEW_KEY", "test-only-claim-review-key-" + "x" * 40)
    monkeypatch.setattr(
        "certalpha.knowledge_model.secrets.token_hex", lambda _n: nonce)
    phrase = claim_review_challenge(
        claim, reviewer=reviewer, decision=decision, nonce=nonce)
    return request_interactive_claim_review_authorization(
        claim, reviewer=reviewer, decision=decision,
        input_stream=_TTY(phrase + "\n"), output_stream=_TTY())


EXPR = "rank(close/delay(close,60)-1)"
PAGE_TEXT = "Introduction\nPrior returns predict future returns in our sample.\n"
QUOTE = "Prior returns predict future returns in our sample."
START = PAGE_TEXT.index(QUOTE)
PDF_SHA = "a" * 64


def _store():
    return {
        "schema": "certalpha-pdf-page-store-v1",
        "pdf_name": "paper.pdf", "pdf_sha256": PDF_SHA,
        "page_count": 1,
        "pages": [{"page_number": 1, "text": PAGE_TEXT,
                   "text_sha256": hashlib.sha256(
                       PAGE_TEXT.encode("utf-8")).hexdigest()}],
    }


def _paper_claim(status="PENDING"):
    claim = {
        "claim_id": "C_PAPER", "claim_text": "Past returns predict returns",
        "claim_type": "PAPER_EXPLICIT", "claim_role": "ECONOMIC_MECHANISM",
        "paper_id": "paper:1",
        "pdf_sha256": PDF_SHA, "page_number": 1, "section": "Introduction",
        "quote": QUOTE, "quote_offsets": [START, START + len(QUOTE)],
        "retrieval_score": 0.99, "entailment_label": "ENTAILED",
        "human_review_status": status,
    }
    scores = {label: 0.025 for label in NLI_LABELS}
    scores["ENTAILED"] = 0.9
    claim["financial_nli"] = {
        "schema": "certalpha-finance-nli-v1",
        "model_output": {
            "model_id": "finance-nli-test-v1", "model_sha256": "b" * 64,
            "label": "ENTAILED", "scores": scores,
            "premise_sha256": hashlib.sha256(QUOTE.encode("utf-8")).hexdigest(),
            "hypothesis_sha256": hashlib.sha256(
                claim["claim_text"].encode("utf-8")).hexdigest(),
        },
        "paper_scope": {
            "asset_class": "equity", "signal_scope": "cross_sectional",
            "prediction_target": "return", "temporal_scales": ["60d"],
            "method_family": "linear_formula", "objective": "none",
            "return_definition": "raw", "evidence_strength": "correlation",
            "direction": "positive", "required_components": [],
        },
        "implementation_spec": {
            "expression": EXPR, "asset_class": "equity",
            "signal_scope": "cross_sectional", "prediction_target": "return",
            "temporal_scales": ["60d"], "method_family": "linear_formula",
            "objective": "none", "return_definition": "raw",
            "evidence_strength": "correlation", "direction": "positive",
            "components": [], "adaptations": [],
            "training_performed": False, "training_loss": "none",
        },
    }
    return claim


def _nonpaper(cid, ctype, text):
    return {
        "claim_id": cid, "claim_text": text, "claim_type": ctype,
        "claim_role": "OTHER",
        "paper_id": "", "pdf_sha256": "", "page_number": None,
        "section": "", "quote": "", "quote_offsets": None,
        "retrieval_score": 0.0, "entailment_label": "NOT_APPLICABLE",
        "human_review_status": "PENDING",
    }


def _model(paper_claim):
    claims = [paper_claim,
              _nonpaper("C_SYS", "SYSTEM_ADAPTATION", "Use cross-sectional rank"),
              _nonpaper("C_AI", "AI_HYPOTHESIS", "Use a 60-day window")]
    mapping = {
        "operator:rank": ("SYSTEM_ADAPTATION", "C_SYS"),
        "operator:delay": ("PAPER_EXPLICIT", "C_PAPER"),
        "field:close": ("PAPER_EXPLICIT", "C_PAPER"),
        "literal:60": ("AI_HYPOTHESIS", "C_AI"),
        "literal:1": ("SYSTEM_ADAPTATION", "C_SYS"),
        "arithmetic:div": ("PAPER_EXPLICIT", "C_PAPER"),
        "arithmetic:sub": ("PAPER_EXPLICIT", "C_PAPER"),
    }
    attrs = []
    for node in expression_node_inventory(EXPR):
        ctype, cid = mapping[node["node_key"]]
        attrs.append({
            "node_key": node["node_key"], "node_text": node["node_text"],
            "claim_type": ctype, "claim_ids": [cid], "rationale": "test",
            "requires_revalidation": ctype in {
                "SYSTEM_ADAPTATION", "AI_HYPOTHESIS", "UNSUPPORTED"},
        })
    return {"schema": "certalpha-knowledge-provenance-v1",
            "claims": claims, "expression_attributions": attrs}


def test_ai_cannot_self_approve_paper_claim():
    claim = _paper_claim("HUMAN_APPROVED")
    report = validate_claim(claim, page_stores={"paper:1": _store()},
                            human_reviews={})
    assert not report["ok"]
    assert "human_review_approval_untrusted" in report["errors"]


def test_noninteractive_low_level_review_event_is_not_trusted(tmp_path: Path):
    claim = _paper_claim("HUMAN_APPROVED")
    ledger = tmp_path / "untrusted_reviews.jsonl"
    with pytest.raises(ValueError, match="interactive TTY authorization"):
        append_claim_review(ledger, claim, reviewer="background-process",
                            decision="HUMAN_APPROVED")
    assert not ledger.exists()


def test_boolean_interactive_flag_cannot_forge_approval(tmp_path: Path):
    claim = _paper_claim("HUMAN_APPROVED")
    ledger = tmp_path / "forged_reviews.jsonl"
    with pytest.raises(ValueError, match="not a security proof"):
        append_claim_review(
            ledger, claim, reviewer="background-process",
            decision="HUMAN_APPROVED", interactive_human=True)
    assert not ledger.exists()


def test_forged_claim_review_authorization_fails_closed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    claim = _paper_claim("PENDING")
    authorization = _authorize(
        monkeypatch, claim, reviewer="reviewer-1", decision="HUMAN_APPROVED")
    forged = InteractiveClaimReviewAuthorization(
        payload=authorization.payload, token="0" * 64)
    ledger = tmp_path / "forged_reviews.jsonl"
    with pytest.raises(ValueError, match="signature invalid"):
        append_claim_review(
            ledger, claim, reviewer="reviewer-1", decision="HUMAN_APPROVED",
            interactive_authorization=forged)
    assert not ledger.exists()

    claim["human_review_status"] = "HUMAN_APPROVED"
    fake_event = {
        "schema": "certalpha-claim-human-review-v2",
        "claim_id": claim["claim_id"],
        "claim_review_key": claim_review_key(claim),
        "pdf_sha256": claim["pdf_sha256"],
        "reviewer": "reviewer-1", "decision": "HUMAN_APPROVED",
        "authorization": "INTERACTIVE_HUMAN",
        "authorization_version": "TTY_CHALLENGE_HMAC_V1",
        "authorization_signature": "0" * 64,
    }
    report = validate_claim(
        claim, page_stores={"paper:1": _store()},
        human_reviews={claim_review_key(claim): fake_event})
    assert not report["ok"]
    assert "human_review_approval_untrusted" in report["errors"]


def test_claim_approval_requires_the_matching_external_key(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    claim = _paper_claim("PENDING")
    authorization = _authorize(
        monkeypatch, claim, reviewer="reviewer-1", decision="HUMAN_APPROVED")
    ledger = tmp_path / "reviews.jsonl"
    append_claim_review(
        ledger, claim, reviewer="reviewer-1", decision="HUMAN_APPROVED",
        interactive_authorization=authorization)
    claim["human_review_status"] = "HUMAN_APPROVED"
    monkeypatch.setenv(
        "CERTALPHA_CLAIM_REVIEW_KEY", "different-review-key-" + "z" * 40)
    state = read_claim_reviews(ledger)
    assert state["trusted_events"] == 0
    assert state["untrusted_interactive_events"] == 1
    report = validate_claim(
        claim, page_stores={"paper:1": _store()},
        human_reviews=state["latest"])
    assert not report["ok"]
    assert "human_review_approval_untrusted" in report["errors"]


def test_pending_review_has_distinct_gate_status():
    claim = _paper_claim("PENDING")
    report = validate_knowledge_model(
        _model(claim), expression=EXPR, page_stores={"paper:1": _store()},
        human_reviews={})
    assert not report["ok"]
    assert report["status"] == "human_review_required"


def test_corrupt_page_store_fails_closed_without_crashing(tmp_path: Path):
    broken = tmp_path / "paper.pages.json"
    broken.write_text("{not-json", encoding="utf-8")
    report = validate_claim(
        _paper_claim("PENDING"), page_stores={"paper:1": broken},
        human_reviews={})
    assert not report["ok"]
    assert any(error.startswith("page_store_invalid:")
               for error in report["errors"])


def test_self_consistent_but_forged_sidecar_is_rejected(tmp_path: Path):
    import pymupdf

    pdf = tmp_path / "paper.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Real paper sentence")
    doc.save(str(pdf))
    doc.close()
    sidecar = tmp_path / "paper.pages.json"
    payload = write_pdf_page_store(pdf, sidecar)
    payload["pages"][0]["text"] = "Invented sentence"
    payload["pages"][0]["text_sha256"] = hashlib.sha256(
        b"Invented sentence").hexdigest()
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="re-extracted page 1 text mismatch"):
        read_pdf_page_store(sidecar)


def test_confirmation_runtime_requires_complete_node_provenance(tmp_path: Path):
    claim = _nonpaper("C_AI_ONLY", "AI_HYPOTHESIS", "test candidate")
    attrs = [{
        "node_key": node["node_key"], "node_text": node["node_text"],
        "claim_type": "AI_HYPOTHESIS", "claim_ids": ["C_AI_ONLY"],
        "rationale": "must be confirmed empirically", "requires_revalidation": True,
    } for node in expression_node_inventory(EXPR)]
    contract = {
        "expression": EXPR,
        "knowledge_model": {
            "schema": "certalpha-knowledge-provenance-v1",
            "claims": [claim], "expression_attributions": attrs,
        },
        "knowledge_context": {
            "page_stores": {}, "nli_models": {},
            "human_review_ledger": "reviews.jsonl",
            "human_review_ledger_head_sha256": "0" * 64,
        },
    }
    report = verify_contract_knowledge_model(contract, tmp_path)
    assert report["report"]["ok"]
    contract["knowledge_model"]["expression_attributions"].pop()
    with pytest.raises(ConfirmationRuntimeError, match="知识来源合同未通过"):
        verify_contract_knowledge_model(contract, tmp_path)


def test_exact_page_slice_and_real_review_pass(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    claim = _paper_claim("PENDING")
    ledger = tmp_path / "reviews.jsonl"
    authorization = _authorize(
        monkeypatch, claim, reviewer="reviewer-1", decision="HUMAN_APPROVED")
    append_claim_review(ledger, claim, reviewer="reviewer-1",
                        decision="HUMAN_APPROVED", note="checked page and context",
                        interactive_authorization=authorization)
    with pytest.raises(ValueError, match="already consumed"):
        append_claim_review(
            ledger, claim, reviewer="reviewer-1", decision="HUMAN_APPROVED",
            interactive_authorization=authorization)
    claim["human_review_status"] = "HUMAN_APPROVED"
    state = read_claim_reviews(ledger)
    assert state["latest"][claim_review_key(claim)]["decision"] == "HUMAN_APPROVED"
    report = validate_knowledge_model(
        _model(claim), expression=EXPR, page_stores={"paper:1": _store()},
        human_reviews=state["latest"])
    assert report["ok"], report["errors"]
    assert report["status"] == "verified"
    assert not report["missing_expression_nodes"]
    claim_report = report["claim_reports"][0]
    assert claim_report["human_approval_trusted"] is True
    assert claim_report["claim_review_key"] == claim_review_key(claim)
    assert len(claim_report["review_event_sha256"]) == 64
    assert claim_report["review_ledger_head_sha256"] == state["head_sha256"]
    assert len(claim_report["review_proof_sha256"]) == 64


def test_wrong_quote_offset_is_rejected(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    claim = _paper_claim("PENDING")
    claim["quote_offsets"] = [START + 1, START + 1 + len(QUOTE)]
    ledger = tmp_path / "reviews.jsonl"
    authorization = _authorize(
        monkeypatch, claim, reviewer="reviewer-1", decision="HUMAN_APPROVED")
    append_claim_review(ledger, claim, reviewer="reviewer-1",
                        decision="HUMAN_APPROVED",
                        interactive_authorization=authorization)
    claim["human_review_status"] = "HUMAN_APPROVED"
    report = validate_claim(
        claim, page_stores={"paper:1": _store()},
        human_reviews=read_claim_reviews(ledger)["latest"])
    assert not report["ok"]
    assert "quote_not_exact_page_slice" in report["errors"]


def test_every_material_expression_node_requires_attribution(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    claim = _paper_claim("PENDING")
    ledger = tmp_path / "reviews.jsonl"
    authorization = _authorize(
        monkeypatch, claim, reviewer="reviewer-1", decision="HUMAN_APPROVED")
    append_claim_review(ledger, claim, reviewer="reviewer-1",
                        decision="HUMAN_APPROVED",
                        interactive_authorization=authorization)
    claim["human_review_status"] = "HUMAN_APPROVED"
    model = _model(claim)
    model["expression_attributions"] = model["expression_attributions"][:-1]
    report = validate_knowledge_model(
        model, expression=EXPR, page_stores={"paper:1": _store()},
        human_reviews=read_claim_reviews(ledger)["latest"])
    assert not report["ok"]
    assert report["missing_expression_nodes"]


def test_system_adaptation_cannot_carry_fake_paper_quote():
    claim = _nonpaper("C_SYS", "SYSTEM_ADAPTATION", "rank for A shares")
    claim.update(paper_id="paper:1", pdf_sha256=PDF_SHA, page_number=1,
                 section="Intro", quote=QUOTE,
                 quote_offsets=[START, START + len(QUOTE)])
    report = validate_claim(claim, page_stores={"paper:1": _store()})
    assert not report["ok"]
    assert "nonpaper_claim_must_have_empty_source_fields" in report["errors"]


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([str(Path(__file__).resolve()), "-q"]))
