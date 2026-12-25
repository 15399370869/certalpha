from __future__ import annotations

from pathlib import Path

import pytest

from certalpha.confirmation_runtime import (
    ConfirmationRuntimeError,
    strict_contract_issues,
    verify_contract_knowledge_model,
)


def _contract(claim_type: str) -> dict:
    return {
        "execution": {
            "mode": "confirm", "data_source": "x", "universe": "u",
            "start_date": "2020-01-01", "end_date": "2021-01-01",
            "profile": "confirmation_pit_strict",
            "runtime_protocol_sha256": "x",
        },
        "fingerprints": {"certificate_path": "cert.json", "data_root": "data"},
        "holdout_authorization": {"protocol": {}, "ledger_path": "ledger.jsonl"},
        "knowledge_model": {
            "claims": [{"claim_id": "KC1", "claim_type": claim_type,
                        "paper_id": "pdf:paper-1"}],
        },
        "knowledge_context": {
            "page_stores": {"pdf:paper-1": "paper.pages.json"},
            "nli_models": {},
            "human_review_ledger": "claim_reviews.jsonl",
            "human_review_ledger_head_sha256": "0" * 64,
        },
    }


def test_paper_claim_requires_method_spec_and_review_ledger():
    contract = _contract("PAPER_EXPLICIT")
    issues = strict_contract_issues(contract)
    assert "knowledge_context.claim_review_proofs" in issues
    assert "knowledge_context.method_specs" in issues
    assert "knowledge_context.method_spec_review_ledger" in issues


def test_method_spec_requirements_are_satisfied_only_with_paper_mapping():
    contract = _contract("PAPER_EXPLICIT")
    contract["knowledge_context"]["claim_review_proofs"] = {
        "KC1": {
            "claim_review_key": "d" * 64,
            "review_event_sha256": "e" * 64,
            "review_proof_sha256": "f" * 64,
        },
    }
    contract["knowledge_context"]["method_specs"] = {
        "pdf:paper-1": "paper.method_spec.json",
    }
    contract["knowledge_context"]["method_spec_review_ledger"] = "method_reviews.jsonl"
    contract["knowledge_context"]["method_spec_review_ledger_head_sha256"] = "a" * 64
    contract["knowledge_context"]["method_spec_review_proofs"] = {
        "pdf:paper-1": {
            "review_event_sha256": "b" * 64,
            "review_proof_sha256": "c" * 64,
        },
    }
    issues = strict_contract_issues(contract)
    assert not any("claim_review_proofs" in issue for issue in issues)
    assert not any("method_spec" in issue for issue in issues)


def test_claim_review_proof_requires_all_hashes():
    contract = _contract("PAPER_DERIVED")
    contract["knowledge_context"]["claim_review_proofs"] = {
        "KC1": {
            "claim_review_key": "d" * 64,
            "review_event_sha256": "e" * 64,
        },
    }
    issues = strict_contract_issues(contract)
    assert (
        "knowledge_context.claim_review_proofs[KC1].review_proof_sha256"
        in issues
    )


def test_ai_only_claim_does_not_require_fake_paper_method_spec():
    contract = _contract("AI_HYPOTHESIS")
    issues = strict_contract_issues(contract)
    assert not any("method_spec" in issue for issue in issues)


def test_confirmation_rechecks_each_frozen_claim_proof(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    paper_id = "pdf:" + "a" * 64
    claim_report = {
        "claim_id": "KC1", "claim_type": "PAPER_EXPLICIT", "ok": True,
        "claim_review_key": "1" * 64,
        "review_event_sha256": "2" * 64,
        "review_ledger_head_sha256": "3" * 64,
        "review_proof_sha256": "4" * 64,
    }
    method_report = {
        "ok": True,
        "review_event_sha256": "5" * 64,
        "review_proof_sha256": "6" * 64,
    }
    contract = {
        "expression": "rank(close)",
        "knowledge_model": {"claims": [{
            "claim_id": "KC1", "claim_type": "PAPER_EXPLICIT",
            "paper_id": paper_id, "pdf_sha256": "a" * 64,
            "financial_nli": {"model_output": {
                "model_id": "nli-v1", "model_sha256": "b" * 64,
            }},
        }]},
        "knowledge_context": {
            "page_stores": {paper_id: "paper.pages.json"},
            "nli_models": {"nli-v1": "nli.json"},
            "human_review_ledger": "claim_reviews.jsonl",
            "human_review_ledger_head_sha256": "3" * 64,
            "claim_review_proofs": {"KC1": {
                key: claim_report[key] for key in (
                    "claim_review_key", "review_event_sha256",
                    "review_proof_sha256")
            }},
            "method_specs": {paper_id: "paper.method_spec.json"},
            "method_spec_review_ledger": "method_reviews.jsonl",
            "method_spec_review_ledger_head_sha256": "7" * 64,
            "method_spec_review_proofs": {paper_id: {
                "review_event_sha256": "5" * 64,
                "review_proof_sha256": "6" * 64,
            }},
        },
    }
    monkeypatch.setattr(
        "certalpha.finance_nli.verify_model_artifact", lambda *a, **k: {})
    monkeypatch.setattr(
        "certalpha.finance_nli.verify_model_prediction", lambda *a, **k: {})
    monkeypatch.setattr(
        "certalpha.knowledge_model.read_claim_reviews",
        lambda _path: {"head_sha256": "3" * 64, "latest": {}})
    monkeypatch.setattr(
        "certalpha.knowledge_model.validate_knowledge_model",
        lambda *a, **k: {"ok": True, "claim_reports": [claim_report]})
    monkeypatch.setattr(
        "certalpha.paper_method_spec.read_method_spec_reviews",
        lambda _path: {"head_sha256": "7" * 64, "latest": {}})
    monkeypatch.setattr(
        "certalpha.paper_method_spec.read_paper_method_spec",
        lambda _path: {"paper_id": paper_id, "pdf_sha256": "a" * 64})
    monkeypatch.setattr(
        "certalpha.paper_method_spec.validate_paper_method_spec",
        lambda *a, **k: method_report)
    monkeypatch.setattr(
        "certalpha.method_alignment.build_method_alignment_report",
        lambda **_kwargs: {"trusted": True})

    result = verify_contract_knowledge_model(contract, tmp_path)
    assert result["human_review_ledger_head_sha256"] == "3" * 64
    contract["knowledge_context"]["claim_review_proofs"]["KC1"][
        "review_proof_sha256"] = "9" * 64
    with pytest.raises(ConfirmationRuntimeError, match="claim review proof mismatch"):
        verify_contract_knowledge_model(contract, tmp_path)
    contract["knowledge_context"]["claim_review_proofs"]["KC1"][
        "review_proof_sha256"] = "4" * 64
    contract["knowledge_context"]["method_spec_review_proofs"][paper_id][
        "review_proof_sha256"] = "9" * 64
    with pytest.raises(
            ConfirmationRuntimeError, match="method spec review proof mismatch"):
        verify_contract_knowledge_model(contract, tmp_path)
