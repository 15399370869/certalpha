from __future__ import annotations

from certalpha.evidence_grading import (
    INDEPENDENT_REQUIREMENTS, grade_factor_evidence,
)


def _claim(label: str = "ENTAILED", role: str = "ECONOMIC_MECHANISM") -> dict:
    return {
        "claim_id": "c1", "claim_type": "PAPER_EXPLICIT",
        "claim_role": role,
        "entailment_label": label, "human_review_status": "HUMAN_APPROVED",
        "financial_nli": {"adjudication": {"final_label": label}},
    }


def _factor(label: str = "ENTAILED", **extra) -> dict:
    row = {
        "economic_rationale": "paper mechanism",
        "knowledge_model": {"claims": [_claim(label)]},
        **extra,
    }
    return row


def _approved_spec() -> dict:
    return {"ok": True, "human_review_status": "HUMAN_APPROVED",
            "human_approval_trusted": True}


def _knowledge_report(label: str = "ENTAILED", *,
                      role: str = "ECONOMIC_MECHANISM") -> dict:
    return {"ok": True, "claim_reports": [{
        "ok": True, "claim_id": "c1", "claim_type": "PAPER_EXPLICIT",
        "claim_role": role,
        "human_review_status": "HUMAN_APPROVED", "quote_verified": True,
        "financial_nli": {"final_label": label},
    }]}


def _alignment(coverage: str = "BASIC", **extra) -> dict:
    row = {"schema": "certalpha-method-alignment-v1", "trusted": True,
           "ok": True, "coverage": coverage, "task_drift": False,
           "contradiction": False, "errors": []}
    row.update(extra)
    return row


def test_levels_zero_one_two_are_not_upgraded_by_prose():
    assert grade_factor_evidence({})["evidence_code"] == "E0"
    assert grade_factor_evidence({"economic_rationale": "AI says so"})["evidence_code"] == "E1"
    assert grade_factor_evidence({"kb_docs": ["topic.md"]})["evidence_code"] == "E0"


def test_verified_paper_binding_is_required_for_e2():
    factor = _factor()
    grade = grade_factor_evidence(
        factor, knowledge_report=_knowledge_report(role="DATA_SCOPE"))
    assert grade["evidence_code"] == "E2"
    assert grade["basis"]["verified_paper_bindings"] == 1


def test_ai_hypothesis_with_arbitrary_kb_docs_cannot_impersonate_literature():
    factor = {
        "economic_rationale": "AI generated explanation",
        "kb_docs": ["famous-paper.pdf", "made-up-source.md"],
        "knowledge_model": {"claims": [{
            "claim_id": "client-claim", "claim_type": "PAPER_EXPLICIT",
        }]},
    }
    grade = grade_factor_evidence(factor)
    assert grade["implementation_type"] == "AI 自主假设"
    assert grade["evidence_code"] == "E1"
    assert grade["basis"]["verified_paper_bindings"] == 0


def test_failed_or_incomplete_report_cannot_unlock_e2():
    report = _knowledge_report(role="DATA_SCOPE")
    report["ok"] = False
    grade = grade_factor_evidence(_factor(), knowledge_report=report)
    assert grade["evidence_code"] == "E1"
    report = _knowledge_report(role="DATA_SCOPE")
    report["claim_reports"][0]["quote_verified"] = False
    grade = grade_factor_evidence(_factor(), knowledge_report=report)
    assert grade["evidence_code"] == "E1"


def test_exact_reviewed_mechanism_reaches_e3_only():
    grade = grade_factor_evidence(_factor(), knowledge_report=_knowledge_report())
    assert grade["implementation_type"] == "论文启发代理"
    assert grade["evidence_code"] == "E3"


def test_non_mechanism_paper_claim_does_not_reach_e3():
    grade = grade_factor_evidence(
        _factor(), knowledge_report=_knowledge_report(role="DATA_SCOPE"))
    assert grade["evidence_code"] == "E2"


def test_approved_method_alignment_reaches_e4():
    grade = grade_factor_evidence(
        _factor(), knowledge_report=_knowledge_report(),
        method_spec_reports=[_approved_spec()],
        method_alignment_report=_alignment())
    assert grade["implementation_type"] == "近似复现"
    assert grade["evidence_code"] == "E4"


def test_task_drift_hard_caps_below_e4():
    grade = grade_factor_evidence(
        _factor(), knowledge_report=_knowledge_report("TASK_DRIFT"),
        method_spec_reports=[_approved_spec()],
        method_alignment_report=_alignment(
            "FULL", ok=False, task_drift=True,
            errors=["deterministic_task_drift"]))
    assert grade["evidence_code"] not in ("E4", "E5")
    assert grade["implementation_type"] == "论文启发代理"
    assert any("TASK_DRIFT" in x for x in grade["grade_cap_reasons"])


def test_e5_requires_strict_reproduction_and_independent_sealed_validation():
    factor = _factor()
    kwargs = dict(knowledge_report=_knowledge_report(),
                  method_spec_reports=[_approved_spec()],
                  method_alignment_report=_alignment("FULL"))
    no_independent = grade_factor_evidence(
        factor, **kwargs)
    assert no_independent["implementation_type"] == "严格复现"
    assert no_independent["evidence_code"] == "E4"
    complete = grade_factor_evidence(
        factor, **kwargs,
        independent_validation={key: True for key in INDEPENDENT_REQUIREMENTS})
    assert complete["evidence_code"] == "E5"


def test_contract_self_report_cannot_upgrade_or_crash():
    factor = _factor(method_coverage="FULL", adaptation_node_count="unknown",
                     ai_hypothesis_node_count=0)
    grade = grade_factor_evidence(
        factor, knowledge_report=_knowledge_report(),
        method_spec_reports=[_approved_spec()])
    assert grade["evidence_code"] == "E3"
    assert grade["basis"]["method_coverage"] == "NOT_ASSESSED"


def test_client_self_asserted_grade_is_ignored():
    grade = grade_factor_evidence({"evidence_grade": {"evidence_code": "E5"}})
    assert grade["evidence_code"] == "E0"


def test_factor_json_cannot_smuggle_trusted_reports_or_independent_certificate():
    factor = {
        "kb_docs": ["paper.pdf"],
        "knowledge_report": _knowledge_report(),
        "method_spec_reports": [_approved_spec()],
        "method_alignment_report": _alignment("FULL"),
        "independent_validation": {
            key: True for key in INDEPENDENT_REQUIREMENTS
        },
        "evidence_grade": {"evidence_code": "E5"},
    }
    grade = grade_factor_evidence(factor)
    assert grade["implementation_type"] == "AI 自主假设"
    assert grade["evidence_code"] == "E0"


def test_one_missing_independent_requirement_prevents_e5():
    factor = _factor()
    certificate = {key: True for key in INDEPENDENT_REQUIREMENTS}
    certificate["selection_audit_passed"] = False
    grade = grade_factor_evidence(
        factor, knowledge_report=_knowledge_report(),
        method_spec_reports=[_approved_spec()],
        method_alignment_report=_alignment("FULL"),
        independent_validation=certificate)
    assert grade["implementation_type"] == "严格复现"
    assert grade["evidence_code"] == "E4"


def test_unverified_self_asserted_paper_claim_cannot_reach_e3():
    grade = grade_factor_evidence(_factor())
    assert grade["evidence_code"] == "E1"
    assert grade["implementation_type"] == "AI 自主假设"
