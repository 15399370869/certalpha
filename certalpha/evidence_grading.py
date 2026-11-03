"""Deterministic implementation type and E0-E5 evidence grading.

LLM prose is input evidence at most; it never directly chooses its own grade.
The grade is computed from source binding, human review, method alignment,
task-drift adjudication and independently sealed validation evidence.
"""
from __future__ import annotations

from typing import Any, Mapping

IMPLEMENTATION_TYPES = (
    "严格复现", "近似复现", "论文启发代理", "AI 自主假设",
)
EVIDENCE_LEVELS = {
    0: "E0 无依据",
    1: "E1 AI 解释",
    2: "E2 主题相关文献",
    3: "E3 机制得到原文支持",
    4: "E4 方法与论文基本一致",
    5: "E5 完整复现并独立验证",
}
ADVERSE_LABELS = frozenset({"CONTRADICTED", "UNSUPPORTED", "TASK_DRIFT"})
INDEPENDENT_REQUIREMENTS = (
    "trusted", "sealed", "passed", "independent_worker",
    "replay_from_raw", "separate_implementation", "certificate_verified",
    "selection_audit_passed", "evaluated", "seal_sha_verified",
    "grade_inside_seal",
)


def _paper_claims(model: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [c for c in model.get("claims", [])
            if isinstance(c, Mapping)
            and c.get("claim_type") in ("PAPER_EXPLICIT", "PAPER_DERIVED")]


def _nli_labels(claims: list[Mapping[str, Any]]) -> list[str]:
    labels = []
    for claim in claims:
        label = str(claim.get("entailment_label") or "NOT_CHECKED")
        adjudicated = ((claim.get("financial_nli") or {}).get("adjudication") or {})
        labels.append(str(adjudicated.get("final_label") or label))
    return labels


def _approved_method_specs(method_specs: list[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [s for s in method_specs
            if s.get("ok") is True
            and s.get("human_review_status") == "HUMAN_APPROVED"
            and s.get("human_approval_trusted") is True]


def _trusted_claim_reports(knowledge_report: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    if not isinstance(knowledge_report, Mapping):
        return []
    return [row for row in knowledge_report.get("claim_reports", [])
            if isinstance(row, Mapping)]


def _verified_paper_claim_reports(
        knowledge_report: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    """Return only paper bindings proven by the deterministic verifier.

    ``kb_docs`` and the claim objects embedded in a factor are user/LLM input.
    They are useful hints, but they are not evidence.  E2 therefore requires a
    successful knowledge-model verification report whose claim has an exact
    PDF page slice and a trusted human approval.  The report is supplied by
    the confirmation runtime after re-reading the frozen contract; callers
    must never copy it from request JSON.
    """
    if not isinstance(knowledge_report, Mapping) \
            or knowledge_report.get("ok") is not True:
        return []
    return [
        row for row in _trusted_claim_reports(knowledge_report)
        if row.get("ok") is True
        and row.get("claim_type") in ("PAPER_EXPLICIT", "PAPER_DERIVED")
        and row.get("quote_verified") is True
        and row.get("human_review_status") == "HUMAN_APPROVED"
    ]


def grade_factor_evidence(factor: Mapping[str, Any], *,
                          knowledge_report: Mapping[str, Any] | None = None,
                          method_spec_reports: list[Mapping[str, Any]] | None = None,
                          method_alignment_report: Mapping[str, Any] | None = None,
                          independent_validation: Mapping[str, Any] | None = None) -> dict:
    """Return a transparent, bounded grade for one factor.

    `independent_validation` must come from the trusted runtime, not from the
    factor JSON.  This function intentionally ignores self-asserted E grades.
    """
    model = factor.get("knowledge_model")
    if not isinstance(model, Mapping):
        model = {}
    claims = _paper_claims(model)
    claim_reports = _trusted_claim_reports(knowledge_report)
    labels = [str((row.get("financial_nli") or {}).get("final_label") or "")
              for row in claim_reports]
    labels = [label for label in labels if label]
    docs = factor.get("kb_docs") or factor.get("kbDocs") or []
    if not isinstance(docs, list):
        docs = []
    rationale = str(factor.get("economic_rationale") or factor.get("hypothesis") or "").strip()
    has_ai_explanation = bool(rationale or model.get("claims"))
    knowledge_ok = (knowledge_report or {}).get("ok") is True
    verified_paper_reports = _verified_paper_claim_reports(knowledge_report)
    # Factor-side document names and claim JSON are untrusted hints.  They do
    # not unlock E2; only a source-bound verifier result does.
    has_topic_literature = bool(verified_paper_reports)
    paper_supported = knowledge_ok and any(
        row.get("ok") is True
        and row.get("claim_role") == "ECONOMIC_MECHANISM"
        and (row.get("financial_nli") or {}).get("final_label") == "ENTAILED"
        and row.get("human_review_status") == "HUMAN_APPROVED"
        and row.get("quote_verified") is True
        for row in verified_paper_reports)
    approved_specs = _approved_method_specs(method_spec_reports or [])
    alignment = (method_alignment_report
                 if isinstance(method_alignment_report, Mapping) else {})
    alignment_trusted = bool(
        alignment.get("schema") == "certalpha-method-alignment-v1"
        and alignment.get("trusted") is True)
    method_coverage = (str(alignment.get("coverage") or "NOT_ASSESSED").upper()
                       if alignment_trusted else "NOT_ASSESSED")
    method_aligned = bool(alignment_trusted and alignment.get("ok") is True
                          and approved_specs and knowledge_ok
                          and method_coverage in ("BASIC", "FULL"))
    full_method = bool(method_aligned and method_coverage == "FULL")
    task_drift = bool("TASK_DRIFT" in labels
                      or (alignment_trusted and alignment.get("task_drift") is True))
    contradiction = bool(
        any(label in ("CONTRADICTED", "UNSUPPORTED") for label in labels)
        or (alignment_trusted and alignment.get("contradiction") is True))
    iv = independent_validation or {}
    independently_validated = bool(
        isinstance(iv, Mapping)
        and all(iv.get(key) is True for key in INDEPENDENT_REQUIREMENTS))

    if full_method and not task_drift and not contradiction:
        implementation = "严格复现"
    elif method_aligned and not task_drift and not contradiction:
        implementation = "近似复现"
    elif has_topic_literature:
        implementation = "论文启发代理"
    else:
        implementation = "AI 自主假设"

    if independently_validated and implementation == "严格复现":
        level = 5
    elif method_aligned and not task_drift and not contradiction:
        level = 4
    elif paper_supported:
        level = 3
    elif has_topic_literature:
        level = 2
    elif has_ai_explanation:
        level = 1
    else:
        level = 0

    caps: list[str] = []
    if task_drift:
        level = min(level, 3)
        caps.append("检测到 TASK_DRIFT：证据等级硬上限为 E3，不得标 E4/E5")
    if contradiction and level > 2:
        level = 2
        caps.append("存在 CONTRADICTED/UNSUPPORTED：最高仅 E2")
    if implementation == "严格复现" and not independently_validated and level > 4:
        level = 4
        caps.append("未完成独立封存验证：不得标 E5")

    missing = []
    if not paper_supported:
        missing.append("经页码/原文/人工复核的机制主张")
    if not approved_specs:
        missing.append("人工批准且哈希绑定的论文方法规格")
    if not alignment_trusted:
        missing.append("由获批规格、NLI 与表达式节点重算的可信方法一致性报告")
    elif not method_aligned:
        missing.append("逐字段方法一致性映射通过")
    if not independently_validated:
        missing.append("原始数据独立复算、独立实现、选择审计和 seal 复核证书")
    return {
        "schema": "certalpha-factor-evidence-grade-v1",
        "implementation_type": implementation,
        "evidence_code": f"E{level}",
        "evidence_level": EVIDENCE_LEVELS[level],
        "task_drift": task_drift,
        "nli_labels": labels,
        "grade_cap_reasons": caps,
        "missing_for_upgrade": missing,
        "basis": {
            "paper_claims": len(claims),
            "topic_documents": len(docs),
            "verified_paper_bindings": len(verified_paper_reports),
            "unverified_topic_hints": len(docs) + len(claims),
            "paper_mechanism_supported": paper_supported,
            "knowledge_contract_valid": knowledge_ok,
            "approved_method_specs": len(approved_specs),
            "method_coverage": method_coverage or "NOT_ASSESSED",
            "method_alignment_trusted": alignment_trusted,
            "method_alignment_errors": list(alignment.get("errors") or [])
            if alignment_trusted else ["trusted_alignment_report_missing"],
            "independent_validation": independently_validated,
        },
    }


def attach_factor_evidence_grade(factor: Mapping[str, Any], **kwargs: Any) -> dict:
    row = dict(factor)
    row["evidence_grade"] = grade_factor_evidence(factor, **kwargs)
    return row


__all__ = ["IMPLEMENTATION_TYPES", "EVIDENCE_LEVELS", "INDEPENDENT_REQUIREMENTS",
           "grade_factor_evidence", "attach_factor_evidence_grade"]
