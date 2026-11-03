"""Trusted paper-to-implementation alignment for evidence grading.

The frozen contract is not allowed to choose ``method_coverage`` or node
counts.  This module derives those facts from a validated paper method
specification, an already-validated knowledge report and the expression-node
attributions.  The resulting report is intended to be passed to the evidence
grader out-of-band; values copied into a factor JSON are deliberately ignored.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

from .finance_nli import deterministic_task_drift
from .knowledge_model import CLAIM_TYPES
from .paper_method_spec import NOT_STATED

SCHEMA = "certalpha-method-alignment-v1"

# E4 means the method can actually be compared.  A human may approve an
# incomplete extraction as a faithful record of what the paper states, but an
# incomplete record is still insufficient for method-alignment evidence.
CRITICAL_FIELDS = (
    "asset_class", "universe", "sample_period", "prediction_target",
    "horizon", "model", "loss_function", "training_scheme",
    "portfolio_construction", "cost_assumptions", "evaluation_metrics",
)

# Non-empty prose is not enough for E4.  These normalized dimensions must be
# deterministically comparable; vague strings such as "a market model" must
# fail closed instead of behaving like wildcards.
COMPARABLE_FIELDS = (
    "asset_class", "signal_scope", "prediction_target", "method_family",
    "objective", "return_definition",
)


def _blob(*values: Any) -> str:
    parts: list[str] = []
    for value in values:
        if isinstance(value, list):
            parts.extend(str(x) for x in value)
        else:
            parts.append(str(value or ""))
    return " ".join(parts).lower()


def _enum(text: str, rules: tuple[tuple[str, str], ...]) -> str:
    for pattern, value in rules:
        if re.search(pattern, text, re.I):
            return value
    return "unspecified"


def _temporal_scales(text: str) -> list[str]:
    units = {
        "day": "d", "days": "d", "日": "d",
        "week": "w", "weeks": "w", "周": "w",
        "month": "m", "months": "m", "月": "m",
        "year": "y", "years": "y", "年": "y",
    }
    found = {
        f"{int(number)}{units[unit.lower()]}"
        for number, unit in re.findall(
            r"(?<!\d)(\d{1,4})\s*[- ]?(day|days|week|weeks|month|months|year|years|日|周|月|年)",
            text, re.I)
        if int(number) > 0
    }
    return sorted(found)


def normalize_method_spec(spec: Mapping[str, Any]) -> dict:
    """Derive a small deterministic comparison scope from reviewed fields."""
    text = _blob(*(spec.get(field) for field in (
        "research_question", "asset_class", "universe", "prediction_target",
        "horizon", "features", "formulas", "model", "loss_function",
        "training_scheme", "portfolio_construction", "cost_assumptions",
    )))
    asset_class = _enum(text, (
        (r"\b(equities?|stocks?|a-?shares?|csi\s*\d+)\b|股票|权益|中证", "equity"),
        # Do not treat the adjective "future" in "future return/outcome" as
        # the futures asset class.
        (r"\bfutures\b|期货", "futures"),
        (r"\bbonds?\b|债券", "bonds"),
        (r"\b(forex|foreign exchange|fx)\b|外汇", "fx"),
    ))
    prediction_target = _enum(text, (
        (r"\b(drawdown)\b|回撤", "drawdown"),
        (r"\bvolatility\b|波动率", "volatility"),
        (r"\brisk\b|风险", "risk"),
        (r"\breturns?\b|收益", "return"),
    ))
    model_text = _blob(spec.get("model"), spec.get("formulas"))
    method_family = _enum(model_text, (
        (r"neural network|transformer|\blstm\b|深度学习|神经网络", "neural_network"),
        (r"random forest|gradient boost|catboost|xgboost|decision tree|树模型|随机森林|梯度提升", "tree"),
        (r"cross[- ]sectional rank|ranking model|排序模型|横截面排序", "ranking"),
        (r"regression|linear formula|ordinary least squares|线性回归|线性公式", "linear_formula"),
        (r"statistical|econometric|统计模型|计量", "statistical"),
    ))
    objective = _enum(_blob(spec.get("loss_function")), (
        (r"sharpe\s*(loss|objective)|夏普损失|夏普目标", "sharpe"),
        (r"mean squared error|\bmse\b|均方误差", "mse"),
        (r"cross[- ]entropy|classification|交叉熵|分类", "classification"),
        (r"\bic\b|information coefficient|信息系数", "ic"),
        (r"no (training )?(loss|objective)|无损失函数|不涉及训练", "none"),
    ))
    signal_scope = _enum(text, (
        (r"cross[- ]section|cross sectional|横截面", "cross_sectional"),
        (r"time[- ]series|time series|时间序列", "time_series"),
    ))
    return_definition = _enum(text, (
        (r"risk[- ]adjusted|风险调整", "risk_adjusted"),
        (r"excess return|超额收益", "excess"),
        (r"log return|对数收益", "log"),
        (r"raw return|原始收益", "raw"),
    ))
    components = {
        str(x).strip().lower() for x in (spec.get("features") or [])
        if str(x or "").strip()
    }
    formula_text = _blob(spec.get("formulas") or [])
    for component in ("macd", "momentum", "volatility", "volume",
                      "sentiment", "value", "liquidity", "size"):
        if re.search(rf"\b{re.escape(component)}\b", formula_text, re.I):
            components.add(component)
    missing = [field for field in CRITICAL_FIELDS
               if spec.get(field) in (None, "", NOT_STATED, [])]
    if not (spec.get("features") or spec.get("formulas")):
        missing.append("features_or_formulas")
    return {
        "asset_class": asset_class,
        "signal_scope": signal_scope,
        "prediction_target": prediction_target,
        "method_family": method_family,
        "objective": objective,
        "return_definition": return_definition,
        "evidence_strength": "unspecified",
        "direction": "unspecified",
        "temporal_scales": _temporal_scales(text),
        "required_components": sorted(components),
        "critical_missing": sorted(set(missing)),
    }


def _scope_mismatches(derived: Mapping[str, Any], declared: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    for field in ("asset_class", "signal_scope", "prediction_target",
                  "method_family", "objective", "return_definition"):
        actual = str(derived.get(field) or "unspecified")
        claimed = str(declared.get(field) or "unspecified")
        if actual != "unspecified" and claimed != actual:
            errors.append(f"paper_scope.{field}_not_derived_from_method_spec")
    derived_scales = set(derived.get("temporal_scales") or [])
    claimed_scales = {str(x) for x in declared.get("temporal_scales") or []}
    if derived_scales and not derived_scales.issubset(claimed_scales):
        errors.append("paper_scope.temporal_scales_not_derived_from_method_spec")
    required = set(derived.get("required_components") or [])
    claimed_required = {str(x).strip().lower()
                        for x in declared.get("required_components") or []}
    if required and not required.issubset(claimed_required):
        errors.append("paper_scope.required_components_not_derived_from_method_spec")
    return errors


def _implementation_mismatches(derived: Mapping[str, Any],
                               implementation: Mapping[str, Any]) -> list[str]:
    """Reject missing or inconsistent implementation scope for E4.

    The implementation-side scope is frozen metadata, but it is still model
    output.  Treating ``unspecified`` as a wildcard would let a candidate avoid
    every deterministic mismatch check.  E4 therefore requires an explicit,
    matching value for every comparable dimension and an explicit temporal
    scale.
    """
    errors: list[str] = []
    for field in COMPARABLE_FIELDS:
        paper_value = str(derived.get(field) or "unspecified")
        impl_value = str(implementation.get(field) or "unspecified")
        if impl_value == "unspecified":
            errors.append(f"implementation_spec.{field}_unresolved")
        elif paper_value != impl_value:
            errors.append(f"implementation_spec.{field}_method_spec_mismatch")
    paper_scales = {str(x) for x in derived.get("temporal_scales") or []}
    impl_scales = {str(x) for x in implementation.get("temporal_scales") or []}
    if not impl_scales:
        errors.append("implementation_spec.temporal_scales_unresolved")
    elif paper_scales and not paper_scales.intersection(impl_scales):
        errors.append("implementation_spec.temporal_scales_method_spec_mismatch")
    return errors


def build_method_alignment_report(*, knowledge_model: Mapping[str, Any],
                                  knowledge_report: Mapping[str, Any],
                                  method_specs: Mapping[str, Mapping[str, Any]],
                                  method_spec_reports: Mapping[str, Mapping[str, Any]]) -> dict:
    """Build the only report allowed to unlock E4/strict reproduction."""
    errors: list[str] = []
    findings: list[dict] = []
    aligned_sources: list[str] = []
    if not knowledge_report.get("ok"):
        errors.append("knowledge_report_not_verified")
    claims = [c for c in knowledge_model.get("claims", []) if isinstance(c, Mapping)]
    claim_reports = {
        str(r.get("claim_id") or ""): r
        for r in knowledge_report.get("claim_reports", [])
        if isinstance(r, Mapping)
    }
    method_claims = [c for c in claims
                     if c.get("claim_type") in ("PAPER_EXPLICIT", "PAPER_DERIVED")
                     and c.get("claim_role") == "METHOD_SPECIFICATION"]
    if not method_claims:
        errors.append("method_specification_claim_required")

    for claim in method_claims:
        claim_id = str(claim.get("claim_id") or "")
        paper_id = str(claim.get("paper_id") or "")
        claim_report = claim_reports.get(claim_id) or {}
        report = method_spec_reports.get(paper_id) or {}
        spec = method_specs.get(paper_id) or {}
        if not (claim_report.get("ok") and
                (claim_report.get("financial_nli") or {}).get("final_label") == "ENTAILED"):
            errors.append(f"claim[{claim_id}].method_claim_not_entailed")
            continue
        if not (report.get("ok") is True
                and report.get("human_review_status") == "HUMAN_APPROVED"
                and report.get("human_approval_trusted") is True):
            errors.append(f"method_spec[{paper_id}].not_trusted")
            continue
        if report.get("extraction_status") != "COMPLETE":
            errors.append(f"method_spec[{paper_id}].not_complete")
            continue
        normalized = normalize_method_spec(spec)
        if normalized["critical_missing"]:
            errors.extend(f"method_spec[{paper_id}].critical_missing:{field}"
                          for field in normalized["critical_missing"])
            continue
        unresolved = [field for field in COMPARABLE_FIELDS
                      if normalized.get(field) == "unspecified"]
        if unresolved:
            errors.extend(
                f"method_spec[{paper_id}].comparison_unresolved:{field}"
                for field in unresolved)
            # An unresolved paper scope cannot be used as a permissive
            # wildcard.  Continue so it cannot enter aligned_sources.
            continue
        nli = claim.get("financial_nli") or {}
        paper_scope = nli.get("paper_scope") or {}
        implementation = nli.get("implementation_spec") or {}
        mismatches = _scope_mismatches(normalized, paper_scope)
        errors.extend(f"claim[{claim_id}].{error}" for error in mismatches)
        trusted_scope = {key: normalized.get(key) for key in (
            "asset_class", "signal_scope", "prediction_target", "method_family",
            "objective", "return_definition", "evidence_strength", "direction",
            "temporal_scales", "required_components",
        )}
        # Empty scale lists are meaningful missing evidence rather than a magic
        # wildcard.  Critical horizon text must yield a comparable scale.
        if not trusted_scope["temporal_scales"]:
            errors.append(f"method_spec[{paper_id}].temporal_scale_unresolved")
        implementation_mismatches = _implementation_mismatches(
            trusted_scope, implementation)
        errors.extend(f"claim[{claim_id}].{error}"
                      for error in implementation_mismatches)
        pair_findings = deterministic_task_drift(
            expression=str(implementation.get("expression") or ""),
            paper_scope=trusted_scope, implementation_spec=implementation)
        findings.extend({**item, "paper_id": paper_id,
                         "claim_id": claim_id} for item in pair_findings)
        if (not mismatches and not implementation_mismatches
                and trusted_scope["temporal_scales"] and not any(
                item.get("label") in {"TASK_DRIFT", "CONTRADICTED", "UNSUPPORTED"}
                for item in pair_findings)):
            aligned_sources.append(paper_id)

    counts = knowledge_report.get("attribution_layer_counts") or {}
    counts = {ctype: int(counts.get(ctype) or 0) for ctype in CLAIM_TYPES}
    total_nodes = sum(counts.values())
    adverse_nodes = counts["AI_HYPOTHESIS"] + counts["UNSUPPORTED"]
    paper_nodes = counts["PAPER_EXPLICIT"] + counts["PAPER_DERIVED"]
    if total_nodes <= 0:
        errors.append("expression_attribution_counts_missing")
    if adverse_nodes:
        errors.append("expression_contains_ai_or_unsupported_nodes")
    if paper_nodes <= 0:
        errors.append("expression_contains_no_paper_bound_nodes")
    labels = [str(item.get("label") or "") for item in findings]
    task_drift = "TASK_DRIFT" in labels
    contradiction = any(label in {"CONTRADICTED", "UNSUPPORTED"}
                        for label in labels)
    if task_drift:
        errors.append("deterministic_task_drift")
    if contradiction:
        errors.append("deterministic_contradiction_or_unsupported")
    if not aligned_sources:
        errors.append("no_method_spec_aligned_source")

    coverage = "NOT_ASSESSED"
    if not adverse_nodes and paper_nodes > 0:
        nonpaper = total_nodes - paper_nodes
        coverage = "FULL" if nonpaper == 0 else "BASIC"
    ok = not errors
    return {
        "schema": SCHEMA,
        "trusted": True,
        "ok": ok,
        "coverage": coverage,
        "task_drift": task_drift,
        "contradiction": contradiction,
        "aligned_sources": sorted(set(aligned_sources)),
        "attribution_layer_counts": counts,
        "rule_findings": findings,
        "errors": errors,
    }


__all__ = ["SCHEMA", "CRITICAL_FIELDS", "COMPARABLE_FIELDS", "normalize_method_spec",
           "build_method_alignment_report"]
