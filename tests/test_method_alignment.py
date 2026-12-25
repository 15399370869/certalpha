from __future__ import annotations

from certalpha.method_alignment import build_method_alignment_report


EXPR = "rank(close/delay(close,60)-1)"
PAPER_ID = "pdf:" + "a" * 64


def _spec() -> dict:
    return {
        "paper_id": PAPER_ID,
        "research_question": "We study cross-sectional equity momentum.",
        "asset_class": "equity stocks", "universe": "S&P 500 stocks",
        "sample_period": "2000 to 2020",
        "prediction_target": "future raw return", "horizon": "next 60 day return",
        "features": ["momentum"], "formulas": ["return = close/delay(close,60)-1"],
        "model": "linear formula", "loss_function": "no training loss",
        "training_scheme": "out-of-sample walk-forward evaluation",
        "portfolio_construction": "cross-sectional rank, equal-weight long-short",
        "cost_assumptions": "transaction cost 10 bps",
        "evaluation_metrics": ["Sharpe"], "failure_conditions": ["reversal"],
        "extraction_status": "COMPLETE",
    }


def _claim(paper_scope_override: dict | None = None) -> dict:
    scope = {
        "asset_class": "equity", "signal_scope": "cross_sectional",
        "prediction_target": "return", "temporal_scales": ["60d"],
        "method_family": "linear_formula", "objective": "none",
        "return_definition": "raw", "evidence_strength": "correlation",
        "direction": "positive", "required_components": ["momentum"],
    }
    scope.update(paper_scope_override or {})
    return {
        "claim_id": "method-1", "claim_type": "PAPER_EXPLICIT",
        "claim_role": "METHOD_SPECIFICATION", "paper_id": PAPER_ID,
        "financial_nli": {
            "paper_scope": scope,
            "implementation_spec": {
                "expression": EXPR, "asset_class": "equity",
                "signal_scope": "cross_sectional", "prediction_target": "return",
                "temporal_scales": ["60d"], "method_family": "linear_formula",
                "objective": "none", "return_definition": "raw",
                "evidence_strength": "correlation", "direction": "positive",
                "components": ["momentum"], "adaptations": [],
                "training_performed": False, "training_loss": "none",
            },
        },
    }


def _knowledge(claim: dict, counts: dict | None = None) -> tuple[dict, dict]:
    model = {"claims": [claim]}
    report = {
        "ok": True,
        "claim_reports": [{
            "ok": True, "claim_id": "method-1",
            "claim_role": "METHOD_SPECIFICATION",
            "financial_nli": {"final_label": "ENTAILED"},
        }],
        "attribution_layer_counts": counts or {
            "PAPER_EXPLICIT": 7, "PAPER_DERIVED": 0,
            "LITERATURE_SYNTHESIS": 0, "SYSTEM_ADAPTATION": 0,
            "AI_HYPOTHESIS": 0, "UNSUPPORTED": 0,
        },
    }
    return model, report


def _spec_report() -> dict:
    return {"ok": True, "human_review_status": "HUMAN_APPROVED",
            "human_approval_trusted": True, "extraction_status": "COMPLETE"}


def test_alignment_is_derived_from_reviewed_spec_and_node_counts():
    claim = _claim()
    model, report = _knowledge(claim)
    result = build_method_alignment_report(
        knowledge_model=model, knowledge_report=report,
        method_specs={PAPER_ID: _spec()},
        method_spec_reports={PAPER_ID: _spec_report()})
    assert result["ok"], result["errors"]
    assert result["coverage"] == "FULL"
    assert not result["task_drift"]


def test_scope_mismatch_is_detected_even_when_claim_omits_task_drift_label():
    claim = _claim({"asset_class": "futures"})
    model, report = _knowledge(claim)
    result = build_method_alignment_report(
        knowledge_model=model, knowledge_report=report,
        method_specs={PAPER_ID: _spec()},
        method_spec_reports={PAPER_ID: _spec_report()})
    assert not result["ok"]
    assert any("asset_class_not_derived" in error for error in result["errors"])


def test_ai_attributed_expression_node_prevents_method_alignment():
    claim = _claim()
    model, report = _knowledge(claim, {
        "PAPER_EXPLICIT": 6, "PAPER_DERIVED": 0,
        "LITERATURE_SYNTHESIS": 0, "SYSTEM_ADAPTATION": 0,
        "AI_HYPOTHESIS": 1, "UNSUPPORTED": 0,
    })
    result = build_method_alignment_report(
        knowledge_model=model, knowledge_report=report,
        method_specs={PAPER_ID: _spec()},
        method_spec_reports={PAPER_ID: _spec_report()})
    assert not result["ok"]
    assert result["coverage"] == "NOT_ASSESSED"
    assert "expression_contains_ai_or_unsupported_nodes" in result["errors"]


def test_reviewed_but_partial_spec_cannot_support_e4_alignment():
    claim = _claim()
    model, report = _knowledge(claim)
    partial = _spec_report()
    partial["extraction_status"] = "PARTIAL"
    result = build_method_alignment_report(
        knowledge_model=model, knowledge_report=report,
        method_specs={PAPER_ID: _spec()},
        method_spec_reports={PAPER_ID: partial})
    assert not result["ok"]
    assert f"method_spec[{PAPER_ID}].not_complete" in result["errors"]


def test_nonempty_but_unresolved_method_dimensions_fail_closed():
    claim = _claim()
    model, report = _knowledge(claim)
    vague = _spec()
    vague.update({
        "research_question": "We examine a useful market pattern.",
        "asset_class": "publicly traded instruments",
        "universe": "large liquid instruments",
        "prediction_target": "future outcome",
        "horizon": "next 60 day outcome",
        "features": ["past change"],
        "formulas": ["score based on the past 60 day change"],
        "model": "our proposed approach",
        "loss_function": "the objective described in the paper",
        "portfolio_construction": "positions are constructed from signals",
    })
    result = build_method_alignment_report(
        knowledge_model=model, knowledge_report=report,
        method_specs={PAPER_ID: vague},
        method_spec_reports={PAPER_ID: _spec_report()})
    assert not result["ok"]
    assert result["coverage"] == "FULL"  # node coverage is separate from method alignment
    assert not result["aligned_sources"]
    for field in ("asset_class", "signal_scope", "prediction_target",
                  "method_family", "objective", "return_definition"):
        assert (f"method_spec[{PAPER_ID}].comparison_unresolved:{field}"
                in result["errors"])


def test_unspecified_implementation_scope_cannot_bypass_e4_alignment():
    claim = _claim()
    impl = claim["financial_nli"]["implementation_spec"]
    for field in ("asset_class", "signal_scope", "prediction_target",
                  "method_family", "objective", "return_definition"):
        impl[field] = "unspecified"
    impl["temporal_scales"] = []
    model, report = _knowledge(claim)
    result = build_method_alignment_report(
        knowledge_model=model, knowledge_report=report,
        method_specs={PAPER_ID: _spec()},
        method_spec_reports={PAPER_ID: _spec_report()})
    assert not result["ok"]
    assert not result["aligned_sources"]
    for field in ("asset_class", "signal_scope", "prediction_target",
                  "method_family", "objective", "return_definition"):
        assert (f"claim[method-1].implementation_spec.{field}_unresolved"
                in result["errors"])
    assert ("claim[method-1].implementation_spec.temporal_scales_unresolved"
            in result["errors"])
