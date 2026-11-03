from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from certalpha.finance_nli import (
    HARD_NEGATIVE_FAMILIES,
    NLI_LABELS,
    adjudicate_financial_nli,
    evaluate_model,
    predict_sklearn_baseline,
    read_jsonl,
    train_sklearn_baseline,
    validate_training_records,
    verify_model_prediction,
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _evaluation(premise: str, hypothesis: str, expression: str) -> dict:
    scores = {label: 0.025 for label in NLI_LABELS}
    scores["ENTAILED"] = 0.9
    return {
        "schema": "certalpha-finance-nli-v1",
        "model_output": {
            "model_id": "finance-nli-test-v1", "model_sha256": "a" * 64,
            "label": "ENTAILED", "scores": scores,
            "premise_sha256": _sha(premise),
            "hypothesis_sha256": _sha(hypothesis),
        },
        "paper_scope": {
            "asset_class": "equity", "signal_scope": "time_series",
            "prediction_target": "return", "temporal_scales": ["12m"],
            "method_family": "linear_formula", "objective": "none",
            "return_definition": "raw", "evidence_strength": "correlation",
            "direction": "positive", "required_components": [],
        },
        "implementation_spec": {
            "expression": expression, "asset_class": "equity",
            "signal_scope": "time_series", "prediction_target": "return",
            "temporal_scales": ["12m"], "method_family": "linear_formula",
            "objective": "none", "return_definition": "raw",
            "evidence_strength": "correlation", "direction": "positive",
            "components": [], "adaptations": [],
            "training_performed": False, "training_loss": "none",
        },
    }


def test_cross_sectional_rank_overrides_entailed_model():
    premise = "Each asset is traded from its own past return."
    hypothesis = "Rank stocks by their past returns."
    expression = "rank(close/delay(close,252)-1)"
    evaluation = _evaluation(premise, hypothesis, expression)
    evaluation["implementation_spec"]["signal_scope"] = "cross_sectional"
    report = adjudicate_financial_nli(
        premise=premise, hypothesis=hypothesis, expression=expression,
        evaluation=evaluation)
    assert report["ok"]
    assert report["final_label"] == "TASK_DRIFT"
    assert report["hard_rule_override"]
    assert "R01_TSMOM_TO_CROSS_SECTION" in {
        item["rule_id"] for item in report["rule_findings"]}


def test_missing_macd_is_deterministic_task_drift():
    premise = "The model requires MACD."
    hypothesis = "A moving-average return implements the model."
    expression = "mean(close,20)/mean(close,60)-1"
    evaluation = _evaluation(premise, hypothesis, expression)
    evaluation["paper_scope"]["required_components"] = ["macd"]
    evaluation["implementation_spec"]["components"] = ["macd"]
    report = adjudicate_financial_nli(
        premise=premise, hypothesis=hypothesis, expression=expression,
        evaluation=evaluation)
    finding = next(item for item in report["rule_findings"]
                   if item["rule_id"] == "R08_REQUIRED_COMPONENT_MISSING")
    assert finding["evidence"]["missing"] == ["macd"]
    assert report["final_label"] == "TASK_DRIFT"


def test_neural_sharpe_paper_cannot_become_linear_ic_formula():
    premise = "A neural network is trained with Sharpe loss."
    hypothesis = "Use a linear score selected by IC."
    expression = "close/delay(close,20)-1"
    evaluation = _evaluation(premise, hypothesis, expression)
    evaluation["paper_scope"].update(
        method_family="neural_network", objective="sharpe")
    evaluation["implementation_spec"].update(
        method_family="linear_formula", objective="ic")
    report = adjudicate_financial_nli(
        premise=premise, hypothesis=hypothesis, expression=expression,
        evaluation=evaluation)
    rules = {item["rule_id"] for item in report["rule_findings"]}
    assert {"R05_METHOD_FAMILY", "R06_OBJECTIVE",
            "R14_NEURAL_TRAINING_MISSING",
            "R15_SHARPE_TRAINING_MISSING"}.issubset(rules)
    assert report["final_label"] == "TASK_DRIFT"


def test_correlation_cannot_be_upgraded_to_causality():
    premise = "Sentiment is correlated with later returns."
    hypothesis = "Sentiment causally creates the return premium."
    expression = "mean(sentiment,20)"
    evaluation = _evaluation(premise, hypothesis, expression)
    evaluation["implementation_spec"]["evidence_strength"] = "causal"
    report = adjudicate_financial_nli(
        premise=premise, hypothesis=hypothesis, expression=expression,
        evaluation=evaluation)
    assert report["final_label"] == "UNSUPPORTED"
    assert "R12_CORRELATION_TO_CAUSALITY" in {
        item["rule_id"] for item in report["rule_findings"]}


def test_declared_engineering_adaptation_is_only_partial():
    premise = "Past return is predictive."
    hypothesis = "Use a 60-day A-share implementation."
    expression = "close/delay(close,60)-1"
    evaluation = _evaluation(premise, hypothesis, expression)
    evaluation["implementation_spec"]["adaptations"] = [
        "60-day window selected for local data availability"]
    report = adjudicate_financial_nli(
        premise=premise, hypothesis=hypothesis, expression=expression,
        evaluation=evaluation)
    assert report["final_label"] == "PARTIALLY_ENTAILED"


def test_model_output_is_bound_to_exact_text_hashes():
    premise = "Original premise"
    hypothesis = "Claim"
    expression = "close/delay(close,20)-1"
    evaluation = _evaluation(premise, hypothesis, expression)
    report = adjudicate_financial_nli(
        premise="Changed premise", hypothesis=hypothesis, expression=expression,
        evaluation=evaluation)
    assert not report["ok"]
    assert "model_output.premise_sha256_mismatch" in report["errors"]


def test_seed_dataset_covers_every_required_hard_negative_family():
    root = Path(__file__).resolve().parents[1]
    records = read_jsonl(root / "data" / "finance_nli" /
                         "hard_negative_seed_v1.jsonl")
    report = validate_training_records(records)
    assert report["ok"], report["errors"]
    assert not report["missing_hard_negative_families"]
    assert set(report["hard_negative_counts"]) == set(HARD_NEGATIVE_FAMILIES)
    with pytest.raises(ValueError, match="each label needs at least 20"):
        train_sklearn_baseline(records, root / "never-created-model")


def test_trainable_baseline_writes_hashed_artifact(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    records = read_jsonl(root / "data" / "finance_nli" /
                         "hard_negative_seed_v1.jsonl")
    model_dir = tmp_path / "model"
    manifest = train_sklearn_baseline(
        records, model_dir, min_per_label=1, min_per_hard_family=1)
    assert len(manifest["model_sha256"]) == 64
    output = predict_sklearn_baseline(
        model_dir, premise="The model predicts risk.",
        hypothesis="The model predicts returns.")
    assert output["label"] in NLI_LABELS
    assert abs(sum(output["scores"].values()) - 1.0) < 1e-8
    evaluation = evaluate_model(model_dir, records, backend="sklearn")
    assert evaluation["records"] == len(records)
    assert set(evaluation["confusion_matrix"]) == set(NLI_LABELS)
    assert 0.0 <= evaluation["task_drift_recall"] <= 1.0
    assert not evaluation["group_ids_present"]
    forged = json.loads(json.dumps(output))
    forged["scores"][forged["label"]] -= 0.01
    with pytest.raises(ValueError, match="prediction score mismatch"):
        verify_model_prediction(
            model_dir, premise="The model predicts risk.",
            hypothesis="The model predicts returns.", cited_output=forged)
    model_path = model_dir / "model.joblib"
    model_path.write_bytes(model_path.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        predict_sklearn_baseline(model_dir, premise="a", hypothesis="b")

