"""Financial NLI with deterministic task-drift adjudication.

The statistical model is deliberately not an authority.  Its output is bound
to premise/hypothesis hashes and combined with deterministic finance rules.
Human review and exact PDF quote verification remain separate mandatory gates.
"""
from __future__ import annotations

import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


NLI_LABELS = (
    "ENTAILED", "PARTIALLY_ENTAILED", "CONTRADICTED", "UNSUPPORTED",
    "TASK_DRIFT",
)
HARD_NEGATIVE_FAMILIES = (
    "tsmom_vs_cross_sectional_momentum",
    "equity_vs_futures",
    "return_vs_risk",
    "single_vs_multi_scale",
    "ic_vs_sharpe",
    "raw_vs_risk_adjusted_return",
    "correlation_vs_causality",
    "paper_vs_system_adaptation",
)
SCOPE_ENUMS = {
    "asset_class": {"equity", "futures", "bonds", "fx", "multi_asset", "unspecified"},
    "signal_scope": {"time_series", "cross_sectional", "hybrid", "unspecified"},
    "prediction_target": {"return", "risk", "volatility", "drawdown", "unspecified"},
    "method_family": {"neural_network", "linear_formula", "tree", "ranking",
                      "statistical", "unspecified"},
    "objective": {"ic", "sharpe", "mse", "classification", "none", "unspecified"},
    "return_definition": {"raw", "risk_adjusted", "excess", "log", "unspecified"},
    "evidence_strength": {"correlation", "causal", "mechanism", "descriptive",
                          "unspecified"},
    "direction": {"positive", "negative", "mixed", "none", "unspecified"},
}
LABEL_SEVERITY = {
    "ENTAILED": 0,
    "PARTIALLY_ENTAILED": 1,
    "UNSUPPORTED": 2,
    "CONTRADICTED": 3,
    "TASK_DRIFT": 4,
}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _is_sha256(value: Any) -> bool:
    text = str(value or "").lower()
    return len(text) == 64 and all(ch in "0123456789abcdef" for ch in text)


def _clean_token(value: Any) -> str:
    return str(value or "unspecified").strip().lower()


def _tokens(value: Any) -> set[str]:
    if value in (None, ""):
        return set()
    raw = value if isinstance(value, (list, tuple, set)) else [value]
    return {_clean_token(item) for item in raw if str(item or "").strip()}


def validate_scope(scope: Mapping[str, Any], *, implementation: bool) -> list[str]:
    errors: list[str] = []
    prefix = "implementation_spec" if implementation else "paper_scope"
    for field, allowed in SCOPE_ENUMS.items():
        value = _clean_token(scope.get(field))
        if value not in allowed:
            errors.append(f"{prefix}.{field}_invalid")
    scales = scope.get("temporal_scales")
    if not isinstance(scales, list) or not scales or any(
            not str(x or "").strip() for x in scales):
        errors.append(f"{prefix}.temporal_scales_invalid")
    components = scope.get("required_components" if not implementation else "components")
    if not isinstance(components, list):
        errors.append(f"{prefix}.components_invalid")
    if implementation:
        if not str(scope.get("expression") or "").strip():
            errors.append("implementation_spec.expression_required")
        adaptations = scope.get("adaptations")
        if not isinstance(adaptations, list):
            errors.append("implementation_spec.adaptations_invalid")
        if not isinstance(scope.get("training_performed"), bool):
            errors.append("implementation_spec.training_performed_invalid")
        if _clean_token(scope.get("training_loss")) not in SCOPE_ENUMS["objective"]:
            errors.append("implementation_spec.training_loss_invalid")
    return errors


def deterministic_task_drift(*, expression: str,
                             paper_scope: Mapping[str, Any],
                             implementation_spec: Mapping[str, Any]) -> list[dict]:
    """Return deterministic findings; no language model participates here."""
    from .knowledge_model import expression_node_inventory

    findings: list[dict] = []

    def add(rule_id: str, label: str, message: str, evidence: Mapping[str, Any]) -> None:
        findings.append({"rule_id": rule_id, "label": label,
                         "message": message, "evidence": dict(evidence)})

    try:
        nodes = expression_node_inventory(expression)
        operators = {node["node_text"].lower() for node in nodes
                     if node["node_kind"] == "operator"}
        fields = {node["node_text"].lower() for node in nodes
                  if node["node_kind"] == "field"}
    except (SyntaxError, ValueError):
        operators = set()
        fields = set()
        add("R00_EXPRESSION_INVALID", "TASK_DRIFT",
            "Implementation expression cannot be parsed", {"expression": expression})
    # Only expression-observed operators/fields satisfy paper-required
    # components.  A declared component list is contextual metadata and cannot
    # make a missing MACD (or other required feature) pass the hard rule.
    components = operators | fields
    # Deterministic semantic aliases for common factor constructions.  These
    # are deliberately narrow: they only recognize structures visible in the
    # parsed expression and never trust the implementation's declaration.
    if "close" in fields and ("delay" in operators or "ts_delta" in operators):
        components.add("momentum")
    if "ts_std" in operators:
        components.add("volatility")
    if "volume" in fields or "amount" in fields:
        components.add("volume")
    declared_components = _tokens(implementation_spec.get("components"))
    p_scope = _clean_token(paper_scope.get("signal_scope"))
    i_scope = _clean_token(implementation_spec.get("signal_scope"))
    if p_scope == "time_series" and (i_scope == "cross_sectional" or "rank" in operators):
        add("R01_TSMOM_TO_CROSS_SECTION", "TASK_DRIFT",
            "Paper is time-series momentum but implementation performs cross-sectional ranking",
            {"paper_signal_scope": p_scope, "implementation_signal_scope": i_scope,
             "operators": sorted(operators)})
    if p_scope == "cross_sectional" and i_scope == "time_series":
        add("R02_CROSS_SECTION_TO_TIME_SERIES", "TASK_DRIFT",
            "Paper is cross-sectional but implementation is time-series",
            {"paper_signal_scope": p_scope, "implementation_signal_scope": i_scope})

    for field, rule_id, description in (
        ("asset_class", "R03_ASSET_CLASS", "asset class"),
        ("prediction_target", "R04_PREDICTION_TARGET", "prediction target"),
        ("method_family", "R05_METHOD_FAMILY", "method family"),
        ("objective", "R06_OBJECTIVE", "training/optimization objective"),
        ("return_definition", "R07_RETURN_DEFINITION", "return definition"),
    ):
        paper_value = _clean_token(paper_scope.get(field))
        impl_value = _clean_token(implementation_spec.get(field))
        if paper_value != "unspecified" and impl_value != "unspecified" \
                and paper_value != impl_value:
            add(rule_id, "TASK_DRIFT",
                f"Paper and implementation use different {description}",
                {"paper": paper_value, "implementation": impl_value})

    required = _tokens(paper_scope.get("required_components"))
    missing = sorted(required - components)
    if missing:
        add("R08_REQUIRED_COMPONENT_MISSING", "TASK_DRIFT",
            "Paper-required components are absent from the implementation",
            {"required": sorted(required), "observed": sorted(components),
             "declared": sorted(declared_components), "missing": missing})

    paper_scales = _tokens(paper_scope.get("temporal_scales"))
    impl_scales = _tokens(implementation_spec.get("temporal_scales"))
    if len(paper_scales) > 1 and len(impl_scales) <= 1:
        add("R09_MULTI_TO_SINGLE_SCALE", "TASK_DRIFT",
            "Paper uses multiple temporal scales but implementation keeps one scale",
            {"paper": sorted(paper_scales), "implementation": sorted(impl_scales)})
    elif paper_scales and impl_scales and not paper_scales.intersection(impl_scales):
        add("R10_TEMPORAL_SCALE_MISMATCH", "TASK_DRIFT",
            "Implementation temporal scale is absent from the paper",
            {"paper": sorted(paper_scales), "implementation": sorted(impl_scales)})

    p_direction = _clean_token(paper_scope.get("direction"))
    i_direction = _clean_token(implementation_spec.get("direction"))
    if {p_direction, i_direction} == {"positive", "negative"}:
        add("R11_DIRECTION_CONTRADICTION", "CONTRADICTED",
            "Implementation reverses the direction stated by the paper",
            {"paper": p_direction, "implementation": i_direction})

    p_strength = _clean_token(paper_scope.get("evidence_strength"))
    i_strength = _clean_token(implementation_spec.get("evidence_strength"))
    if p_strength in {"correlation", "descriptive"} and i_strength in {"causal", "mechanism"}:
        add("R12_CORRELATION_TO_CAUSALITY", "UNSUPPORTED",
            "Correlational paper evidence was upgraded to a causal mechanism",
            {"paper": p_strength, "implementation_claim": i_strength})

    adaptations = [str(x).strip() for x in implementation_spec.get("adaptations", [])
                   if str(x or "").strip()]
    if adaptations:
        add("R13_ENGINEERING_ADAPTATION", "PARTIALLY_ENTAILED",
            "Implementation contains declared engineering adaptations not stated by the paper",
            {"adaptations": adaptations})
    training_performed = implementation_spec.get("training_performed") is True
    training_loss = _clean_token(implementation_spec.get("training_loss"))
    if _clean_token(paper_scope.get("method_family")) == "neural_network" \
            and not training_performed:
        add("R14_NEURAL_TRAINING_MISSING", "TASK_DRIFT",
            "Paper requires a trained neural network but implementation records no training",
            {"training_performed": training_performed,
             "implementation_method": implementation_spec.get("method_family")})
    if _clean_token(paper_scope.get("objective")) == "sharpe" \
            and (not training_performed or training_loss != "sharpe"):
        add("R15_SHARPE_TRAINING_MISSING", "TASK_DRIFT",
            "Paper requires Sharpe-loss training but implementation did not perform it",
            {"training_performed": training_performed,
             "training_loss": training_loss})
    return findings


def validate_model_output(output: Mapping[str, Any], *, premise: str,
                          hypothesis: str) -> list[str]:
    errors: list[str] = []
    if not str(output.get("model_id") or "").strip():
        errors.append("model_output.model_id_required")
    if not _is_sha256(output.get("model_sha256")):
        errors.append("model_output.model_sha256_invalid")
    label = str(output.get("label") or "")
    if label not in NLI_LABELS:
        errors.append("model_output.label_invalid")
    if output.get("premise_sha256") != _sha256_text(premise):
        errors.append("model_output.premise_sha256_mismatch")
    if output.get("hypothesis_sha256") != _sha256_text(hypothesis):
        errors.append("model_output.hypothesis_sha256_mismatch")
    scores = output.get("scores")
    if not isinstance(scores, Mapping) or set(scores) != set(NLI_LABELS):
        errors.append("model_output.scores_labels_invalid")
    else:
        try:
            values = [float(scores[label]) for label in NLI_LABELS]
            if any(x < 0.0 or x > 1.0 for x in values) or abs(sum(values) - 1.0) > 1e-4:
                errors.append("model_output.scores_invalid")
            elif label in NLI_LABELS and max(scores, key=lambda key: float(scores[key])) != label:
                errors.append("model_output.label_not_argmax")
        except (TypeError, ValueError):
            errors.append("model_output.scores_invalid")
    return errors


def adjudicate_financial_nli(*, premise: str, hypothesis: str, expression: str,
                             evaluation: Mapping[str, Any]) -> dict:
    """Combine model output and deterministic rules using conservative precedence."""
    errors: list[str] = []
    if evaluation.get("schema") != "certalpha-finance-nli-v1":
        errors.append("finance_nli.schema_invalid")
    paper_scope = evaluation.get("paper_scope")
    implementation = evaluation.get("implementation_spec")
    model_output = evaluation.get("model_output")
    if not isinstance(paper_scope, Mapping):
        paper_scope = {}
        errors.append("finance_nli.paper_scope_required")
    if not isinstance(implementation, Mapping):
        implementation = {}
        errors.append("finance_nli.implementation_spec_required")
    if not isinstance(model_output, Mapping):
        model_output = {}
        errors.append("finance_nli.model_output_required")
    errors.extend(validate_scope(paper_scope, implementation=False))
    errors.extend(validate_scope(implementation, implementation=True))
    if str(implementation.get("expression") or "") != expression:
        errors.append("implementation_spec.expression_mismatch")
    errors.extend(validate_model_output(model_output, premise=premise,
                                        hypothesis=hypothesis))
    findings = deterministic_task_drift(
        expression=expression, paper_scope=paper_scope,
        implementation_spec=implementation)
    candidates = [str(model_output.get("label") or "UNSUPPORTED")]
    candidates.extend(str(item["label"]) for item in findings)
    candidates = [item if item in LABEL_SEVERITY else "UNSUPPORTED"
                  for item in candidates]
    final_label = max(candidates, key=lambda item: LABEL_SEVERITY[item])
    return {
        "ok": not errors,
        "final_label": final_label,
        "model_label": str(model_output.get("label") or ""),
        "rule_findings": findings,
        "hard_rule_override": any(
            LABEL_SEVERITY[item["label"]] > LABEL_SEVERITY.get(
                str(model_output.get("label") or "UNSUPPORTED"), 2)
            for item in findings),
        "errors": errors,
    }


def validate_training_records(records: Sequence[Mapping[str, Any]]) -> dict:
    errors: list[str] = []
    ids: set[str] = set()
    labels: Counter[str] = Counter()
    families: Counter[str] = Counter()
    for idx, record in enumerate(records):
        prefix = f"record[{idx}]"
        rid = str(record.get("example_id") or "").strip()
        if not rid:
            errors.append(f"{prefix}.example_id_required")
        elif rid in ids:
            errors.append(f"{prefix}.example_id_duplicate")
        ids.add(rid)
        for key in ("premise", "hypothesis"):
            if not str(record.get(key) or "").strip():
                errors.append(f"{prefix}.{key}_required")
        label = str(record.get("label") or "")
        if label not in NLI_LABELS:
            errors.append(f"{prefix}.label_invalid")
        else:
            labels[label] += 1
        family = str(record.get("hard_negative_family") or "")
        if family:
            if family not in HARD_NEGATIVE_FAMILIES:
                errors.append(f"{prefix}.hard_negative_family_invalid")
            else:
                families[family] += 1
        if not str(record.get("source_type") or "").strip():
            errors.append(f"{prefix}.source_type_required")
    missing_families = sorted(set(HARD_NEGATIVE_FAMILIES) - set(families))
    errors.extend(f"hard_negative_family_missing:{family}"
                  for family in missing_families)
    return {"ok": not errors, "errors": errors, "records": len(records),
            "label_counts": dict(labels), "hard_negative_counts": dict(families),
            "missing_hard_negative_families": missing_families}


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(
        encoding="utf-8").splitlines() if line.strip()]


def _model_blob_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_tree_sha256(root: Path) -> str:
    files = []
    for path in sorted((p for p in root.rglob("*")
                        if p.is_file() and p.name != "manifest.json"),
                       key=lambda item: item.relative_to(root).as_posix()):
        files.append({
            "path": path.relative_to(root).as_posix(),
            "size": path.stat().st_size,
            "sha256": _model_blob_sha256(path),
        })
    if not files:
        raise ValueError("cross-encoder model directory has no artifact files")
    return hashlib.sha256(_canonical(files).encode("utf-8")).hexdigest()


def verify_model_artifact(model_dir: str | Path, *, expected_model_id: str,
                          expected_sha256: str) -> dict:
    root = Path(model_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if str(manifest.get("model_id") or "") != str(expected_model_id):
        raise ValueError("finance NLI model_id mismatch")
    model_type = str(manifest.get("model_type") or "")
    if model_type == "sklearn_tfidf_logistic_baseline":
        actual = _model_blob_sha256(root / "model.joblib")
    elif model_type in {"huggingface_cross_encoder", "transformers_cross_encoder"}:
        actual = _model_tree_sha256(root)
    else:
        raise ValueError("unsupported finance NLI model_type")
    if manifest.get("model_sha256") != actual or expected_sha256 != actual:
        raise ValueError("finance NLI model artifact hash mismatch")
    if manifest.get("labels") != list(NLI_LABELS):
        raise ValueError("finance NLI model labels mismatch")
    return {"model_id": expected_model_id, "model_type": model_type,
            "model_sha256": actual, "manifest": manifest}


def train_sklearn_baseline(records: Sequence[Mapping[str, Any]], out_dir: str | Path,
                           *, min_per_label: int = 20,
                           min_per_hard_family: int = 5) -> dict:
    """Train an auditable baseline; not a substitute for held-out evaluation."""
    report = validate_training_records(records)
    if not report["ok"]:
        raise ValueError(f"invalid finance NLI dataset: {report['errors']}")
    if report["missing_hard_negative_families"]:
        raise ValueError("all hard-negative families are required")
    if any(report["label_counts"].get(label, 0) < min_per_label
           for label in NLI_LABELS):
        raise ValueError(f"each label needs at least {min_per_label} records")
    if any(report["hard_negative_counts"].get(family, 0) < min_per_hard_family
           for family in HARD_NEGATIVE_FAMILIES):
        raise ValueError(
            f"each hard-negative family needs at least {min_per_hard_family} records")
    import joblib
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.linear_model import LogisticRegression

    texts = [f"[PREMISE] {r['premise']}\n[HYPOTHESIS] {r['hypothesis']}"
             for r in records]
    labels = [str(r["label"]) for r in records]
    pipeline = Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1,
                                     sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                     min_df=1, sublinear_tf=True)),
        ])),
        ("classifier", LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=1729)),
    ])
    pipeline.fit(texts, labels)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    model_path = out / "model.joblib"
    joblib.dump(pipeline, model_path)
    dataset_sha = hashlib.sha256("\n".join(
        _canonical(dict(r)) for r in records).encode("utf-8")).hexdigest()
    manifest = {
        "schema": "certalpha-finance-nli-model-v1",
        "model_type": "sklearn_tfidf_logistic_baseline",
        "model_id": out.name,
        "model_sha256": _model_blob_sha256(model_path),
        "dataset_sha256": dataset_sha,
        "training_records": len(records),
        "label_counts": report["label_counts"],
        "hard_negative_counts": report["hard_negative_counts"],
        "labels": list(NLI_LABELS),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "claim_boundary": "baseline model output; deterministic rules and human review remain mandatory",
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def predict_sklearn_baseline(model_dir: str | Path, *, premise: str,
                             hypothesis: str) -> dict:
    import joblib

    root = Path(model_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    model_path = root / "model.joblib"
    verified = verify_model_artifact(
        root, expected_model_id=str(manifest.get("model_id") or ""),
        expected_sha256=str(manifest.get("model_sha256") or ""))
    actual = verified["model_sha256"]
    pipeline = joblib.load(model_path)
    text = f"[PREMISE] {premise}\n[HYPOTHESIS] {hypothesis}"
    probs = pipeline.predict_proba([text])[0]
    by_label = {str(label): float(score)
                for label, score in zip(pipeline.classes_, probs)}
    scores = {label: by_label.get(label, 0.0) for label in NLI_LABELS}
    label = max(scores, key=scores.get)
    return {
        "model_id": str(manifest["model_id"]),
        "model_sha256": actual,
        "label": label,
        "scores": scores,
        "premise_sha256": _sha256_text(premise),
        "hypothesis_sha256": _sha256_text(hypothesis),
    }


def predict_local_cross_encoder(model_dir: str | Path, *, premise: str,
                                hypothesis: str) -> dict:
    """Optional local Hugging Face backend; never downloads remote weights."""
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "local cross-encoder requires separately pinned torch and transformers") from exc
    root = Path(model_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("labels") != list(NLI_LABELS):
        raise ValueError("cross-encoder manifest label order mismatch")
    model_sha = _model_tree_sha256(root)
    if manifest.get("model_sha256") != model_sha:
        raise ValueError("cross-encoder model artifact hash mismatch")
    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(root), local_files_only=True)
    model.eval()
    encoded = tokenizer(premise, hypothesis, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = model(**encoded).logits[0]
    probs = torch.softmax(logits, dim=-1).cpu().tolist()
    scores = {label: float(score) for label, score in zip(NLI_LABELS, probs)}
    label = max(scores, key=scores.get)
    return {
        "model_id": str(manifest.get("model_id") or root.name),
        "model_sha256": model_sha, "label": label, "scores": scores,
        "premise_sha256": _sha256_text(premise),
        "hypothesis_sha256": _sha256_text(hypothesis),
    }


def verify_model_prediction(model_dir: str | Path, *, premise: str,
                            hypothesis: str, cited_output: Mapping[str, Any],
                            tolerance: float = 1e-7) -> dict:
    """Re-run the bound local model and reject fabricated stored probabilities."""
    root = Path(model_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    model_type = str(manifest.get("model_type") or "")
    if model_type == "sklearn_tfidf_logistic_baseline":
        actual = predict_sklearn_baseline(
            root, premise=premise, hypothesis=hypothesis)
    elif model_type in {"huggingface_cross_encoder", "transformers_cross_encoder"}:
        actual = predict_local_cross_encoder(
            root, premise=premise, hypothesis=hypothesis)
    else:
        raise ValueError("unsupported finance NLI model_type")
    for key in ("model_id", "model_sha256", "label", "premise_sha256",
                "hypothesis_sha256"):
        if cited_output.get(key) != actual.get(key):
            raise ValueError(f"finance NLI prediction {key} mismatch")
    cited_scores = cited_output.get("scores") or {}
    for label in NLI_LABELS:
        try:
            delta = abs(float(cited_scores[label]) - float(actual["scores"][label]))
        except (KeyError, TypeError, ValueError):
            raise ValueError("finance NLI prediction scores malformed") from None
        if delta > tolerance:
            raise ValueError(f"finance NLI prediction score mismatch: {label}")
    return actual


def evaluate_model(model_dir: str | Path, records: Sequence[Mapping[str, Any]], *,
                   backend: str = "sklearn") -> dict:
    """Evaluate on an explicitly supplied held-out set; never called by training."""
    if backend not in {"sklearn", "cross-encoder"}:
        raise ValueError("unsupported finance NLI backend")
    predictor = (predict_sklearn_baseline if backend == "sklearn"
                 else predict_local_cross_encoder)
    confusion = {truth: {pred: 0 for pred in NLI_LABELS}
                 for truth in NLI_LABELS}
    predictions = []
    for idx, record in enumerate(records):
        truth = str(record.get("label") or "")
        if truth not in NLI_LABELS:
            raise ValueError(f"evaluation record {idx} has invalid label")
        premise = str(record.get("premise") or "")
        hypothesis = str(record.get("hypothesis") or "")
        if not premise or not hypothesis:
            raise ValueError(f"evaluation record {idx} has empty text")
        output = predictor(model_dir, premise=premise, hypothesis=hypothesis)
        predicted = str(output["label"])
        confusion[truth][predicted] += 1
        predictions.append({"example_id": record.get("example_id"),
                            "truth": truth, "prediction": predicted,
                            "scores": output["scores"]})
    per_label = {}
    for label in NLI_LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[truth][label] for truth in NLI_LABELS if truth != label)
        fn = sum(confusion[label][pred] for pred in NLI_LABELS if pred != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        per_label[label] = {"precision": precision, "recall": recall,
                            "f1": f1, "support": sum(confusion[label].values())}
    dataset_sha = hashlib.sha256("\n".join(
        _canonical(dict(record)) for record in records).encode("utf-8")).hexdigest()
    return {
        "schema": "certalpha-finance-nli-evaluation-v1",
        "records": len(records), "dataset_sha256": dataset_sha,
        "group_ids_present": all(bool(record.get("paper_group_id"))
                                 for record in records),
        "confusion_matrix": confusion, "per_label": per_label,
        "macro_f1": sum(row["f1"] for row in per_label.values()) / len(NLI_LABELS),
        "entailed_precision": per_label["ENTAILED"]["precision"],
        "task_drift_recall": per_label["TASK_DRIFT"]["recall"],
        "task_drift_false_negative_rate": 1.0 - per_label["TASK_DRIFT"]["recall"],
        "predictions": predictions,
        "warning": ("No paper_group_id on some evaluation records; this output cannot prove "
                    "paper-level leakage control"),
    }


__all__ = [
    "NLI_LABELS", "HARD_NEGATIVE_FAMILIES", "deterministic_task_drift",
    "validate_model_output", "adjudicate_financial_nli",
    "validate_training_records", "read_jsonl", "train_sklearn_baseline",
    "predict_sklearn_baseline", "predict_local_cross_encoder",
    "verify_model_artifact", "verify_model_prediction",
    "evaluate_model",
]
