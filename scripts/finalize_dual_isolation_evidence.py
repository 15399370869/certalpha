#!/usr/bin/env python3
"""Independently combine the eight required isolation evidence items.

The resulting certificate promotes only the *isolation execution* status.  It
does not promote economic effectiveness, cost-adjusted returns or holdout
success.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from certalpha import pku_data as tm  # noqa: E402
from certalpha.dual_isolation import (  # noqa: E402
    build_candidate_factor_layer,
    content_hash,
    require_model_isolation_validated,
    validate_dual_isolation_manifest,
)
from verify_dual_isolation_model import verify as verify_stock_model  # noqa: E402

DEFAULT_MECHANISM = REPO / "certalpha_runs" / "dual_isolation" / "dual_isolation_manifest.json"
DEFAULT_SPLIT = REPO / "certalpha_runs" / "dual_isolation" / "split_manifest.json"
DEFAULT_CANDIDATE_RUN = REPO / "certalpha_runs" / "dual_isolation_candidate" / "candidate_v1_20261023"
DEFAULT_STOCK_RUN = REPO / "certalpha_runs" / "dual_isolation_model" / "ridge_v2_20261023"
DEFAULT_MODEL_PROTOCOL = REPO / "profiles" / "pku_certalpha" / "dual_isolation_model_protocol_v1_1.json"
DEFAULT_OUT = REPO / "certalpha_runs" / "dual_isolation" / "model_isolation_validation_certificate.json"
DEFAULT_CALENDAR_PANEL = REPO / "data" / "pku_csmar_after_close_v1" / "panel_train" / "close.parquet"


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_self_hash(doc: dict[str, Any], field: str, label: str) -> None:
    body = {k: v for k, v in doc.items() if k != field}
    require(doc.get(field) == content_hash(body), f"{label} self-hash mismatch")


def write_json(path: Path, value: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mechanism", type=Path, default=DEFAULT_MECHANISM)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--candidate-run", type=Path, default=DEFAULT_CANDIDATE_RUN)
    parser.add_argument("--stock-run", type=Path, default=DEFAULT_STOCK_RUN)
    parser.add_argument("--model-protocol", type=Path, default=DEFAULT_MODEL_PROTOCOL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    from certalpha.dual_isolation import RETIRED_REASON
    if RETIRED_REASON:
        parser.error(RETIRED_REASON)

    mechanism = json.loads(args.mechanism.read_text(encoding="utf-8"))
    candidate_ledger = args.candidate_run / "candidate_ledger.jsonl"
    records = load_jsonl(candidate_ledger)
    # Deterministic mechanism rebuild uses the same full calendar source as the
    # split builder.  The model executor itself remains restricted to the v6
    # development-only adapter and never reads holdout values.
    calendar_panel = pd.read_parquet(DEFAULT_CALENDAR_PANEL)
    calendar = [d.date().isoformat() for d in calendar_panel.index]
    validate_dual_isolation_manifest(
        mechanism,
        calendar,
        holdout_start="2023-08-08",
        candidate_records=records,
    )
    candidate_layer = build_candidate_factor_layer(records)
    require(candidate_layer["layer_sha256"] == mechanism["candidate_factor_layer"]["layer_sha256"],
            "candidate layer does not match mechanism manifest")
    require(candidate_layer["status"] == "built", "candidate layer was not built")
    require(candidate_layer["n_training"] > 0 and candidate_layer["n_validation"] > 0,
            "candidate isolation produced an empty side")

    candidate_run_manifest = json.loads(
        (args.candidate_run / "run_manifest.json").read_text(encoding="utf-8")
    )
    verify_self_hash(candidate_run_manifest, "manifest_sha256", "candidate run manifest")
    for entry in candidate_run_manifest["artifacts"]:
        path = args.candidate_run / entry["rel"]
        require(path.is_file(), f"candidate artifact missing: {entry['rel']}")
        require(path.stat().st_size == int(entry["bytes"]),
                f"candidate artifact byte mismatch: {entry['rel']}")
        require(sha_file(path) == entry["sha256"],
                f"candidate artifact hash mismatch: {entry['rel']}")
    require(candidate_run_manifest["candidate_ledger_sha256"] == sha_file(candidate_ledger),
            "candidate ledger hash mismatch")
    require(candidate_run_manifest["candidate_layer_sha256"] == candidate_layer["layer_sha256"],
            "candidate run layer binding mismatch")

    candidate_cert_path = args.candidate_run / "candidate_model_isolation_certificate.json"
    candidate_cert = json.loads(candidate_cert_path.read_text(encoding="utf-8"))
    verify_self_hash(candidate_cert, "certificate_sha256", "candidate certificate")
    require(candidate_cert["status"] == "CANDIDATE_MODEL_ISOLATION_VALIDATED",
            "candidate model isolation certificate not validated")
    require(candidate_cert["candidate_layer_sha256"] == candidate_layer["layer_sha256"],
            "candidate certificate layer binding mismatch")
    require(candidate_cert["training_labels_ready_before_validation_creation"] is True,
            "candidate labels were not mature before validation campaign")
    require(candidate_cert["feature_scaler_fit_on_training_candidates_only"] is True,
            "candidate preprocessing was not fit on training candidates only")
    predictions = pd.read_parquet(args.candidate_run / "candidate_model_predictions.parquet")
    require(list(predictions["candidate_id"]) == candidate_layer["validation_candidate_ids"],
            "candidate predictions are not bound to the validation IDs")
    train_components = {
        candidate_layer["component_assignments"][cid]
        for cid in candidate_layer["training_candidate_ids"]
    }
    validation_components = {
        candidate_layer["component_assignments"][cid]
        for cid in candidate_layer["validation_candidate_ids"]
    }
    require(train_components.isdisjoint(validation_components),
            "candidate parent/similarity components cross train and validation")

    stock_cert = verify_stock_model(args.stock_run, args.split_manifest, args.model_protocol)
    require(stock_cert["status"] == "STOCK_DATE_MODEL_ISOLATION_VALIDATED",
            "stock-date model isolation did not validate")
    holdout_log = json.loads(
        (args.mechanism.parent / "holdout_access_log.json").read_text(encoding="utf-8")
    )
    require(holdout_log["status"] == "sealed_unopened" and holdout_log["access_count"] == 0,
            "sealed holdout access log is not clean")
    require(stock_cert["holdout"]["access_count"] == 0 and stock_cert["holdout"]["opened"] is False,
            "stock execution opened holdout")

    items = [
        {
            "item": 1,
            "name": "candidate_factor_layer.status=built",
            "status": "PASS",
            "evidence": {
                "layer_sha256": candidate_layer["layer_sha256"],
                "n_training": candidate_layer["n_training"],
                "n_validation": candidate_layer["n_validation"],
                "n_parent_similarity_purged": candidate_layer["n_semantic_parent_purged"],
                "candidate_certificate_sha256": candidate_cert["certificate_sha256"],
            },
        },
        {
            "item": 2,
            "name": "fold_local_preprocessing_fit_manifests",
            "status": "PASS",
            "evidence": "preprocessing_fit_manifest.json bound to all four outer train-date hashes",
        },
        {
            "item": 3,
            "name": "train_only_parameter_selection_bound_to_inner_split_ids",
            "status": "PASS",
            "evidence": {
                "outer_inner_alpha_evaluations": stock_cert["verified_counts"][
                    "inner_alpha_evaluations"
                ],
                "cpcv_train_only_inner_splits": stock_cert["verified_counts"][
                    "cpcv_train_only_inner_splits"
                ],
                "cpcv_train_only_alpha_evaluations": stock_cert["verified_counts"][
                    "cpcv_train_only_alpha_evaluations"
                ],
            },
        },
        {
            "item": 4,
            "name": "outer_predictions_bound_to_outer_split_ids",
            "status": "PASS",
            "evidence": stock_cert["verified_counts"]["outer_splits"],
        },
        {
            "item": 5,
            "name": "cpcv_predictions_bound_to_all_28_split_ids",
            "status": "PASS",
            "evidence": stock_cert["verified_counts"]["cpcv_splits"],
        },
        {
            "item": 6,
            "name": "cpcv_path_metrics_bound_to_all_7_path_ids",
            "status": "PASS",
            "evidence": stock_cert["verified_counts"]["cpcv_paths"],
        },
        {
            "item": 7,
            "name": "execution_code_data_protocol_hashes",
            "status": "PASS",
            "evidence": {
                "stock_certificate_sha256": stock_cert["certificate_sha256"],
                "data_manifest_sha256": stock_cert["data_manifest_sha256"],
                "protocol_sha256": stock_cert["protocol_sha256"],
                "split_manifest_sha256": stock_cert["split_manifest_sha256"],
            },
        },
        {
            "item": 8,
            "name": "zero_development_access_to_sealed_holdout",
            "status": "PASS",
            "evidence": {"status": "sealed_unopened", "access_count": 0},
        },
    ]
    certificate = {
        "schema_version": "certalpha.model-isolation-promotion-certificate/v1",
        "status": "MODEL_ISOLATION_VALIDATED",
        "mechanism_manifest_sha256": mechanism["manifest_sha256"],
        "mechanism_manifest_file_sha256": sha_file(args.mechanism),
        "stock_date_certificate_sha256": stock_cert["certificate_sha256"],
        "candidate_certificate_sha256": candidate_cert["certificate_sha256"],
        "verification_code_sha256": sha_file(Path(__file__)),
        "eight_evidence_items": items,
        "isolation_evidence_eligible": True,
        "active_model_effect_evidence_eligible": False,
        "effectiveness_status": "NOT_ESTABLISHED",
        "candidate_model_observed_result": {
            "correlation": candidate_cert["validation_metrics"]["correlation"],
            "rmse": candidate_cert["validation_metrics"]["rmse"],
            "interpretation": (
                "The small candidate-model validation correlation is negative. Isolation passed, "
                "but candidate-quality prediction effectiveness did not."
            ),
        },
        "claim_boundary": (
            "All eight isolation evidence items passed. Each CPCV split selected alpha only from "
            "its own six training groups. This proves execution isolation for the registered "
            "Ridge baseline and candidate pilot only. It does not prove superior model "
            "quality, candidate-selection effectiveness, costs, capacity, Point-in-Time source "
            "correctness or sealed-holdout success."
        ),
    }
    certificate["certificate_sha256"] = content_hash(certificate)
    require_model_isolation_validated(mechanism, certificate)
    write_json(args.out, certificate)
    write_json(args.out.parent / "model_evidence_status.json", {
        "schema_version": "certalpha.model-evidence-status/v1",
        "mechanism_status": "MECHANISM_READY",
        "model_validation_status": "MODEL_ISOLATION_VALIDATED",
        "overall_status": "MODEL_VALIDATED",
        "isolation_evidence_eligible": True,
        "active_model_effect_evidence_eligible": False,
        "effectiveness_status": "NOT_ESTABLISHED",
        "promotion_certificate": args.out.name,
        "promotion_certificate_sha256": certificate["certificate_sha256"],
    })
    print(json.dumps({
        "status": certificate["status"],
        "certificate": str(args.out),
        "certificate_sha256": certificate["certificate_sha256"],
        "eight_items_passed": 8,
        "active_model_effect_evidence_eligible": False,
        "effectiveness_status": "NOT_ESTABLISHED",
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
