"""Train-only stability search and prospective-forward model freeze."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from certalpha.tsfresh_formula_dsl import (
    build_feature_registry, compile_feature_registry, evaluate_formula,
    validate_feature_registry,
)
from certalpha.tsfresh_stability_search import (
    InnerFold, StabilityObjectiveGASearch, StabilityRewardEvaluator,
    StabilityWeights,
)
from certalpha.search_evidence_journal import SearchEvidenceJournal, inspect_journal
from run_tsfresh_abcd_pilot import sha256_file, top_relevant, write_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = (ROOT / "profiles" / "pku_certalpha" /
                    "tsfresh_stability_search_v2.json")


def _canonical_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("schema") != "certalpha.tsfresh-stability-search/v1":
        raise RuntimeError("unsupported stability-search protocol")
    if protocol.get("status") != "REGISTERED_BEFORE_TRAINING_SEARCH":
        raise RuntimeError("stability-search protocol is not registered")
    if protocol["prospective_forward"]["status"] != "WAITING_FOR_NOT_YET_PRESENT_DATA":
        raise RuntimeError("prospective forward data must not be available during search")
    return protocol


def _fit_preprocessor(train: pd.DataFrame, *,
                      min_finite_share: float = 0.40) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric = train.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    finite_share = numeric.notna().mean()
    kept = finite_share[finite_share >= min_finite_share].index
    numeric = numeric.loc[:, kept]
    medians = numeric.median().fillna(0.0)
    filled = numeric.fillna(medians)
    means = filled.mean()
    std = filled.std(ddof=0)
    kept = std[std > 1e-12].index
    transformed = (filled[kept] - means[kept]) / std[kept]
    parameters = pd.DataFrame({
        "median": medians[kept], "mean": means[kept], "std": std[kept],
        "train_finite_share": finite_share[kept],
    })
    parameters.index.name = "feature"
    return transformed, parameters


def _transform_with_parameters(frame: pd.DataFrame,
                               parameters: pd.DataFrame) -> pd.DataFrame:
    names = parameters.index.tolist()
    numeric = frame.reindex(columns=names).apply(
        pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    filled = numeric.fillna(parameters["median"])
    return (filled - parameters["mean"]) / parameters["std"]


def _build_inner_splits(dates: pd.DatetimeIndex, calendar: pd.DatetimeIndex,
                        horizon: int) -> list[dict[str, Any]]:
    blocks = [pd.DatetimeIndex(block) for block in np.array_split(dates, 6)]
    positions = pd.Series(range(len(calendar)), index=calendar)
    splits: list[dict[str, Any]] = []
    for number in range(1, 6):
        validation = blocks[number]
        train = blocks[0].append(blocks[1:number])
        first_validation = int(positions.loc[validation[0]])
        purged = [date for date in train
                  if int(positions.loc[date]) + horizon >= first_validation]
        train = train.difference(pd.DatetimeIndex(purged))
        splits.append({
            "fold_id": f"inner_{number}",
            "train_dates": train,
            "validation_dates": validation,
            "purged_dates": pd.DatetimeIndex(purged),
        })
    return splits


def _panel_values(frame: pd.DataFrame, samples: pd.DataFrame) -> pd.Series:
    rows = pd.Index(frame.index).get_indexer(pd.DatetimeIndex(samples["asof"]))
    cols = pd.Index(frame.columns.astype(str)).get_indexer(
        samples["security_id"].astype(str))
    if (rows < 0).any() or (cols < 0).any():
        raise RuntimeError("sample map cannot align to the development close panel")
    return pd.Series(frame.to_numpy()[rows, cols], index=samples.index, dtype=float)


def _behavior_rank(values: pd.Series, dates: pd.Series) -> pd.Series:
    return values.groupby(dates).rank(method="average", pct=True)


def _freeze_ridge(name: str, x: pd.DataFrame, y: pd.Series,
                  alpha: float) -> dict[str, Any]:
    model = Ridge(alpha=float(alpha), fit_intercept=True)
    model.fit(x.to_numpy(dtype=float), y.to_numpy(dtype=float))
    return {
        "name": name,
        "model_type": "Ridge",
        "alpha": float(alpha),
        "fit_intercept": True,
        "feature_names": list(x.columns),
        "coefficients": [float(value) for value in model.coef_],
        "intercept": float(model.intercept_),
        "training_sample_count": int(len(x)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--legacy-v1", action="store_true",
                        help="Explicitly reproduce the legacy V1 method in a new directory")
    args = parser.parse_args()
    schema = json.loads(Path(args.protocol).read_text(encoding="utf-8")).get("schema")
    if schema == "certalpha.tsfresh-stability-search/v2":
        if args.legacy_v1:
            raise RuntimeError("--legacy-v1 cannot be combined with a V2 protocol")
        from run_tsfresh_stability_search_v2 import run
        return run(Path(args.out), Path(args.protocol))
    if not args.legacy_v1:
        raise RuntimeError("Legacy V1 requires --legacy-v1; new searches must use V2")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    protocol_path = Path(args.protocol).resolve()
    protocol = _load_protocol(protocol_path)
    run_id = "exploratory_" + uuid.uuid4().hex
    inputs = protocol["development_inputs"]

    paths = {
        "feature_matrix": ROOT / inputs["feature_matrix"],
        "sample_map": ROOT / inputs["sample_map"],
        "feature_registry": ROOT / inputs["feature_registry"],
        "label_source": ROOT / inputs["label_source"],
    }
    forbidden_names = set(inputs["prior_outer_result_files_forbidden"])
    if any(path.name in forbidden_names for path in paths.values()):
        raise RuntimeError("a prior outer-result file entered the allowlist")
    prereg = {
        "run_created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_scope": "exploratory_development_new_run",
        "run_id": run_id,
        "historical_registration_timestamp_not_recertified": True,
        "protocol": protocol,
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "runner_sha256": sha256_file(Path(__file__)),
        "stability_module_sha256": sha256_file(
            ROOT / "certalpha" / "tsfresh_stability_search.py"),
        "dsl_module_sha256": sha256_file(
            ROOT / "certalpha" / "tsfresh_formula_dsl.py"),
        "journal_module_sha256": sha256_file(ROOT / "certalpha" / "search_evidence_journal.py"),
        "allowed_input_files": {
            key: {"path": str(path), "sha256": sha256_file(path)}
            for key, path in paths.items()
        },
        "forbidden_prior_outer_result_basenames": sorted(forbidden_names),
        "prior_outer_result_files_read": False,
        "prospective_forward_values_read": False,
        "written_before_training_data_load": True,
    }
    write_json(out / "00_preregistration_snapshot.json", prereg)
    journal = SearchEvidenceJournal(out / "search_evidence.jsonl", binding=prereg)

    features = pd.read_parquet(paths["feature_matrix"])
    sample_map = pd.read_parquet(paths["sample_map"])
    registry_doc = json.loads(paths["feature_registry"].read_text(encoding="utf-8"))
    validate_feature_registry(registry_doc)
    registry = compile_feature_registry(registry_doc)
    close = pd.read_parquet(paths["label_source"])
    if not features.index.equals(sample_map.index):
        raise RuntimeError("feature matrix and sample map indexes differ")
    if features.shape != (int(inputs["expected_sample_count"]),
                          int(inputs["expected_feature_count"])):
        raise RuntimeError(f"development feature shape drift: {features.shape}")
    if sample_map["asof"].nunique() != int(inputs["expected_asof_date_count"]):
        raise RuntimeError("development as-of date count drift")
    observed_range = [str(pd.Timestamp(sample_map["asof"].min()).date()),
                      str(pd.Timestamp(sample_map["asof"].max()).date())]
    if observed_range != inputs["date_range"]:
        raise RuntimeError(f"development date range drift: {observed_range}")

    horizon = int(protocol["label"]["horizon_trading_sessions"])
    target_panel = close.shift(-horizon).div(close).sub(1.0)
    target = _panel_values(target_panel, sample_map)
    valid = target.notna()
    minimum = int(protocol["label"]["minimum_stocks_per_date"])
    per_date = sample_map.loc[valid, "asof"].value_counts()
    kept_dates = pd.DatetimeIndex(per_date[per_date >= minimum].index).sort_values()
    valid &= sample_map["asof"].isin(kept_dates)
    features, sample_map, target = features.loc[valid], sample_map.loc[valid], target.loc[valid]
    calendar = pd.DatetimeIndex(close.index)
    splits = _build_inner_splits(kept_dates, calendar, horizon)

    fold_objects: list[InnerFold] = []
    fold_manifests: list[dict[str, Any]] = []
    stable_columns: set[str] | None = None
    for split in splits:
        train_ids = sample_map.index[sample_map["asof"].isin(split["train_dates"])]
        validation_ids = sample_map.index[
            sample_map["asof"].isin(split["validation_dates"])]
        train_transformed, parameters = _fit_preprocessor(features.loc[train_ids])
        validation_transformed = _transform_with_parameters(
            features.loc[validation_ids], parameters)
        current = set(validation_transformed.columns)
        stable_columns = current if stable_columns is None else stable_columns & current
        validation_dates = pd.Series(
            sample_map.loc[validation_ids, "asof"], index=validation_ids)
        fold_objects.append(InnerFold(
            fold_id=split["fold_id"],
            validation_features=validation_transformed,
            validation_target=target.loc[validation_ids],
            validation_dates=validation_dates,
            purged_train_dates=tuple(str(date.date()) for date in split["purged_dates"]),
        ))
        fold_manifests.append({
            "fold_id": split["fold_id"],
            "train_date_range": [str(split["train_dates"].min().date()),
                                 str(split["train_dates"].max().date())],
            "validation_date_range": [str(split["validation_dates"].min().date()),
                                      str(split["validation_dates"].max().date())],
            "train_date_count": int(len(split["train_dates"])),
            "validation_date_count": int(len(split["validation_dates"])),
            "train_sample_count": int(len(train_ids)),
            "validation_sample_count": int(len(validation_ids)),
            "purged_dates": [str(date.date()) for date in split["purged_dates"]],
            "preprocessing_parameter_count": int(len(parameters)),
        })
    stable_names = sorted(stable_columns or set())
    inverse = registry.name_aliases
    leaf_aliases = [inverse[name] for name in stable_names if name in inverse]
    if len(leaf_aliases) < 100:
        raise RuntimeError(f"too few fold-stable tsfresh leaves: {len(leaf_aliases)}")

    # Historical V1 interpretation only. V2 constructs every weight directly
    # from validated numeric protocol fields in its separate runner.
    weights = StabilityWeights(
        worst_gap=0.50, fold_std=0.25,
        complexity_per_extra_node=0.001,
        redundancy_above_threshold=0.02,
        missing_share=0.05, redundancy_threshold=0.85,
    )
    dsl_cfg, ga_cfg = protocol["dsl"], protocol["ga"]
    evaluator = StabilityRewardEvaluator(
        fold_objects, registry, weights=weights,
        max_depth=int(dsl_cfg["max_depth"]),
        max_leaves=int(dsl_cfg["max_leaves"]),
    )
    seed_runs: list[dict[str, Any]] = []
    selected_by_hash: dict[str, dict[str, Any]] = {}
    if len(set(ga_cfg["seeds"])) != len(ga_cfg["seeds"]):
        raise RuntimeError("seed identities must be unique within one search journal")
    for seed in ga_cfg["seeds"]:
        search = StabilityObjectiveGASearch(
            evaluator, leaf_aliases=leaf_aliases,
            population=int(ga_cfg["population"]),
            generations=int(ga_cfg["generations"]), seed=int(seed),
            max_output=int(ga_cfg["per_seed_selected"]),
            tournament=int(ga_cfg["tournament"]),
            journal=journal,
        )
        result = search.run()
        seed_runs.append({"seed": seed, "result": result,
                          "attempts": search.attempts})
        for row in result["selected"]:
            old = selected_by_hash.get(row["ast_hash"])
            if old is None or row["reward"] > old["reward"]:
                selected_by_hash[row["ast_hash"]] = row

    full_features, raw_parameters = _fit_preprocessor(features)
    full_dates = pd.Series(sample_map["asof"], index=sample_map.index)
    candidates = sorted(selected_by_hash.values(), key=lambda row: (
        -row["reward"], row["canonical_expression"]))
    final_rows: list[dict[str, Any]] = []
    final_behavior: list[pd.Series] = []
    threshold = float(ga_cfg["post_search_behavior_dedup_max_abs_spearman"])
    for row in candidates:
        values = evaluate_formula(
            row["expression"], full_features, full_dates, registry,
            max_depth=int(dsl_cfg["max_depth"]),
            max_leaves=int(dsl_cfg["max_leaves"])) * int(row["direction"])
        behavior = _behavior_rank(values, full_dates)
        max_existing = max(
            (abs(float(behavior.corr(old, method="spearman")))
             for old in final_behavior), default=0.0)
        if math.isfinite(max_existing) and max_existing > threshold:
            continue
        frozen = dict(row)
        frozen["frozen_direction_applied"] = True
        frozen["max_abs_behavior_corr_to_earlier_selected"] = max_existing
        final_rows.append(frozen)
        final_behavior.append(behavior)
        if len(final_rows) >= int(ga_cfg["final_formula_limit"]):
            break
    if not final_rows:
        raise RuntimeError("stability search produced no nonredundant formulas")
    selected_hashes = {row["ast_hash"] for row in final_rows}
    journal.append("SELECTION", {"stage": "cross_seed_behavior_dedup",
        "decisions": [{"ast_hash": row["ast_hash"],
            "selected": row["ast_hash"] in selected_hashes,
            "reason": "reward_order_behavior_threshold_and_final_limit"} for row in candidates]})
    journal.close()
    write_json(out / "search_statistical_input_status.json", inspect_journal(out / "search_evidence.jsonl"))

    direct_names = top_relevant(full_features, target, limit=250)
    formula_raw = pd.DataFrame({
        f"dsl::{row['ast_hash'][:16]}": evaluate_formula(
            row["expression"], full_features, full_dates, registry,
            max_depth=int(dsl_cfg["max_depth"]),
            max_leaves=int(dsl_cfg["max_leaves"])) * int(row["direction"])
        for row in final_rows
    }, index=full_features.index)
    formula_features, formula_parameters = _fit_preprocessor(formula_raw)
    baseline_x = full_features[direct_names]
    candidate_x = pd.concat([baseline_x, formula_features], axis=1)
    alpha = 10.0
    model_bundle = {
        "schema": "certalpha.tsfresh-stability-frozen-models/v1",
        "model_version": protocol["model_version"],
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "development_date_range": observed_range,
        "target": protocol["label"]["definition"],
        "raw_registry_sha256": registry.registry_sha256,
        "baseline": _freeze_ridge("T_DIRECT_FROZEN", baseline_x, target, alpha),
        "candidate": _freeze_ridge("T_STABLE_DSL_GA_FROZEN", candidate_x, target, alpha),
        "selected_formulas": final_rows,
        "prospective_forward_values_read": False,
        "prior_outer_result_files_read": False,
    }
    raw_parameters.to_parquet(out / "raw_preprocessing.parquet")
    formula_parameters.to_parquet(out / "formula_preprocessing.parquet")
    write_json(out / "inner_fold_manifest.json", fold_manifests)
    write_json(out / "ga_search_audit.json", seed_runs)
    write_json(out / "candidate_shortlist.json", {
        "schema": "certalpha.tsfresh-stability-shortlist/v1",
        "model_version": protocol["model_version"],
        "formula_count": len(final_rows),
        "formulas": final_rows,
        "selection_scope": "development inner Purged-CV only",
        "prior_outer_result_files_read": False,
        "prospective_forward_values_read": False,
    })
    write_json(out / "frozen_model_bundle.json", model_bundle)
    write_json(out / "training_access_log.json", {
        "schema": "certalpha.training-access-log/v1",
        "opened_files": [{"role": role, "path": str(path),
                          "sha256": sha256_file(path)}
                         for role, path in paths.items()],
        "forbidden_basenames": sorted(forbidden_names),
        "forbidden_files_opened": [],
        "prospective_forward_values_opened": False,
    })

    artifact_names = [
        "00_preregistration_snapshot.json", "raw_preprocessing.parquet",
        "formula_preprocessing.parquet", "inner_fold_manifest.json",
        "ga_search_audit.json", "candidate_shortlist.json",
        "frozen_model_bundle.json", "training_access_log.json",
        "search_evidence.jsonl", "search_statistical_input_status.json",
    ]
    hashes = {name: sha256_file(out / name) for name in artifact_names}
    forward_contract_core = {
        "schema": "certalpha.prospective-forward-contract/v1",
        "contract_id": run_id + "_unregistered_proposal",
        "status": "NOT_REGISTERED_EXPLORATORY_PROPOSAL",
        "requires_new_unseen_interval_and_separate_registration": True,
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": protocol["model_version"],
        "training_protocol_sha256": sha256_file(protocol_path),
        "candidate_shortlist_sha256": hashes["candidate_shortlist.json"],
        "frozen_model_bundle_sha256": hashes["frozen_model_bundle.json"],
        "raw_preprocessing_sha256": hashes["raw_preprocessing.parquet"],
        "formula_preprocessing_sha256": hashes["formula_preprocessing.parquet"],
        "forward_interval": protocol["prospective_forward"],
        "acceptance": protocol["forward_acceptance"],
        "one_shot": True,
        "result_feedback_to_frozen_model": False,
        "current_result": "NOT_EVALUATED",
        "authorized_claim_now": "stability-aware candidate and models are frozen",
        "prohibited_claims_now": [
            "factor-selection model is effective", "independent forward validation passed",
            "sealed holdout passed", "cost-adjusted profitability", "Point-in-Time completeness",
        ],
    }
    forward_contract = dict(forward_contract_core)
    forward_contract["contract_sha256"] = _canonical_hash(forward_contract_core)
    write_json(out / "prospective_forward_contract_proposal.json", forward_contract)
    hashes["prospective_forward_contract_proposal.json"] = sha256_file(
        out / "prospective_forward_contract_proposal.json")
    write_json(out / "artifact_hashes.json", hashes)
    report = {
        "schema": "certalpha.tsfresh-stability-training-report/v1",
        "status": "EXPLORATORY_MODEL_FROZEN_FORWARD_NOT_REGISTERED",
        "run_id": run_id,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": sys.version, "platform": platform.platform()},
        "development": {
            "date_range": observed_range,
            "sample_count": int(len(features)),
            "asof_date_count": int(sample_map["asof"].nunique()),
            "raw_feature_count": int(features.shape[1]),
            "fold_stable_leaf_count": len(leaf_aliases),
        },
        "search": {
            "seed_count": len(seed_runs),
            "proposal_attempt_count": sum(
                run["result"]["proposal_attempt_count"] for run in seed_runs),
            "evaluated_attempt_count": sum(
                run["result"]["evaluated_attempt_count"] for run in seed_runs),
            "engineering_rejection_count": sum(
                run["result"]["engineering_rejection_count"] for run in seed_runs),
            "final_formula_count": len(final_rows),
            "best_reward": max(row["reward"] for row in final_rows),
            "best_mean_inner_rankic": max(row["mean_rankic"] for row in final_rows),
            "worst_inner_fold_of_selected": min(
                row["worst_fold_rankic"] for row in final_rows),
        },
        "frozen_models": {
            "baseline_feature_count": len(baseline_x.columns),
            "candidate_feature_count": len(candidate_x.columns),
        },
        "isolation": {
            "prior_outer_result_files_read": False,
            "existing_consumed_holdout_read": False,
            "prospective_forward_values_read": False,
        },
        "forward_contract": {
            "status": forward_contract["status"],
            "contract_sha256": forward_contract["contract_sha256"],
            "minimum_signal_dates": protocol["prospective_forward"]["minimum_signal_dates"],
        },
        "authorized_claim": "A stability-aware candidate and both comparison models were frozen using development inner folds only.",
        "prohibited_claims": forward_contract["prohibited_claims_now"],
    }
    write_json(out / "training_report.json", report)
    hashes["training_report.json"] = sha256_file(out / "training_report.json")
    write_json(out / "artifact_hashes.json", hashes)
    print(json.dumps({
        "status": report["status"], "search": report["search"],
        "forward_contract": report["forward_contract"],
        "training_report_sha256": hashes["training_report.json"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
