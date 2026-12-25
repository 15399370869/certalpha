"""Run the registered post-ABC tsfresh restricted-formula contrast."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from certalpha.tsfresh_abcd import build_causal_windows, extract_tsfresh_features, load_protocol
from certalpha.tsfresh_formula_dsl import (
    RestrictedFormulaGASearch, build_feature_registry, compile_feature_registry,
    evaluate_formulas, identity_formula_frame, name_to_alias, parse_formula,
)
from run_tsfresh_abcd_pilot import (
    aggregate, fit_transform, make_walk_forward_folds, panel_values,
    score_arm, sha256_file, top_relevant, write_json,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (ROOT / "profiles" / "pku_certalpha" /
                  "tsfresh_formula_contrast_v1.json")


def _finite(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(float(value)) else float(value)


def _max_abs(left: pd.DataFrame | pd.Series,
             right: pd.DataFrame | pd.Series) -> float:
    values = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    return float(np.nanmax(np.abs(values))) if values.size else 0.0


def _load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema") != "certalpha.tsfresh-formula-contrast/v1":
        raise RuntimeError("unsupported tsfresh formula contrast schema")
    if config.get("status") != "REGISTERED_BEFORE_EXECUTION":
        raise RuntimeError("formula contrast must be registered before execution")
    if config.get("classification") != "POST_ABC_EXPLORATORY":
        raise RuntimeError("formula contrast classification must remain exploratory")
    if config.get("data", {}).get("sealed_holdout_access_allowed") is not False:
        raise RuntimeError("sealed holdout access must be disabled")
    if config.get("dsl", {}).get("production_ohlcva_dsl_modified") is not False:
        raise RuntimeError("this experiment must not widen the OHLCVA DSL")
    return config


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--n-jobs", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    config_path = Path(args.config).resolve()
    config = _load_config(config_path)
    if int(args.n_jobs) != int(config["tsfresh"]["n_jobs"]):
        raise RuntimeError("--n-jobs must equal the registered tsfresh.n_jobs value")
    data_root = ROOT / config["data"]["root"]
    prior_report_path = ROOT / config["parent_pilot"]["report"]
    if sha256_file(prior_report_path) != config["parent_pilot"]["report_sha256"]:
        raise RuntimeError("parent A/B/C report hash changed")
    protocol = load_protocol()

    prereg = {
        "config": config,
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "runner_sha256": sha256_file(Path(__file__)),
        "dsl_module_sha256": sha256_file(ROOT / "certalpha" / "tsfresh_formula_dsl.py"),
        "tsfresh_module_sha256": sha256_file(ROOT / "certalpha" / "tsfresh_abcd.py"),
        "data_manifest_file_sha256": sha256_file(data_root / "manifest.json"),
        "feature_manifest_file_sha256": sha256_file(data_root / "feature_manifest.json"),
        "parent_report_sha256": sha256_file(prior_report_path),
        "registered_runtime": {"n_jobs": int(args.n_jobs)},
        "sealed_holdout_accessed": False,
        "written_before_data_load": True,
    }
    write_json(out / "00_preregistration_snapshot.json", prereg)

    sample_cfg = config["data"]
    pool = json.loads((ROOT / sample_cfg["universe_source"]).read_text(encoding="utf-8"))
    requested = [str(code).split(".")[0]
                 for code in pool["stocks"][:int(sample_cfg["security_count"])]]
    panel_names = ("close", "high", "low", "volume", "amount")
    panels = {name: pd.read_parquet(data_root / "panel_train" / f"{name}.parquet")
              for name in panel_names}
    available = [code for code in requested if code in panels["close"].columns]
    if len(available) != int(sample_cfg["security_count"]):
        raise RuntimeError(f"frozen pool coverage mismatch: {len(available)}")
    panels = {name: frame.loc[:, available] for name, frame in panels.items()}
    calendar = pd.DatetimeIndex(panels["close"].index)
    eligible = calendar[(calendar >= pd.Timestamp(sample_cfg["start"]))
                        & (calendar <= pd.Timestamp(sample_cfg["end"]))]
    asof_dates = eligible[::int(sample_cfg["asof_stride_sessions"])]
    long, sample_map = build_causal_windows(
        panels, asof_dates=asof_dates,
        lookback=int(sample_cfg["window_sessions"]),
        minimum_observations=int(sample_cfg["minimum_observations"]),
    )

    extraction_started = time.perf_counter()
    tsfresh_features = extract_tsfresh_features(long, protocol=protocol,
                                                n_jobs=int(args.n_jobs))
    extraction_seconds = time.perf_counter() - extraction_started
    expected_count = int(config["tsfresh"]["expected_extracted_feature_count"])
    if tsfresh_features.shape[1] != expected_count:
        raise RuntimeError(
            f"tsfresh feature count drift: {tsfresh_features.shape[1]} != {expected_count}")
    tsfresh_features.to_parquet(out / "tsfresh_features_unfiltered.parquet")
    registry = build_feature_registry(tsfresh_features.columns)
    write_json(out / "feature_registry.json", registry)
    compiled_registry = compile_feature_registry(registry)
    sample_map = sample_map.loc[tsfresh_features.index]

    horizon = int(sample_cfg["forward_return_horizon_sessions"])
    target_panel = panels["close"].shift(-horizon).div(panels["close"]).sub(1.0)
    target = panel_values(target_panel, sample_map)
    valid = target.notna()
    per_date = sample_map.loc[valid, "asof"].value_counts()
    kept_dates = pd.DatetimeIndex(
        per_date[per_date >= int(sample_cfg["minimum_cross_section"])].index).sort_values()
    valid &= sample_map["asof"].isin(kept_dates)
    sample_map = sample_map.loc[valid]
    target = target.loc[valid]
    tsfresh_features = tsfresh_features.loc[valid]
    date_positions = pd.Series(range(len(calendar)), index=calendar)
    folds = make_walk_forward_folds(kept_dates, date_positions, horizon)

    # Persist the expensive unsupervised matrix so the experiment can be audited
    # without repeating extraction.  It contains no target column.
    tsfresh_features.to_parquet(out / "tsfresh_features.parquet")
    sample_map.to_parquet(out / "sample_map.parquet")

    dsl_cfg, ga_cfg = config["dsl"], config["ga"]
    alpha = float(config["model"]["alpha"])
    arm_rows: dict[str, list[dict[str, Any]]] = {
        "T_DIRECT": [], "T_ALIAS_IDENTITY": [], "T_DSL_GA": []}
    prediction_rows: list[pd.DataFrame] = []
    fold_details: list[dict[str, Any]] = []
    ga_audits: list[dict[str, Any]] = []
    identity_feature_max = 0.0
    identity_prediction_max = 0.0

    inverse = name_to_alias(compiled_registry)
    for fold in folds:
        train_mask = sample_map["asof"].isin(fold["train_dates"])
        test_mask = sample_map["asof"].isin(fold["test_dates"])
        train_ids, test_ids = sample_map.index[train_mask], sample_map.index[test_mask]
        y_train, y_test = target.loc[train_ids], target.loc[test_ids]
        dates_train = pd.Series(sample_map.loc[train_ids, "asof"], index=train_ids)
        dates_test = pd.Series(sample_map.loc[test_ids, "asof"], index=test_ids)

        all_train, all_test, filter_audit = fit_transform(
            tsfresh_features.loc[train_ids], tsfresh_features.loc[test_ids])
        selected_names = top_relevant(all_train, y_train, limit=250)
        direct_train, direct_test = all_train[selected_names], all_test[selected_names]
        alias_train, identity_expressions = identity_formula_frame(
            selected_names, all_train, dates_train, compiled_registry)
        alias_test, _ = identity_formula_frame(
            selected_names, all_test, dates_test, compiled_registry)
        train_identity_diff = _max_abs(direct_train, alias_train)
        test_identity_diff = _max_abs(direct_test, alias_test)
        identity_feature_max = max(identity_feature_max,
                                   train_identity_diff, test_identity_diff)
        if identity_feature_max > float(dsl_cfg["identity_gate_feature_tolerance"]):
            raise RuntimeError("tsfresh alias identity feature gate failed")

        direct_metrics, direct_prediction = score_arm(
            "T_DIRECT", direct_train, direct_test, y_train, y_test,
            dates_test, alpha=alpha)
        alias_metrics, alias_prediction = score_arm(
            "T_ALIAS_IDENTITY", alias_train, alias_test, y_train, y_test,
            dates_test, alpha=alpha)
        prediction_diff = _max_abs(direct_prediction, alias_prediction)
        identity_prediction_max = max(identity_prediction_max, prediction_diff)
        if identity_prediction_max > float(dsl_cfg["identity_gate_prediction_tolerance"]):
            raise RuntimeError("tsfresh alias identity prediction gate failed")

        leaf_aliases = [inverse[name] for name in selected_names]
        selected_by_hash: dict[str, dict[str, Any]] = {}
        seed_audits: list[dict[str, Any]] = []
        for seed in ga_cfg["seeds"]:
            search = RestrictedFormulaGASearch(
                all_train, y_train, dates_train, compiled_registry,
                leaf_aliases=leaf_aliases,
                population=int(ga_cfg["population"]),
                generations=int(ga_cfg["generations"]),
                seed=int(seed), max_output=int(ga_cfg["max_selected_formulas"]),
                tournament=int(ga_cfg["tournament"]),
                max_depth=int(dsl_cfg["max_depth"]),
                max_leaves=int(dsl_cfg["max_leaves"]),
            )
            audit = search.run()
            seed_audits.append({"seed": seed, **audit})
            for row in audit["selected"]:
                old = selected_by_hash.get(row["ast_hash"])
                if old is None or row["fitness_abs_mean_daily_rankic"] > old["fitness_abs_mean_daily_rankic"]:
                    selected_by_hash[row["ast_hash"]] = row
        selected = sorted(
            selected_by_hash.values(),
            key=lambda row: (-row["fitness_abs_mean_daily_rankic"],
                             row["canonical_expression"]),
        )[:int(ga_cfg["max_selected_formulas"])]
        expressions = [row["expression"] for row in selected]
        for expression in expressions:
            parse_formula(expression, compiled_registry,
                          max_depth=int(dsl_cfg["max_depth"]),
                          max_leaves=int(dsl_cfg["max_leaves"]))
        formula_train_raw = evaluate_formulas(
            expressions, all_train, dates_train, compiled_registry,
            max_depth=int(dsl_cfg["max_depth"]),
            max_leaves=int(dsl_cfg["max_leaves"]))
        formula_test_raw = evaluate_formulas(
            expressions, all_test, dates_test, compiled_registry,
            max_depth=int(dsl_cfg["max_depth"]),
            max_leaves=int(dsl_cfg["max_leaves"]))
        formula_train, formula_test, formula_filter = fit_transform(
            formula_train_raw, formula_test_raw, min_finite_share=0.40)
        ga_train = pd.concat([direct_train, formula_train], axis=1)
        ga_test = pd.concat([direct_test, formula_test], axis=1)
        ga_metrics, ga_prediction = score_arm(
            "T_DSL_GA", ga_train, ga_test, y_train, y_test,
            dates_test, alpha=alpha)

        for metrics in (direct_metrics, alias_metrics, ga_metrics):
            metrics["fold"] = int(fold["fold"])
            arm_rows[metrics["arm"]].append(metrics)
        prediction_rows.append(pd.DataFrame({
            "T_DIRECT": direct_prediction,
            "T_ALIAS_IDENTITY": alias_prediction,
            "T_DSL_GA": ga_prediction,
            "target": y_test,
            "asof": dates_test,
            "security_id": sample_map.loc[test_ids, "security_id"],
        }, index=test_ids))
        fold_details.append({
            "fold": int(fold["fold"]),
            "train_date_range": [str(fold["train_dates"].min().date()),
                                 str(fold["train_dates"].max().date())],
            "test_date_range": [str(fold["test_dates"].min().date()),
                                str(fold["test_dates"].max().date())],
            "purged_dates": [str(pd.Timestamp(value).date())
                             for value in fold["purged_dates"]],
            "preprocessing": filter_audit,
            "selected_direct_feature_count": len(selected_names),
            "selected_direct_aliases": identity_expressions,
            "identity_feature_max_abs_difference": max(train_identity_diff,
                                                        test_identity_diff),
            "identity_prediction_max_abs_difference": prediction_diff,
            "formula_filter": formula_filter,
            "selected_formula_count": len(expressions),
            "arms": {
                "T_DIRECT": direct_metrics,
                "T_ALIAS_IDENTITY": alias_metrics,
                "T_DSL_GA": ga_metrics,
            },
        })
        ga_audits.append({
            "fold": int(fold["fold"]),
            "leaf_alias_count": len(leaf_aliases),
            "all_registry_feature_count": registry["feature_count"],
            "attempt_count_all_seeds": sum(row["proposal_attempt_count"]
                                           for row in seed_audits),
            "evaluated_attempt_count_all_seeds": sum(row["evaluated_attempt_count"]
                                                     for row in seed_audits),
            "rejected_attempt_count_all_seeds": sum(row["rejected_attempt_count"]
                                                    for row in seed_audits),
            "selected": selected,
            "seed_audits": seed_audits,
        })

    results = aggregate(arm_rows)
    direct = results["T_DIRECT"]
    alias = results["T_ALIAS_IDENTITY"]
    ga = results["T_DSL_GA"]
    parent_mean = float(config["parent_pilot"]["expected_B_mean_outer_rankic"])
    parent_reproduced = abs(float(direct["mean_outer_rankic"]) - parent_mean) <= 1e-12
    representation_equivalent = bool(
        identity_feature_max <= float(dsl_cfg["identity_gate_feature_tolerance"])
        and identity_prediction_max <= float(dsl_cfg["identity_gate_prediction_tolerance"])
        and abs(float(alias["mean_outer_rankic"]) - float(direct["mean_outer_rankic"])) <= 1e-12)
    ga_helpful = bool(
        ga["mean_outer_rankic"] > direct["mean_outer_rankic"]
        and ga["worst_fold_rankic"] >= direct["worst_fold_rankic"] - 0.005
        and ga["positive_fold_ratio"] >= direct["positive_fold_ratio"])

    predictions = pd.concat(prediction_rows).sort_values(["asof", "security_id"])
    predictions.to_parquet(out / "outer_predictions.parquet")
    write_json(out / "fold_details.json", fold_details)
    write_json(out / "ga_audit.json", ga_audits)
    report = {
        "schema": "certalpha.tsfresh-formula-contrast-report/v1",
        "status": "COMPLETED_POST_ABC_EXPLORATORY",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": sys.version, "platform": platform.platform()},
        "bindings": prereg,
        "sample": {
            "security_count": len(available),
            "sample_count": int(len(sample_map)),
            "asof_date_count": int(sample_map["asof"].nunique()),
            "date_range": [str(sample_map["asof"].min().date()),
                           str(sample_map["asof"].max().date())],
            "tsfresh_extracted_feature_count": int(tsfresh_features.shape[1]),
            "registry_feature_count": int(registry["feature_count"]),
            "extraction_seconds": extraction_seconds,
        },
        "dsl": {
            "registry_sha256": registry["registry_sha256"],
            "production_ohlcva_dsl_modified": False,
            "identity_feature_max_abs_difference": identity_feature_max,
            "identity_prediction_max_abs_difference": identity_prediction_max,
            "all_columns_have_aliases": registry["feature_count"] == tsfresh_features.shape[1],
        },
        "results": results,
        "contrasts": {
            "T_ALIAS_IDENTITY_minus_T_DIRECT_mean_outer_rankic": (
                alias["mean_outer_rankic"] - direct["mean_outer_rankic"]),
            "T_DSL_GA_minus_T_DIRECT_mean_outer_rankic": (
                ga["mean_outer_rankic"] - direct["mean_outer_rankic"]),
        },
        "decisions": {
            "parent_B_reproduced_within_1e_12": parent_reproduced,
            "restricted_alias_representation_equivalent": representation_equivalent,
            "restricted_formula_ga_helpful_in_this_exploration": ga_helpful,
        },
        "portfolio_metrics": "NOT_EVALUATED; no net-profit claim is authorized",
        "sealed_holdout_accessed": False,
        "authorized_claim": (
            "The report tests whether all extracted tsfresh columns can be safely "
            "represented by a separate restricted DSL and whether a fixed-budget "
            "train-only formula GA improved this development-fold contrast."),
        "prohibited_claims": [
            "production OHLCVA DSL was widened", "full-universe superiority",
            "confirmatory or independent validation", "point-in-time completeness",
            "sealed-holdout success", "net profitability",
        ],
    }
    write_json(out / "report.json", report)
    artifacts = {}
    for name in (
        "00_preregistration_snapshot.json", "feature_registry.json",
        "tsfresh_features_unfiltered.parquet", "tsfresh_features.parquet",
        "sample_map.parquet", "fold_details.json",
        "ga_audit.json", "outer_predictions.parquet", "report.json",
    ):
        artifacts[name] = sha256_file(out / name)
    write_json(out / "artifact_hashes.json", artifacts)
    print(json.dumps({
        "status": report["status"],
        "decisions": report["decisions"],
        "contrast": report["contrasts"],
        "report_sha256": artifacts["report.json"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
