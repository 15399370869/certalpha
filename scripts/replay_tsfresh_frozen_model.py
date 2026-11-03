"""Recompute the frozen development tsfresh model from its registered OHLCVA.

This is a binding diagnostic, not an independent test.  Portfolio execution is
intentionally blocked unless an independently assembled PIT execution panel and
corporate-action query are supplied; the five legacy OHLCVA files alone cannot
support a tradeable return claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from certalpha.tsfresh_abcd import build_causal_windows, extract_tsfresh_features, load_protocol
from certalpha.tsfresh_formula_dsl import compile_feature_registry, evaluate_formula


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _transform_with_parameters(frame: pd.DataFrame, parameters: pd.DataFrame) -> pd.DataFrame:
    numeric = frame.reindex(columns=parameters.index).apply(
        pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    filled = numeric.fillna(parameters["median"])
    return (filled - parameters["mean"]) / parameters["std"]


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "certalpha_runs/tsfresh_stability_search_20261023/v1"
CONTRAST = ROOT / "certalpha_runs/tsfresh_formula_contrast_20261023/v3"


def _compare(expected: pd.DataFrame, observed: pd.DataFrame, *, name: str,
             atol: float = 1e-8) -> dict:
    if not expected.index.equals(observed.index) or not expected.columns.equals(observed.columns):
        raise RuntimeError(f"{name}: index/columns differ from frozen stage")
    left, right = expected.to_numpy(dtype=float), observed.to_numpy(dtype=float)
    if not np.array_equal(np.isnan(left), np.isnan(right)):
        raise RuntimeError(f"{name}: missing-value pattern differs")
    if not np.array_equal(np.isposinf(left), np.isposinf(right)):
        raise RuntimeError(f"{name}: positive-infinite-value pattern differs")
    if not np.array_equal(np.isneginf(left), np.isneginf(right)):
        raise RuntimeError(f"{name}: negative-infinite-value pattern differs")
    finite = np.isfinite(left) & np.isfinite(right)
    maximum = float(np.max(np.abs(left[finite] - right[finite]))) if finite.any() else 0.0
    if maximum > atol:
        raise RuntimeError(f"{name}: maximum absolute drift {maximum} exceeds {atol}")
    return {"shape": list(left.shape), "max_abs_difference": maximum,
            "nan_count": int(np.isnan(left).sum()), "tolerance": atol}


def _load_bound_inputs(run: Path) -> tuple[dict, dict, dict]:
    hashes = json.loads((run / "artifact_hashes.json").read_text(encoding="utf-8"))
    for name, expected in hashes.items():
        if sha256_file(run / name) != expected:
            raise RuntimeError(f"frozen model artifact changed: {name}")
    prereg = json.loads((run / "00_preregistration_snapshot.json").read_text(encoding="utf-8"))
    for item in prereg["allowed_input_files"].values():
        if sha256_file(Path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"registered input changed: {item['path']}")
    contrast_reg = json.loads((CONTRAST / "00_preregistration_snapshot.json").read_text(encoding="utf-8"))
    config = contrast_reg["config"]
    if sha256_file(ROOT / "certalpha/tsfresh_abcd.py") != contrast_reg["tsfresh_module_sha256"]:
        raise RuntimeError("causal-window extraction implementation differs from frozen run")
    data_root = ROOT / config["data"]["root"]
    manifest_path = data_root / "manifest.json"
    if sha256_file(manifest_path) != contrast_reg["data_manifest_file_sha256"]:
        raise RuntimeError("raw source manifest differs from registered extraction")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = {row["rel"]: row["sha256"] for row in manifest["files"]}
    for field in ("close", "high", "low", "volume", "amount"):
        relative = f"panel_train/{field}.parquet"
        if sha256_file(data_root / relative) != entries.get(relative):
            raise RuntimeError(f"registered raw CSMAR panel changed: {relative}")
    return prereg, config, json.loads((run / "frozen_model_bundle.json").read_text(encoding="utf-8"))


def _predict(model: dict, features: pd.DataFrame) -> pd.Series:
    names = model["feature_names"]
    if len(names) != len(model["coefficients"]) or not set(names) <= set(features):
        raise RuntimeError(f"frozen {model['name']} feature/weight binding failed")
    values = features[names].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise RuntimeError("frozen inference features contain non-finite values")
    with np.errstate(over="ignore", invalid="ignore"):
        result = values @ np.asarray(model["coefficients"], dtype=float) + float(model["intercept"])
    if not np.isfinite(result).all():
        raise RuntimeError("frozen inference predictions contain non-finite values")
    return pd.Series(result, index=features.index, name=model["name"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--pit-panel", type=Path)
    parser.add_argument("--corporate-actions", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite replay: {args.out}")
    run = args.run_dir.resolve()
    prereg, contrast_config, models = _load_bound_inputs(run)
    source = ROOT / contrast_config["data"]["root"] / "panel_train"
    cfg = contrast_config["data"]
    pool = json.loads((ROOT / cfg["universe_source"]).read_text(encoding="utf-8"))
    codes = [str(code).split(".")[0] for code in pool["stocks"][:cfg["security_count"]]]
    panels = {field: pd.read_parquet(source / f"{field}.parquet").loc[:, codes]
              for field in ("close", "high", "low", "volume", "amount")}
    calendar = pd.DatetimeIndex(panels["close"].index)
    eligible = calendar[(calendar >= pd.Timestamp(cfg["start"]))
                        & (calendar <= pd.Timestamp(cfg["end"]))]
    asof_dates = eligible[::int(cfg["asof_stride_sessions"])]
    long, sample_map = build_causal_windows(
        panels, asof_dates=asof_dates,
        lookback=int(cfg["window_sessions"]),
        minimum_observations=int(cfg["minimum_observations"]))
    features = extract_tsfresh_features(long, protocol=load_protocol(), n_jobs=args.n_jobs)
    unfiltered_reference = pd.read_parquet(CONTRAST / "tsfresh_features_unfiltered.parquet")
    unfiltered_comparison = _compare(
        unfiltered_reference, features, name="raw_to_unfiltered_tsfresh")
    expected_features = pd.read_parquet(CONTRAST / "tsfresh_features.parquet")
    expected_samples = pd.read_parquet(CONTRAST / "sample_map.parquet")
    features = features.loc[expected_features.index]
    sample_map = sample_map.loc[expected_samples.index]
    if not sample_map.equals(expected_samples):
        raise RuntimeError("causal sample map differs from frozen stage")
    comparison = _compare(expected_features, features, name="raw_to_tsfresh")
    raw_parameters = pd.read_parquet(run / "raw_preprocessing.parquet")
    formula_parameters = pd.read_parquet(run / "formula_preprocessing.parquet")
    raw = _transform_with_parameters(features, raw_parameters)
    registry = compile_feature_registry(json.loads(
        (CONTRAST / "feature_registry.json").read_text(encoding="utf-8")))
    if registry.registry_sha256 != models["raw_registry_sha256"]:
        raise RuntimeError("feature alias registry differs from frozen model")
    dates = pd.Series(sample_map["asof"], index=sample_map.index)
    formulas = pd.DataFrame({
        f"dsl::{row['ast_hash'][:16]}": evaluate_formula(
            row["expression"], raw, dates, registry, max_depth=3, max_leaves=4)
        * int(row["direction"])
        for row in models["selected_formulas"]
    }, index=raw.index)
    formula_features = _transform_with_parameters(formulas, formula_parameters)
    all_features = pd.concat([raw, formula_features], axis=1)
    prediction = pd.DataFrame({name: _predict(models[name], all_features)
                               for name in ("baseline", "candidate")})
    prediction.insert(0, "security_id", sample_map["security_id"])
    prediction.insert(0, "asof", sample_map["asof"])
    result = {
        "schema": "certalpha.tsfresh-bound-development-replay/v1",
        "status": "RAW_TO_PREDICTION_REPLAYED_PORTFOLIO_NOT_RUN",
        "independent_evaluation": False,
        "raw_to_tsfresh": comparison,
        "raw_to_unfiltered_tsfresh": unfiltered_comparison,
        "sample_count": len(prediction),
        "signal_date_count": int(prediction["asof"].nunique()),
        "model_bundle_sha256": sha256_file(run / "frozen_model_bundle.json"),
        "registered_input_sha256": prereg["allowed_input_files"],
        "portfolio": {"status": "NOT_RUN", "reason": "requires separately bound PIT panel and corporate-action query"},
        "claim_boundary": "Development-window in-sample binding diagnostic only; no independent factor efficacy, forward result, or net-profit claim.",
    }
    if (args.pit_panel is None) != (args.corporate_actions is None):
        raise ValueError("PIT panel and corporate-action file must be supplied together")
    if args.pit_panel is not None:
        from certalpha.portfolio_execution import run_portfolio_execution
        panel = pd.read_parquet(args.pit_panel)
        actions = json.loads(args.corporate_actions.read_text(encoding="utf-8"))
        if not isinstance(actions, list):
            raise ValueError("corporate-action file must contain an explicit list")
        codes_in_model = set(prediction["security_id"].astype(str))
        codes_in_panel = set(map(str, panel.columns.get_level_values(1)))
        if not codes_in_model <= codes_in_panel:
            raise RuntimeError("PIT execution panel lacks frozen model securities")
        signal = prediction.pivot(index="asof", columns="security_id", values="candidate")
        result["portfolio"] = run_portfolio_execution(
            signal, panel, corporate_actions=actions,
            top_n=10, rebalance_days=5, capital_cny=1_000_000,
            participation_rate=0.01)
        result["status"] = "RAW_TO_PORTFOLIO_DEVELOPMENT_REPLAYED"
        result["portfolio_input_sha256"] = {
            "pit_panel": sha256_file(args.pit_panel),
            "corporate_actions": sha256_file(args.corporate_actions),
        }
    args.out.mkdir(parents=True)
    prediction.to_parquet(args.out / "bound_predictions.parquet")
    result["bound_predictions_sha256"] = sha256_file(args.out / "bound_predictions.parquet")
    (args.out / "replay_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "out": str(args.out),
                      "features": comparison, "predictions_sha256": result["bound_predictions_sha256"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
