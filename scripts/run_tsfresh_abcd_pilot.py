"""Execute the preregistered CSMAR development-only tsfresh A/B/C/D pilot."""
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
from sklearn.linear_model import Ridge

from certalpha.tsfresh_abcd import (
    FeatureGenome, FeatureSpaceGASearch, assess_tsfresh_novelty,
    build_causal_windows, extract_tsfresh_features, ga_admission, load_protocol,
    select_diverse_features, transform_feature_genomes,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PILOT_PATH = ROOT / "profiles" / "pku_certalpha" / "tsfresh_abcd_pilot_v2.json"
DATA = ROOT / "data" / "pku_csmar_after_close_dev_v6"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               default=str, allow_nan=False) + "\n",
                    encoding="utf-8")


def finite(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(float(value)) else float(value)


def panel_values(frame: pd.DataFrame, samples: pd.DataFrame) -> pd.Series:
    row = pd.Index(frame.index).get_indexer(pd.DatetimeIndex(samples["asof"]))
    col = pd.Index(frame.columns.astype(str)).get_indexer(samples["security_id"].astype(str))
    if (row < 0).any() or (col < 0).any():
        raise RuntimeError("sample map cannot be aligned to a registered panel")
    values = frame.to_numpy()[row, col]
    return pd.Series(values, index=samples.index, dtype=float)


def fit_transform(train: pd.DataFrame, test: pd.DataFrame,
                  *, min_finite_share: float = 0.40) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    train = train.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    test = test.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    finite_share = train.notna().mean()
    kept = finite_share[finite_share >= float(min_finite_share)].index
    train, test = train.loc[:, kept], test.loc[:, kept]
    medians = train.median().fillna(0.0)
    train = train.fillna(medians)
    test = test.fillna(medians)
    std = train.std(ddof=0)
    kept = std[std > 1e-12].index
    train, test = train.loc[:, kept], test.loc[:, kept]
    means, std = train.mean(), train.std(ddof=0)
    return ((train - means) / std, (test - means) / std,
            {"input_count": int(len(finite_share)), "kept_count": int(len(kept)),
             "min_train_finite_share": float(min_finite_share)})


def top_relevant(train: pd.DataFrame, target: pd.Series, limit: int) -> list[str]:
    y_rank = target.rank(method="average")
    correlations = train.rank(method="average").corrwith(y_rank).abs().dropna()
    return correlations.sort_values(ascending=False, kind="stable").head(int(limit)).index.tolist()


def daily_rankic(prediction: pd.Series, target: pd.Series,
                 dates: pd.Series) -> pd.Series:
    values: dict[str, float] = {}
    for date, labels in dates.groupby(dates).groups.items():
        pred = prediction.loc[list(labels)]
        truth = target.loc[list(labels)]
        valid = pred.notna() & truth.notna()
        if int(valid.sum()) >= 10:
            corr = pred[valid].corr(truth[valid], method="spearman")
            if pd.notna(corr):
                values[pd.Timestamp(date).date().isoformat()] = float(corr)
    return pd.Series(values, dtype=float)


def score_arm(name: str, train: pd.DataFrame, test: pd.DataFrame,
              y_train: pd.Series, y_test: pd.Series, test_dates: pd.Series,
              alpha: float) -> tuple[dict[str, Any], pd.Series]:
    started = time.perf_counter()
    model = Ridge(alpha=float(alpha), fit_intercept=True)
    model.fit(train.to_numpy(dtype=float), y_train.to_numpy(dtype=float))
    pred = pd.Series(model.predict(test.to_numpy(dtype=float)), index=test.index)
    ic = daily_rankic(pred, y_test, test_dates)
    elapsed = time.perf_counter() - started
    mean = float(ic.mean()) if len(ic) else float("nan")
    std = float(ic.std(ddof=1)) if len(ic) > 1 else float("nan")
    return ({
        "arm": name, "feature_count": int(train.shape[1]),
        "sample_count_train": int(len(train)), "sample_count_test": int(len(test)),
        "test_day_count": int(len(ic)), "mean_daily_rankic": finite(mean),
        "icir_unannualized": finite(mean / std if std > 0 else float("nan")),
        "positive_day_ratio": finite(float((ic > 0).mean()) if len(ic) else float("nan")),
        "fit_predict_seconds": elapsed,
    }, pred)


def aggregate(arms: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for arm, rows in arms.items():
        means = [float(row["mean_daily_rankic"]) for row in rows
                 if row.get("mean_daily_rankic") is not None]
        output[arm] = {
            "fold_count": len(rows),
            "mean_outer_rankic": finite(float(np.mean(means)) if means else float("nan")),
            "worst_fold_rankic": finite(float(np.min(means)) if means else float("nan")),
            "positive_fold_ratio": finite(float(np.mean(np.asarray(means) > 0)) if means else float("nan")),
            "feature_count_by_fold": [row["feature_count"] for row in rows],
            "folds": rows,
        }
    return output


def make_walk_forward_folds(dates: pd.DatetimeIndex, positions: pd.Series,
                            horizon: int) -> list[dict[str, Any]]:
    blocks = [pd.DatetimeIndex(x) for x in np.array_split(dates, 5)]
    folds: list[dict[str, Any]] = []
    for number in range(1, 5):
        test_dates = blocks[number]
        train_dates = blocks[0].append(blocks[1:number])
        first_test_position = int(positions.loc[test_dates[0]])
        purged = [date for date in train_dates
                  if int(positions.loc[date]) + int(horizon) >= first_test_position]
        train_dates = train_dates.difference(pd.DatetimeIndex(purged))
        folds.append({"fold": number, "train_dates": train_dates,
                      "test_dates": test_dates, "purged_dates": purged})
    return folds


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-jobs", type=int, default=0)
    parser.add_argument("--pilot", default=str(DEFAULT_PILOT_PATH))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    pilot_path = Path(args.pilot).resolve()
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    protocol = load_protocol()
    prereg = {
        "pilot": pilot,
        "pilot_path": str(pilot_path),
        "pilot_sha256": sha256_file(pilot_path),
        "parent_protocol_sha256": protocol["_protocol_sha256"],
        "runner_sha256": sha256_file(Path(__file__)),
        "tsfresh_module_sha256": sha256_file(ROOT / "certalpha" / "tsfresh_abcd.py"),
        "data_manifest_file_sha256": sha256_file(DATA / "manifest.json"),
        "feature_manifest_file_sha256": sha256_file(DATA / "feature_manifest.json"),
        "sealed_holdout_accessed": False,
        "written_before_data_load": True,
    }
    write_json(out / "00_preregistration_snapshot.json", prereg)

    sample_cfg = pilot["sample"]
    pool = json.loads((ROOT / sample_cfg["universe_source"]).read_text(encoding="utf-8"))
    requested = [str(code).split(".")[0] for code in pool["stocks"][:sample_cfg["security_count"]]]
    panel_names = ("close", "high", "low", "volume", "amount")
    panels = {name: pd.read_parquet(DATA / "panel_train" / f"{name}.parquet")
              for name in panel_names}
    available = [code for code in requested if code in panels["close"].columns]
    if len(available) != int(sample_cfg["security_count"]):
        raise RuntimeError(f"frozen pool coverage mismatch: {len(available)}")
    panels = {name: frame.loc[:, available] for name, frame in panels.items()}
    index = pd.DatetimeIndex(panels["close"].index)
    eligible = index[(index >= pd.Timestamp(sample_cfg["start"]))
                     & (index <= pd.Timestamp(sample_cfg["end"]))]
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
    sample_map = sample_map.loc[tsfresh_features.index]

    horizon = int(sample_cfg["forward_return_horizon_sessions"])
    target_panel = panels["close"].shift(-horizon).div(panels["close"]).sub(1.0)
    target = panel_values(target_panel, sample_map)
    feature_manifest = json.loads((DATA / "feature_manifest.json").read_text(encoding="utf-8"))
    feature_names = [name for names in feature_manifest["families"].values() for name in names]
    baseline = pd.DataFrame(index=sample_map.index)
    for name in feature_names:
        frame = pd.read_parquet(DATA / "features" / f"{name}.parquet").loc[:, available]
        baseline[name] = panel_values(frame, sample_map)
    valid = target.notna()
    per_date = sample_map.loc[valid, "asof"].value_counts()
    min_cross_section = int(sample_cfg.get("minimum_cross_section", 30))
    kept_dates = pd.DatetimeIndex(per_date[per_date >= min_cross_section].index).sort_values()
    valid &= sample_map["asof"].isin(kept_dates)
    sample_map = sample_map.loc[valid]
    target = target.loc[valid]
    baseline = baseline.loc[valid]
    tsfresh_features = tsfresh_features.loc[valid]
    date_positions = pd.Series(range(len(index)), index=index)
    folds = make_walk_forward_folds(kept_dates, date_positions, horizon)

    arm_rows: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "C": []}
    fold_payloads: list[dict[str, Any]] = []
    prediction_rows: list[pd.DataFrame] = []
    for fold in folds:
        train_mask = sample_map["asof"].isin(fold["train_dates"])
        test_mask = sample_map["asof"].isin(fold["test_dates"])
        train_ids, test_ids = sample_map.index[train_mask], sample_map.index[test_mask]
        y_train, y_test = target.loc[train_ids], target.loc[test_ids]
        a_train, a_test, a_filter = fit_transform(baseline.loc[train_ids], baseline.loc[test_ids])
        b_all_train, b_all_test, b_filter = fit_transform(
            tsfresh_features.loc[train_ids], tsfresh_features.loc[test_ids])
        b_names = top_relevant(b_all_train, y_train, limit=250)
        b_train, b_test = b_all_train[b_names], b_all_test[b_names]
        diversity = select_diverse_features(
            b_train, y_train, max_features=int(protocol["arms"]["C"]["max_features"]),
            max_pair_abs_corr=float(protocol["arms"]["C"]["max_pair_abs_corr"]),
            minimum_common=100)
        c_names = diversity["selected_features"]
        c_train, c_test = b_train[c_names], b_test[c_names]
        novelty = assess_tsfresh_novelty(
            a_train, b_train, y_train,
            max_baseline_abs_corr=float(protocol["novelty_diagnostics"]["max_abs_corr_to_any_baseline"]),
            minimum_common=100)
        test_dates = pd.Series(sample_map.loc[test_ids, "asof"], index=test_ids)
        fold_result: dict[str, Any] = {
            "fold": fold["fold"],
            "train_date_range": [str(fold["train_dates"].min().date()), str(fold["train_dates"].max().date())],
            "test_date_range": [str(fold["test_dates"].min().date()), str(fold["test_dates"].max().date())],
            "purged_dates": [str(pd.Timestamp(x).date()) for x in fold["purged_dates"]],
            "filters": {"A": a_filter, "B_before_relevance": b_filter,
                        "B_selected_count": len(b_names), "C_selected_count": len(c_names)},
            "novelty": novelty,
            "diversity": diversity,
        }
        fold_predictions = pd.DataFrame(index=test_ids)
        for arm, train, test in (("A", a_train, a_test),
                                 ("B", b_train, b_test),
                                 ("C", c_train, c_test)):
            metrics, prediction = score_arm(
                arm, train, test, y_train, y_test, test_dates,
                alpha=float(pilot["model"]["alpha"]))
            metrics["fold"] = fold["fold"]
            arm_rows[arm].append(metrics)
            fold_result.setdefault("arms", {})[arm] = metrics
            fold_predictions[arm] = prediction
        fold_predictions["target"] = y_test
        fold_predictions["asof"] = test_dates
        fold_predictions["security_id"] = sample_map.loc[test_ids, "security_id"]
        prediction_rows.append(fold_predictions)
        fold_payloads.append({"fold_result": fold_result,
                              "c_train": c_train, "c_test": c_test,
                              "y_train": y_train, "y_test": y_test,
                              "train_dates": pd.Series(sample_map.loc[train_ids, "asof"], index=train_ids),
                              "test_dates": test_dates})

    aggregate_abc = aggregate(arm_rows)
    minimum_novel = min(int(p["fold_result"]["novelty"]["novel_feature_count"])
                        for p in fold_payloads)
    minimum_residual = min(float(p["fold_result"]["novelty"]["median_abs_residual_rankic"] or 0.0)
                           for p in fold_payloads)
    maximum_b = max(int(p["fold_result"]["novelty"]["tsfresh_feature_count"])
                    for p in fold_payloads)
    maximum_c = max(int(p["fold_result"]["diversity"]["selected_count"])
                    for p in fold_payloads)
    gate = ga_admission(
        {"novel_feature_count": minimum_novel,
         "median_abs_residual_rankic": minimum_residual,
         "tsfresh_feature_count": maximum_b},
        {"selected_count": maximum_c},
        b_mean_inner_rankic=float(aggregate_abc["B"]["mean_outer_rankic"]),
        c_mean_inner_rankic=float(aggregate_abc["C"]["mean_outer_rankic"]),
        protocol=protocol)

    ga_audits: list[dict[str, Any]] = []
    if gate["arm_d_execution_allowed"]:
        arm_rows["D"] = []
        for payload in fold_payloads:
            selected_by_expression: dict[str, FeatureGenome] = {}
            seed_audits: list[dict[str, Any]] = []
            for seed in pilot["ga"]["seeds"]:
                search = FeatureSpaceGASearch(
                    payload["c_train"], payload["y_train"], payload["train_dates"],
                    population=int(pilot["ga"]["population"]),
                    generations=int(pilot["ga"]["generations"]), seed=int(seed),
                    max_output=int(pilot["ga"]["max_selected_combinations"]))
                audit = search.run()
                seed_audits.append(audit)
                for row in audit["selected"]:
                    genome = FeatureGenome(**{k: row[k] for k in
                                              ("operator", "left", "right", "fitness", "direction")})
                    old = selected_by_expression.get(genome.expression)
                    if old is None or genome.fitness > old.fitness:
                        selected_by_expression[genome.expression] = genome
            genomes = sorted(selected_by_expression.values(),
                             key=lambda g: (-g.fitness, g.expression))[:int(pilot["ga"]["max_selected_combinations"])]
            d_train = pd.concat([payload["c_train"],
                                 transform_feature_genomes(payload["c_train"], genomes)], axis=1)
            d_test = pd.concat([payload["c_test"],
                                transform_feature_genomes(payload["c_test"], genomes)], axis=1)
            metrics, prediction = score_arm(
                "D", d_train, d_test, payload["y_train"], payload["y_test"],
                payload["test_dates"], alpha=float(pilot["model"]["alpha"]))
            metrics["fold"] = payload["fold_result"]["fold"]
            arm_rows["D"].append(metrics)
            payload["fold_result"]["arms"]["D"] = metrics
            prediction_rows[metrics["fold"] - 1]["D"] = prediction
            ga_audits.append({
                "fold": metrics["fold"],
                "attempt_count_all_seeds": sum(x["proposal_attempt_count"] for x in seed_audits),
                "selected": [g.to_dict() for g in genomes],
                "seed_histories": [{"seed": seed, "history": audit["history"]}
                                   for seed, audit in zip(pilot["ga"]["seeds"], seed_audits)],
            })

    results = aggregate(arm_rows)
    a, b, c = (results[key] for key in ("A", "B", "C"))
    tsfresh_helpful = bool(
        b["mean_outer_rankic"] > a["mean_outer_rankic"]
        and b["worst_fold_rankic"] >= a["worst_fold_rankic"] - 0.005)
    diversity_helpful = bool(
        maximum_c / maximum_b <= 0.5
        and (b["mean_outer_rankic"] <= 0
             or c["mean_outer_rankic"] >= 0.95 * b["mean_outer_rankic"]))
    ga_helpful = None
    if "D" in results:
        d = results["D"]
        ga_helpful = bool(d["mean_outer_rankic"] > c["mean_outer_rankic"]
                          and d["worst_fold_rankic"] >= c["worst_fold_rankic"] - 0.005)
    report = {
        "schema": "certalpha.tsfresh-abcd-pilot-report/v1",
        "status": "COMPLETED_DEVELOPMENT_PILOT",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": sys.version, "platform": platform.platform()},
        "bindings": prereg,
        "sample": {
            "security_count": len(available), "sample_count": int(len(sample_map)),
            "asof_date_count": int(sample_map["asof"].nunique()),
            "date_range": [str(sample_map["asof"].min().date()), str(sample_map["asof"].max().date())],
            "tsfresh_extracted_feature_count": int(tsfresh_features.shape[1]),
            "extraction_seconds": extraction_seconds,
        },
        "results": results,
        "contrasts": {
            "B_minus_A_mean_outer_rankic": b["mean_outer_rankic"] - a["mean_outer_rankic"],
            "C_minus_B_mean_outer_rankic": c["mean_outer_rankic"] - b["mean_outer_rankic"],
            "D_minus_C_mean_outer_rankic": (None if "D" not in results else
                                               results["D"]["mean_outer_rankic"] - c["mean_outer_rankic"]),
        },
        "ga_admission": gate,
        "decisions": {
            "tsfresh_helpful_in_this_pilot": tsfresh_helpful,
            "diversity_helpful_in_this_pilot": diversity_helpful,
            "ga_helpful_in_this_pilot": ga_helpful,
        },
        "portfolio_metrics": "NOT_EVALUATED; no net-profit claim is authorized",
        "sealed_holdout_accessed": False,
        "authorized_claim": (
            "The report answers only whether tsfresh and, if admitted, the GA "
            "showed conditional development-fold value under the registered "
            "60-stock sparse-date pilot."),
        "prohibited_claims": [
            "full-universe superiority", "sealed-holdout validation",
            "independent point-in-time certification", "net profitability",
        ],
    }
    write_json(out / "fold_details.json", [p["fold_result"] for p in fold_payloads])
    write_json(out / "ga_audit.json", ga_audits)
    predictions = pd.concat(prediction_rows).sort_values(["asof", "security_id"])
    predictions.to_parquet(out / "outer_predictions.parquet")
    write_json(out / "report.json", report)
    receipt = {
        "report_sha256": sha256_file(out / "report.json"),
        "fold_details_sha256": sha256_file(out / "fold_details.json"),
        "ga_audit_sha256": sha256_file(out / "ga_audit.json"),
        "outer_predictions_sha256": sha256_file(out / "outer_predictions.parquet"),
    }
    write_json(out / "artifact_hashes.json", receipt)
    print(json.dumps({"status": report["status"], "decisions": report["decisions"],
                      "ga_status": gate["status"], "report_sha256": receipt["report_sha256"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
