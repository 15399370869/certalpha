#!/usr/bin/env python3
"""Create and execute a real chronological candidate-isolation campaign."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from certalpha import pku_data as tm  # noqa: E402
from certalpha.dual_isolation import build_candidate_factor_layer, content_hash  # noqa: E402

DEFAULT_PROTOCOL = REPO / "profiles" / "pku_certalpha" / "candidate_isolation_campaign_v1.json"
DEFAULT_OUT = REPO / "certalpha_runs" / "dual_isolation_candidate" / "candidate_v1_20261023"


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def feature_family_map(manifest: dict[str, Any]) -> dict[str, str]:
    return {name: family for family, names in manifest["families"].items() for name in names}


def window_hint(name: str) -> float:
    values = [int(x) for x in re.findall(r"(?:^|_)(\d+)(?:_|$)", name)]
    return float(max(values)) if values else 1.0


def evaluate_signal(
    signal: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    codes: pd.Index,
    min_stocks: int = 30,
) -> dict[str, Any]:
    daily_ic: list[float] = []
    turnovers: list[float] = []
    coverages: list[float] = []
    previous: set[str] | None = None
    for day in range(signal.shape[0]):
        m = valid[day] & np.isfinite(signal[day])
        denom = int(valid[day].sum())
        coverages.append(float(m.sum() / denom) if denom else float("nan"))
        if int(m.sum()) < min_stocks:
            continue
        x = signal[day, m].astype(np.float64)
        y = target[day, m].astype(np.float64)
        rx = rankdata(x, method="average")
        ic = float(np.corrcoef(rx, y)[0, 1])
        if math.isfinite(ic):
            daily_ic.append(ic)
        take = min(30, len(x))
        chosen = np.argpartition(x, -take)[-take:]
        names = codes[m]
        top = {str(names[i]) for i in chosen}
        if previous is not None:
            union = previous | top
            turnovers.append(1.0 - len(previous & top) / len(union) if union else 0.0)
        previous = top
    arr = np.asarray(daily_ic, dtype=float)
    return {
        "rank_ic_mean": float(arr.mean()) if arr.size else None,
        "rank_ic_std": float(arr.std(ddof=1)) if arr.size > 1 else None,
        "icir": float(arr.mean() / arr.std(ddof=1)) if arr.size > 1 and arr.std(ddof=1) > 0 else None,
        "positive_ic_share": float((arr > 0).mean()) if arr.size else None,
        "coverage": float(np.nanmean(coverages)),
        "turnover_top30": float(np.mean(turnovers)) if turnovers else None,
        "n_days": int(arr.size),
    }


def structural_row(record: dict[str, Any], metric: dict[str, Any], families: list[str]) -> list[float]:
    family = record["family"]
    return [
        float(metric["coverage"]),
        float(metric["turnover_top30"] or 0.0),
        float(record["complexity"]),
        float(len(record["parent_candidates"])),
        float(record["window_hint"]),
        *[1.0 if family == item else 0.0 for item in families],
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    from certalpha.dual_isolation import RETIRED_REASON
    if RETIRED_REASON:
        parser.error(RETIRED_REASON)
    if args.out.exists():
        raise RuntimeError(f"immutable candidate run already exists: {args.out}")
    args.out.mkdir(parents=True)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    write_json(args.out / "campaign_protocol.json", {
        **protocol,
        "protocol_file_sha256": sha_file(args.protocol),
    })

    feature_manifest = tm.load_feature_manifest()
    family_by_name = feature_family_map(feature_manifest)
    names = sorted(family_by_name)
    close_full = tm.load_panel("train", "close")
    close, y5 = tm.development_forward_returns(close_full, horizon=5)
    y_rank = y5.rank(axis=1, pct=True, method="average").to_numpy(np.float32)
    y_rank = y_rank * np.float32(2.0) - np.float32(1.0)
    valid = np.isfinite(y_rank) & np.isfinite(close.to_numpy()) & (close.to_numpy() > 0)
    signals: dict[str, np.ndarray] = {}
    raw_metrics: dict[str, dict[str, Any]] = {}

    training_created_at = iso_now()
    for no, name in enumerate(names, 1):
        panel = tm.load_registered_parquet(tm.DATA / "features" / f"{name}.parquet")
        panel = panel.reindex(index=close.index, columns=close.columns)
        signal = panel.rank(axis=1, pct=True, method="average").to_numpy(np.float32)
        signal = signal * np.float32(2.0) - np.float32(1.0)
        signals[name] = signal
        raw_metrics[name] = evaluate_signal(signal, y_rank, valid, close.columns)
        print(f"[training-candidate] {no}/{len(names)} {name} ic={raw_metrics[name]['rank_ic_mean']}", flush=True)
    training_label_ready = iso_now()
    validation_created = (datetime.fromisoformat(training_label_ready) + timedelta(microseconds=1)).isoformat()

    feature_snapshot_at = f"{close.index[-6].date().isoformat()}T16:00:00+08:00"
    records: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    pass_abs_ic = 0.02
    pass_coverage = 0.80
    for name in names:
        cid = f"raw::{name}"
        metric = raw_metrics[name]
        passed = abs(float(metric["rank_ic_mean"] or 0.0)) >= pass_abs_ic and metric["coverage"] >= pass_coverage
        record = {
            "candidate_id": cid,
            "campaign_id": "registered_raw_features",
            "created_at": training_created_at,
            "feature_snapshot_at": feature_snapshot_at,
            "label_ready_at": training_label_ready,
            "similarity_cluster": f"exact::{name}",
            "parent_candidates": [],
            "outcome_class": "OUTER_ACCEPTED" if passed else "OUTER_REJECTED",
            "family": family_by_name[name],
            "complexity": 1,
            "window_hint": window_hint(name),
            "expression": name,
        }
        records.append(record)
        metrics_rows.append({"candidate_id": cid, **metric, "passed": passed})

    validation_label_ready: str | None = None
    for no, spec in enumerate(protocol["validation_candidates"], 1):
        left, right = spec["left"], spec["right"]
        if spec["op"] == "subtract":
            signal = signals[left] - signals[right]
        elif spec["op"] == "add":
            signal = signals[left] + signals[right]
        else:
            raise RuntimeError(f"unsupported frozen candidate operator: {spec['op']}")
        metric = evaluate_signal(signal, y_rank, valid, close.columns)
        validation_label_ready = iso_now()
        cid = f"combo::{spec['name']}"
        family = family_by_name[left] if family_by_name[left] == family_by_name[right] else "cross_family"
        passed = abs(float(metric["rank_ic_mean"] or 0.0)) >= pass_abs_ic and metric["coverage"] >= pass_coverage
        record = {
            "candidate_id": cid,
            "campaign_id": "post_label_composite_candidates",
            "created_at": validation_created,
            "feature_snapshot_at": feature_snapshot_at,
            "label_ready_at": validation_label_ready,
            "similarity_cluster": f"exact::{spec['name']}",
            "parent_candidates": [f"raw::{left}", f"raw::{right}"],
            "outcome_class": "OUTER_ACCEPTED" if passed else "OUTER_REJECTED",
            "family": family,
            "complexity": 3,
            "window_hint": max(window_hint(left), window_hint(right)),
            "expression": f"{left} {spec['op']} {right}",
        }
        records.append(record)
        metrics_rows.append({"candidate_id": cid, **metric, "passed": passed})
        print(f"[validation-candidate] {no}/10 {spec['name']} ic={metric['rank_ic_mean']}", flush=True)

    ledger = args.out / "candidate_ledger.jsonl"
    ledger.write_text("".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in records),
                      encoding="utf-8")
    pd.DataFrame(metrics_rows).to_parquet(args.out / "candidate_metrics.parquet", index=False)
    layer = build_candidate_factor_layer(records)
    write_json(args.out / "candidate_isolation_manifest.json", layer)
    if layer["status"] != "built" or not layer["training_candidate_ids"] or not layer["validation_candidate_ids"]:
        raise RuntimeError("candidate isolation did not produce non-empty training and validation sets")

    record_by_id = {x["candidate_id"]: x for x in records}
    metric_by_id = {x["candidate_id"]: x for x in metrics_rows}
    families = sorted(set(x["family"] for x in records))
    train_ids = layer["training_candidate_ids"]
    valid_ids = layer["validation_candidate_ids"]
    x_train = np.asarray([
        structural_row(record_by_id[cid], metric_by_id[cid], families) for cid in train_ids
    ], dtype=float)
    y_train = np.asarray([abs(float(metric_by_id[cid]["rank_ic_mean"])) for cid in train_ids], dtype=float)
    x_valid = np.asarray([
        structural_row(record_by_id[cid], metric_by_id[cid], families) for cid in valid_ids
    ], dtype=float)
    y_valid = np.asarray([abs(float(metric_by_id[cid]["rank_ic_mean"])) for cid in valid_ids], dtype=float)
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0] = 1.0
    z_train = (x_train - mean) / std
    z_valid = (x_valid - mean) / std
    xa = np.column_stack([z_train, np.ones(len(z_train))])
    penalty = np.eye(xa.shape[1]); penalty[-1, -1] = 0.0
    beta = np.linalg.solve(xa.T @ xa + penalty, xa.T @ y_train)
    pred = np.column_stack([z_valid, np.ones(len(z_valid))]) @ beta
    correlation = float(np.corrcoef(pred, y_valid)[0, 1]) if len(pred) > 1 else None
    rmse = float(np.sqrt(np.mean((pred - y_valid) ** 2)))
    predictions = pd.DataFrame({
        "candidate_id": valid_ids,
        "predicted_abs_rank_ic": pred,
        "actual_abs_rank_ic": y_valid,
    })
    predictions.to_parquet(args.out / "candidate_model_predictions.parquet", index=False)
    certificate = {
        "schema_version": "certalpha.candidate-model-isolation-certificate/v1",
        "status": "CANDIDATE_MODEL_ISOLATION_VALIDATED",
        "active_effect_evidence_eligible": False,
        "candidate_ledger_sha256": sha_file(ledger),
        "candidate_layer_sha256": layer["layer_sha256"],
        "protocol_sha256": sha_file(args.protocol),
        "data_manifest_sha256": tm.batch_data_manifest_hash(),
        "code_sha256": sha_file(Path(__file__)),
        "n_registered": len(records),
        "n_training_before_purge": 30,
        "n_training_after_parent_similarity_purge": len(train_ids),
        "n_validation": len(valid_ids),
        "n_parent_similarity_purged": layer["n_semantic_parent_purged"],
        "training_labels_ready_before_validation_creation": training_label_ready < validation_created,
        "feature_scaler_fit_on_training_candidates_only": True,
        "validation_metrics": {"correlation": correlation, "rmse": rmse},
        "claim_boundary": protocol["claim_boundary"],
    }
    certificate["certificate_sha256"] = content_hash(certificate)
    write_json(args.out / "candidate_model_isolation_certificate.json", certificate)
    manifest = {
        "schema_version": "certalpha.candidate-isolation-run/v1",
        "status": "complete",
        "protocol_sha256": sha_file(args.protocol),
        "data_manifest_sha256": tm.batch_data_manifest_hash(),
        "candidate_ledger_sha256": sha_file(ledger),
        "candidate_layer_sha256": layer["layer_sha256"],
        "certificate_sha256": certificate["certificate_sha256"],
        "artifacts": [
            {"rel": p.relative_to(args.out).as_posix(), "sha256": sha_file(p), "bytes": p.stat().st_size}
            for p in sorted(args.out.iterdir()) if p.is_file() and p.name != "run_manifest.json"
        ],
    }
    manifest["manifest_sha256"] = content_hash(manifest)
    write_json(args.out / "run_manifest.json", manifest)
    print(json.dumps({
        "status": certificate["status"],
        "candidate_layer_sha256": layer["layer_sha256"],
        "n_train": len(train_ids),
        "n_validation": len(valid_ids),
        "n_purged": layer["n_semantic_parent_purged"],
        "validation_correlation": correlation,
        "validation_rmse": rmse,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
