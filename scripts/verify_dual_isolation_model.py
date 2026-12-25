#!/usr/bin/env python3
"""Read-only replay of historical stock/date evidence. No certificate is issued."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from certalpha import pku_data as tm  # noqa: E402
from certalpha.dual_isolation import content_hash, purge_positions  # noqa: E402

DEFAULT_RUN = REPO / "certalpha_runs" / "dual_isolation_model" / "ridge_v2_20261023"
DEFAULT_SPLIT = REPO / "certalpha_runs" / "dual_isolation" / "split_manifest.json"
DEFAULT_PROTOCOL = REPO / "profiles" / "pku_certalpha" / "dual_isolation_model_protocol_v1_1.json"


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def date_hash(values: list[str]) -> str:
    return content_hash(values)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


ARCHIVED_SCRIPTS = (REPO / "certalpha_runs" / "evidence_bindings_20261025"
                    / "csmar-dual-isolation-ridge-v2" / "code" / "scripts")


def verify(run: Path, split_path: Path, protocol_path: Path) -> dict[str, Any]:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    manifest_path = run / "execution_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    got_manifest_hash = str(manifest.get("manifest_sha256", ""))
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    require(got_manifest_hash == content_hash(body), "execution manifest self-hash mismatch")
    require(manifest.get("status") == "execution_complete_pending_independent_verification",
            "execution did not reach the immutable verification boundary")
    require(manifest["protocol_sha256"] == sha_file(protocol_path), "model protocol hash mismatch")
    require(manifest["split_manifest_sha256"] == sha_file(split_path), "split manifest hash mismatch")
    require(manifest["split_layer_sha256"] == split["layer_sha256"], "split layer binding mismatch")
    require(manifest["data_manifest_sha256"] == tm.batch_data_manifest_hash(), "CSMAR data hash mismatch")
    require(manifest["code_sha256"] == sha_file(ARCHIVED_SCRIPTS / "run_dual_isolation_ridge.py"),
            "executor code hash mismatch")
    require(manifest["holdout_access_count"] == 0 and manifest["holdout_opened"] is False,
            "sealed holdout was opened during development execution")

    expected_outer = [x["split_id"] for x in split["outer_splits"]]
    expected_inner = [x["split_id"] for values in split["inner_splits"].values() for x in values]
    expected_cpcv = [x["split_id"] for x in split["cpcv"]["splits"]]
    expected_paths = [x["path_id"] for x in split["cpcv"]["paths"]]
    require(manifest["outer_split_ids"] == expected_outer, "outer split IDs incomplete or reordered")
    require(manifest["inner_split_ids"] == expected_inner, "inner split IDs incomplete or reordered")
    require(manifest["cpcv_split_ids"] == expected_cpcv, "CPCV split IDs incomplete or reordered")
    require(manifest["cpcv_path_ids"] == expected_paths, "CPCV path IDs incomplete or reordered")

    registered = {x["rel"]: x for x in manifest["artifacts"]}
    for rel, entry in registered.items():
        path = run / rel
        require(path.is_file(), f"registered artifact missing: {rel}")
        require(path.stat().st_size == int(entry["bytes"]), f"artifact byte count mismatch: {rel}")
        require(sha_file(path) == entry["sha256"], f"artifact hash mismatch: {rel}")

    required_files = {
        "execution_protocol.json",
        "preprocessing_fit_manifest.json",
        "inner_selection_results.parquet",
        "cpcv_inner_selection_results.parquet",
        "cpcv_inner_split_manifest.json",
        "outer_metrics.parquet",
        "cpcv_split_metrics.parquet",
        "cpcv_path_metrics.parquet",
    }
    require(required_files <= set(registered), "required execution artifacts are not registered")
    pre = json.loads((run / "preprocessing_fit_manifest.json").read_text(encoding="utf-8"))
    pre_by_id = {x["split_id"]: x for x in pre["entries"]}
    require(set(pre_by_id) == set(expected_outer), "fold-local preprocessing entries incomplete")
    outer_by_id = {x["split_id"]: x for x in split["outer_splits"]}
    for split_id, entry in pre_by_id.items():
        source = outer_by_id[split_id]
        require(entry["train_dates_sha256"] == date_hash(source["train_dates"]),
                f"{split_id}: preprocessing train dates do not match frozen split")
        require(entry["test_dates_used_for_fit_or_selection"] == 0,
                f"{split_id}: outer test dates entered fit or selection")
        require(entry["selection_split_ids"] == [
            x["split_id"] for x in split["inner_splits"][split_id]
        ], f"{split_id}: parameter selection is not bound to all inner splits")
        require(entry["pca"] == "disabled", f"{split_id}: unregistered PCA state")

    inner = pd.read_parquet(run / "inner_selection_results.parquet")
    alpha_grid = [float(x) for x in protocol["model"]["alpha_grid"]]
    expected_inner_keys = {
        (outer_id, item["split_id"], alpha)
        for outer_id, values in split["inner_splits"].items()
        for item in values for alpha in alpha_grid
    }
    got_inner_keys = {
        (str(r.outer_split_id), str(r.inner_split_id), float(r.alpha))
        for r in inner.itertuples()
    }
    require(got_inner_keys == expected_inner_keys, "inner-selection grid is incomplete or duplicated")
    inner_source = {x["split_id"]: x for values in split["inner_splits"].values() for x in values}
    for row in inner.itertuples():
        source = inner_source[str(row.inner_split_id)]
        require(str(row.train_dates_sha256) == date_hash(source["train_dates"]),
                f"{row.inner_split_id}: training date hash mismatch")
        require(str(row.test_dates_sha256) == date_hash(source["test_dates"]),
                f"{row.inner_split_id}: validation date hash mismatch")

    outer_metrics = pd.read_parquet(run / "outer_metrics.parquet")
    require(list(outer_metrics["split_id"]) == expected_outer, "outer metric rows do not match splits")
    for row in outer_metrics.itertuples():
        source = outer_by_id[str(row.split_id)]
        require(str(row.train_dates_sha256) == date_hash(source["train_dates"]),
                f"{row.split_id}: outer train date hash mismatch")
        require(str(row.test_dates_sha256) == date_hash(source["test_dates"]),
                f"{row.split_id}: outer test date hash mismatch")
        prediction = run / str(row.prediction_file)
        require(prediction.is_file() and sha_file(prediction) == str(row.prediction_sha256),
                f"{row.split_id}: outer prediction hash mismatch")
        with np.load(prediction, allow_pickle=False) as payload:
            require(list(payload["dates"].astype(str)) == source["test_dates"],
                    f"{row.split_id}: stored prediction dates mismatch")
            require(payload["predictions"].shape[0] == len(source["test_dates"]),
                    f"{row.split_id}: stored prediction row count mismatch")

    cpcv_source = {x["split_id"]: x for x in split["cpcv"]["splits"]}
    cpcv_groups = {int(x["group_id"]): x for x in split["cpcv"]["groups"]}
    close_full = tm.load_panel("train", "close")
    model_close, _ = tm.development_forward_returns(
        close_full, horizon=int(protocol["label"]["horizon_trading_days"])
    )
    model_calendar = [d.date().isoformat() for d in model_close.index]
    model_date_pos = {d: i for i, d in enumerate(model_calendar)}
    cpcv_inner_manifest = json.loads(
        (run / "cpcv_inner_split_manifest.json").read_text(encoding="utf-8")
    )
    cpcv_inner_entries = cpcv_inner_manifest.get("entries", [])
    require(len(cpcv_inner_entries) == len(expected_cpcv) * 6,
            "CPCV train-only selection manifest must contain 28 x 6 folds")
    cpcv_inner_by_id: dict[str, dict[str, Any]] = {}
    expected_cpcv_inner_ids: list[str] = []
    for parent_id in expected_cpcv:
        parent = cpcv_source[parent_id]
        parent_train = set(parent["train_dates"])
        parent_test = set(parent["test_dates"])
        expected_validation_groups = sorted(set(cpcv_groups) - set(map(int, parent["test_group_ids"])))
        entries = [
            x for x in cpcv_inner_entries if x.get("parent_cpcv_split_id") == parent_id
        ]
        require(sorted(int(x["validation_group_id"]) for x in entries) == expected_validation_groups,
                f"{parent_id}: train-only validation groups are incomplete or include test groups")
        for entry in entries:
            inner_id = str(entry["inner_split_id"])
            require(inner_id not in cpcv_inner_by_id, f"duplicate CPCV inner split: {inner_id}")
            expected_cpcv_inner_ids.append(inner_id)
            cpcv_inner_by_id[inner_id] = entry
            train_dates = list(map(str, entry["train_dates"]))
            validation_dates = list(map(str, entry["validation_dates"]))
            train_set = set(train_dates)
            validation_set = set(validation_dates)
            require(train_set <= parent_train and validation_set <= parent_train,
                    f"{inner_id}: selection data escapes its parent CPCV training set")
            require(not (train_set & validation_set), f"{inner_id}: train/validation overlap")
            require(not ((train_set | validation_set) & parent_test),
                    f"{inner_id}: parent CPCV test group entered parameter selection")
            validation_group = cpcv_groups[int(entry["validation_group_id"])]
            expected_validation_dates = [
                d for d in parent["train_dates"]
                if validation_group["start"] <= d <= validation_group["end"]
            ]
            require(validation_dates == expected_validation_dates,
                    f"{inner_id}: validation dates do not equal the registered training group")
            raw_train_dates = [d for d in parent["train_dates"] if d not in validation_set]
            recomputed = purge_positions(
                [model_date_pos[d] for d in raw_train_dates],
                [model_date_pos[d] for d in validation_dates],
                horizon=int(protocol["label"]["horizon_trading_days"]),
                embargo_days=5,
                calendar_size=len(model_calendar),
            )
            require(train_dates == [model_calendar[p] for p in recomputed.train],
                    f"{inner_id}: train dates do not match independent purge recomputation")
            require(list(map(str, entry["purged_dates"])) == [
                model_calendar[p] for p in recomputed.purged
            ], f"{inner_id}: purged dates do not match independent recomputation")
            require(list(map(str, entry["embargoed_dates"])) == [
                model_calendar[p] for p in recomputed.embargoed
            ], f"{inner_id}: embargo dates do not match independent recomputation")
            require(entry["train_dates_sha256"] == date_hash(train_dates),
                    f"{inner_id}: train date hash mismatch")
            require(entry["validation_dates_sha256"] == date_hash(validation_dates),
                    f"{inner_id}: validation date hash mismatch")
            unhashed = {k: v for k, v in entry.items() if k != "split_sha256"}
            require(entry["split_sha256"] == content_hash(unhashed),
                    f"{inner_id}: split self-hash mismatch")

    cpcv_inner = pd.read_parquet(run / "cpcv_inner_selection_results.parquet")
    expected_cpcv_inner_keys = {
        (parent_id, inner_id, alpha)
        for parent_id in expected_cpcv
        for inner_id in expected_cpcv_inner_ids
        if cpcv_inner_by_id[inner_id]["parent_cpcv_split_id"] == parent_id
        for alpha in alpha_grid
    }
    got_cpcv_inner_keys = {
        (str(r.parent_cpcv_split_id), str(r.inner_split_id), float(r.alpha))
        for r in cpcv_inner.itertuples()
    }
    require(got_cpcv_inner_keys == expected_cpcv_inner_keys,
            "CPCV train-only alpha-selection grid is incomplete or duplicated")
    for row in cpcv_inner.itertuples():
        entry = cpcv_inner_by_id[str(row.inner_split_id)]
        require(str(row.parent_cpcv_split_id) == entry["parent_cpcv_split_id"],
                f"{row.inner_split_id}: parent split mismatch")
        require(str(row.train_dates_sha256) == entry["train_dates_sha256"],
                f"{row.inner_split_id}: training date hash mismatch")
        require(str(row.validation_dates_sha256) == entry["validation_dates_sha256"],
                f"{row.inner_split_id}: validation date hash mismatch")

    cpcv = pd.read_parquet(run / "cpcv_split_metrics.parquet")
    require(list(cpcv["split_id"]) == expected_cpcv, "CPCV metric rows do not match 28 splits")
    for row in cpcv.itertuples():
        source = cpcv_source[str(row.split_id)]
        parent_rows = cpcv_inner[
            cpcv_inner["parent_cpcv_split_id"].astype(str) == str(row.split_id)
        ]
        alpha_means = {
            alpha: float(parent_rows[parent_rows["alpha"] == alpha]["rank_ic_mean"].mean())
            for alpha in alpha_grid
        }
        independently_selected = sorted(alpha_grid, key=lambda a: (-alpha_means[a], a))[0]
        require(float(row.selected_alpha) == independently_selected,
                f"{row.split_id}: selected alpha was not chosen by its train-only inner folds")
        require(float(manifest["cpcv_selected_alphas"][str(row.split_id)]) == independently_selected,
                f"{row.split_id}: execution manifest selected-alpha binding mismatch")
        require(str(row.train_dates_sha256) == date_hash(source["train_dates"]),
                f"{row.split_id}: CPCV train date hash mismatch")
        require(str(row.test_dates_sha256) == date_hash(source["test_dates"]),
                f"{row.split_id}: CPCV test date hash mismatch")
        prediction = run / str(row.prediction_file)
        require(prediction.is_file() and sha_file(prediction) == str(row.prediction_sha256),
                f"{row.split_id}: CPCV prediction hash mismatch")
        with np.load(prediction, allow_pickle=False) as payload:
            dates = list(payload["dates"].astype(str))
            require(dates == source["test_dates"], f"{row.split_id}: CPCV prediction dates mismatch")
            require(all(d < protocol["data"]["holdout_start"] for d in dates),
                    f"{row.split_id}: prediction reaches sealed holdout")

    paths = pd.read_parquet(run / "cpcv_path_metrics.parquet")
    require(list(paths["path_id"]) == expected_paths, "CPCV path metrics do not match seven paths")
    path_source = {x["path_id"]: x for x in split["cpcv"]["paths"]}
    for row in paths.itertuples():
        expected = path_source[str(row.path_id)]
        require(list(row.split_ids) == expected["split_ids"], f"{row.path_id}: split binding mismatch")
        require(list(row.group_coverage) == expected["group_coverage"],
                f"{row.path_id}: group coverage mismatch")
        require(int(row.n_days) > 0 and math.isfinite(float(row.rank_ic_mean)),
                f"{row.path_id}: path metric is unevaluable")

    certificate = {
        "schema_version": "certalpha.stock-date-model-isolation-certificate/v1",
        "status": "STOCK_DATE_MODEL_ISOLATION_VALIDATED",
        "active_effect_evidence_eligible": False,
        "execution_manifest_sha256": got_manifest_hash,
        "execution_manifest_file_sha256": sha_file(manifest_path),
        "verification_code_sha256": sha_file(Path(__file__)),
        "protocol_sha256": sha_file(protocol_path),
        "split_manifest_sha256": sha_file(split_path),
        "data_manifest_sha256": tm.batch_data_manifest_hash(),
        "verified_counts": {
            "outer_splits": len(expected_outer),
            "inner_alpha_evaluations": len(expected_inner_keys),
            "cpcv_train_only_inner_splits": len(cpcv_inner_entries),
            "cpcv_train_only_alpha_evaluations": len(expected_cpcv_inner_keys),
            "cpcv_splits": len(expected_cpcv),
            "cpcv_paths": len(expected_paths),
            "prediction_artifacts": len(expected_outer) + len(expected_cpcv),
        },
        "holdout": {
            "start": protocol["data"]["holdout_start"],
            "access_count": 0,
            "opened": False,
        },
        "claim_boundary": (
            "This certificate validates stock-date split consumption and fold-local model "
            "execution, including per-CPCV-split train-only alpha selection, only. "
            "Candidate-meta-model isolation, economic effectiveness, costs, "
            "Point-in-Time source correctness and sealed-holdout success remain separate claims."
        ),
    }
    certificate["certificate_sha256"] = content_hash(certificate)
    return certificate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    certificate = verify(args.run, args.split_manifest, args.protocol)
    stored = json.loads((args.run / "stock_date_model_isolation_certificate.json").read_text(encoding="utf-8"))
    original_hash = stored.pop("certificate_sha256")
    require(content_hash(stored) == original_hash, "archived certificate self-hash mismatch")
    require(stored.pop("verification_code_sha256") == sha_file(ARCHIVED_SCRIPTS / Path(__file__).name),
            "archived verifier hash mismatch")
    observed = {k: v for k, v in certificate.items() if k not in ("certificate_sha256", "verification_code_sha256")}
    require(stored == observed, "archived certificate no longer matches the execution")
    print(json.dumps({"status": "HISTORICAL_CHECK_OK", "eligible_for_current_claims": False,
                      "archived_certificate_sha256": original_hash}, sort_keys=True))


if __name__ == "__main__":
    main()
