#!/usr/bin/env python3
"""Execute the frozen dual-isolation matrix with a transparent Ridge baseline.

Only registered CSMAR ``panel_train`` and feature panels are read.  The sealed
``panel_test`` is never opened.  All fitting is expressed as train-date-only
sufficient statistics so the evidence can state exactly which dates fitted a
coefficient vector.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from certalpha import pku_data as tm  # noqa: E402
from certalpha.dual_isolation import canonical_json, content_hash, purge_positions  # noqa: E402

DEFAULT_SPLIT = REPO / "certalpha_runs" / "dual_isolation" / "split_manifest.json"
DEFAULT_PROTOCOL = REPO / "profiles" / "pku_certalpha" / "dual_isolation_model_protocol_v1_1.json"
DEFAULT_OUT = REPO / "certalpha_runs" / "dual_isolation_model" / "ridge_v2"


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def date_hash(values: list[str]) -> str:
    return content_hash(values)


def metric_summary(daily_ic: list[float], daily_turnover: list[float]) -> dict[str, Any]:
    x = np.asarray([v for v in daily_ic if math.isfinite(v)], dtype=float)
    to = np.asarray([v for v in daily_turnover if math.isfinite(v)], dtype=float)
    return {
        "n_days": int(x.size),
        "rank_ic_mean": float(x.mean()) if x.size else None,
        "rank_ic_std": float(x.std(ddof=1)) if x.size > 1 else None,
        "icir": float(x.mean() / x.std(ddof=1)) if x.size > 1 and x.std(ddof=1) > 0 else None,
        "positive_ic_share": float((x > 0).mean()) if x.size else None,
        "turnover_mean": float(to.mean()) if to.size else None,
    }


class RidgeExecution:
    def __init__(self, split: dict[str, Any], protocol: dict[str, Any], out: Path):
        self.split = split
        self.protocol = protocol
        self.out = out
        self.out.mkdir(parents=True, exist_ok=False)
        self.pred_dir = out / "predictions"
        self.pred_dir.mkdir()
        self.started = time.time()

        # This is the only market-panel entry point in this executor.
        close_full = tm.load_panel("train", "close")
        close, y5 = tm.development_forward_returns(close_full, horizon=5)
        limit_up = tm.load_panel("train", "flag_limit_up").reindex_like(close)
        self.close = close
        self.y5 = y5
        self.idx = close.index
        self.cols = close.columns
        self.date_pos = {d.date().isoformat(): i for i, d in enumerate(self.idx)}
        expected_dates = set(self.date_pos)
        split_dates = {
            d for s in split["outer_splits"] for d in s["train_dates"] + s["test_dates"]
        }
        if not split_dates <= expected_dates:
            raise RuntimeError("split manifest contains dates absent from registered train panel")
        if any(d >= protocol["data"]["holdout_start"] for d in split_dates):
            raise RuntimeError("development split reaches sealed holdout")

        feature_manifest = tm.load_feature_manifest()
        self.feature_names = sorted(sum(feature_manifest["families"].values(), []))
        if len(self.feature_names) != int(protocol["features"]["expected_count"]):
            raise RuntimeError("registered feature count differs from frozen model protocol")
        t, n, f = len(self.idx), len(self.cols), len(self.feature_names)
        self.features = np.empty((t, n, f), dtype=np.float32)
        for j, name in enumerate(self.feature_names):
            panel = tm.load_registered_parquet(tm.DATA / "features" / f"{name}.parquet")
            panel = panel.reindex(index=self.idx, columns=self.cols)
            ranked = panel.rank(axis=1, pct=True, method="average").to_numpy(np.float32)
            ranked = ranked * np.float32(2.0) - np.float32(1.0)
            ranked[~np.isfinite(ranked)] = 0.0
            self.features[:, :, j] = ranked
            del panel, ranked
            if (j + 1) % 5 == 0:
                print(f"[features] {j + 1}/{f}", flush=True)

        yr = y5.rank(axis=1, pct=True, method="average").to_numpy(np.float32)
        self.target = yr * np.float32(2.0) - np.float32(1.0)
        close_ok = np.isfinite(close.to_numpy()) & (close.to_numpy() > 0)
        self.train_mask = close_ok & np.isfinite(self.target) & (limit_up.to_numpy() == 0)
        self.predict_mask = close_ok
        self.p = f + 1
        self.daily_xtx = np.zeros((t, self.p, self.p), dtype=np.float64)
        self.daily_xty = np.zeros((t, self.p), dtype=np.float64)
        self.daily_n = np.zeros(t, dtype=np.int32)
        for day in range(t):
            m = self.train_mask[day]
            count = int(m.sum())
            if count < int(protocol["evaluation"]["minimum_stocks_per_day"]):
                continue
            x = self.features[day, m].astype(np.float64, copy=False)
            y = self.target[day, m].astype(np.float64, copy=False)
            scale = 1.0 / count
            self.daily_xtx[day, :f, :f] = (x.T @ x) * scale
            sx = x.sum(axis=0) * scale
            self.daily_xtx[day, :f, f] = sx
            self.daily_xtx[day, f, :f] = sx
            self.daily_xtx[day, f, f] = 1.0
            self.daily_xty[day, :f] = (x.T @ y) * scale
            self.daily_xty[day, f] = y.sum() * scale
            self.daily_n[day] = count
        self.feature_manifest = feature_manifest
        self.data_manifest_sha256 = tm.batch_data_manifest_hash()

    def positions(self, dates: list[str]) -> np.ndarray:
        try:
            return np.asarray([self.date_pos[d] for d in dates], dtype=np.int32)
        except KeyError as exc:
            raise RuntimeError(f"date absent from train panel: {exc.args[0]}") from exc

    def fit(self, dates: list[str], alpha: float) -> np.ndarray:
        pos = self.positions(dates)
        if np.any(self.daily_n[pos] == 0):
            raise RuntimeError("training split contains an unevaluable date")
        a = self.daily_xtx[pos].sum(axis=0)
        b = self.daily_xty[pos].sum(axis=0)
        penalty = np.eye(self.p, dtype=np.float64) * float(alpha)
        penalty[-1, -1] = 0.0
        try:
            return np.linalg.solve(a + penalty, b)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(a + penalty) @ b

    def cpcv_inner_splits(self, cpcv_split: dict[str, Any]) -> list[dict[str, Any]]:
        """Build train-only leave-one-group-out selection folds for one CPCV split."""
        cpcv_train = set(cpcv_split["train_dates"])
        test_groups = set(map(int, cpcv_split["test_group_ids"]))
        calendar = [d.date().isoformat() for d in self.idx]
        entries: list[dict[str, Any]] = []
        for group in self.split["cpcv"]["groups"]:
            group_id = int(group["group_id"])
            if group_id in test_groups:
                continue
            validation_dates = [
                d for d in calendar if group["start"] <= d <= group["end"] and d in cpcv_train
            ]
            validation_positions = self.positions(validation_dates).tolist()
            validation_set = set(validation_dates)
            raw_train_dates = [d for d in cpcv_split["train_dates"] if d not in validation_set]
            raw_train_positions = self.positions(raw_train_dates).tolist()
            purged = purge_positions(
                raw_train_positions,
                validation_positions,
                horizon=int(self.protocol["label"]["horizon_trading_days"]),
                embargo_days=5,
                calendar_size=len(calendar),
            )
            train_dates = [calendar[p] for p in purged.train]
            entry = {
                "inner_split_id": f"{cpcv_split['split_id']}_inner_group_{group_id}",
                "parent_cpcv_split_id": cpcv_split["split_id"],
                "validation_group_id": group_id,
                "train_dates": train_dates,
                "validation_dates": validation_dates,
                "purged_dates": [calendar[p] for p in purged.purged],
                "embargoed_dates": [calendar[p] for p in purged.embargoed],
                "train_dates_sha256": date_hash(train_dates),
                "validation_dates_sha256": date_hash(validation_dates),
            }
            entry["split_sha256"] = content_hash(entry)
            entries.append(entry)
        if len(entries) != 6:
            raise RuntimeError(f"{cpcv_split['split_id']}: expected six train-only selection folds")
        return entries

    def score(self, beta: np.ndarray, dates: list[str], save_path: Path | None = None) -> dict[str, Any]:
        pos = self.positions(dates)
        pred_matrix = np.full((len(pos), len(self.cols)), np.nan, dtype=np.float32)
        daily_rows: list[dict[str, Any]] = []
        previous_top: set[str] | None = None
        top_k = int(self.protocol["evaluation"]["top_k_for_turnover"])
        for row_no, day in enumerate(pos):
            m_pred = self.predict_mask[day]
            values = self.features[day, m_pred].astype(np.float64, copy=False) @ beta[:-1] + beta[-1]
            pred_matrix[row_no, m_pred] = values.astype(np.float32)
            m_eval = m_pred & np.isfinite(self.target[day])
            pv = pred_matrix[row_no, m_eval].astype(np.float64)
            yv = self.target[day, m_eval].astype(np.float64)
            if pv.size >= int(self.protocol["evaluation"]["minimum_stocks_per_day"]):
                rp = rankdata(pv, method="average")
                ic = float(np.corrcoef(rp, yv)[0, 1])
                codes = self.cols[m_eval]
                take = min(top_k, len(pv))
                order = np.argpartition(pv, -take)[-take:]
                top = {str(codes[i]) for i in order}
                turnover = None
                if previous_top is not None:
                    union = previous_top | top
                    turnover = 1.0 - len(previous_top & top) / len(union) if union else 0.0
                previous_top = top
            else:
                ic, turnover = float("nan"), None
            daily_rows.append({
                "date": dates[row_no],
                "rank_ic": None if not math.isfinite(ic) else ic,
                "turnover_top30": turnover,
                "n_eval": int(m_eval.sum()),
            })
        if save_path is not None:
            np.savez_compressed(
                save_path,
                dates=np.asarray(dates, dtype="U10"),
                predictions=pred_matrix,
                codes=np.asarray([str(c) for c in self.cols], dtype="U16"),
            )
        summary = metric_summary(
            [r["rank_ic"] for r in daily_rows if r["rank_ic"] is not None],
            [r["turnover_top30"] for r in daily_rows if r["turnover_top30"] is not None],
        )
        return {"summary": summary, "daily": daily_rows}

    def run(self) -> dict[str, Any]:
        from certalpha.dual_isolation import RETIRED_REASON
        if RETIRED_REASON:
            raise RuntimeError(RETIRED_REASON)
        alphas = [float(x) for x in self.protocol["model"]["alpha_grid"]]
        inner_rows: list[dict[str, Any]] = []
        preprocessing: list[dict[str, Any]] = []
        outer_metrics: list[dict[str, Any]] = []
        selected_alphas: list[float] = []

        for outer in self.split["outer_splits"]:
            outer_id = outer["split_id"]
            scores = {alpha: [] for alpha in alphas}
            for inner in self.split["inner_splits"][outer_id]:
                for alpha in alphas:
                    beta = self.fit(inner["train_dates"], alpha)
                    result = self.score(beta, inner["test_dates"])
                    value = result["summary"]["rank_ic_mean"]
                    scores[alpha].append(float(value) if value is not None else float("-inf"))
                    inner_rows.append({
                        "outer_split_id": outer_id,
                        "inner_split_id": inner["split_id"],
                        "alpha": alpha,
                        "rank_ic_mean": value,
                        "n_days": result["summary"]["n_days"],
                        "train_dates_sha256": date_hash(inner["train_dates"]),
                        "test_dates_sha256": date_hash(inner["test_dates"]),
                    })
            alpha_means = {a: float(np.mean(v)) for a, v in scores.items()}
            selected = sorted(alphas, key=lambda a: (-alpha_means[a], a))[0]
            selected_alphas.append(selected)
            beta = self.fit(outer["train_dates"], selected)
            pred_path = self.pred_dir / f"{outer_id}.npz"
            result = self.score(beta, outer["test_dates"], pred_path)
            outer_metrics.append({
                "split_id": outer_id,
                "selected_alpha": selected,
                "inner_mean_rankic_by_alpha": {str(a): alpha_means[a] for a in alphas},
                **result["summary"],
                "train_dates_sha256": date_hash(outer["train_dates"]),
                "test_dates_sha256": date_hash(outer["test_dates"]),
                "prediction_file": pred_path.relative_to(self.out).as_posix(),
                "prediction_sha256": sha_file(pred_path),
                "coefficient_sha256": hashlib.sha256(beta.tobytes()).hexdigest(),
            })
            preprocessing.append({
                "split_id": outer_id,
                "train_dates_sha256": date_hash(outer["train_dates"]),
                "fit_start": outer["train_dates"][0],
                "fit_end": outer["train_dates"][-1],
                "n_fit_dates": len(outer["train_dates"]),
                "feature_names": self.feature_names,
                "feature_transform": self.protocol["preprocessing"]["transform"],
                "missing_value": self.protocol["preprocessing"]["missing_value"],
                "feature_selection": "all_registered_features_frozen",
                "pca": "disabled",
                "selected_alpha": selected,
                "selection_split_ids": [x["split_id"] for x in self.split["inner_splits"][outer_id]],
                "test_dates_used_for_fit_or_selection": 0,
            })
            print(f"[outer] {outer_id} alpha={selected} ic={result['summary']['rank_ic_mean']}", flush=True)

        cpcv_metrics: list[dict[str, Any]] = []
        cpcv_inner_rows: list[dict[str, Any]] = []
        cpcv_inner_manifest: list[dict[str, Any]] = []
        cpcv_selected_alphas: dict[str, float] = {}
        daily_by_split: dict[str, list[dict[str, Any]]] = {}
        for no, split in enumerate(self.split["cpcv"]["splits"], 1):
            inner_entries = self.cpcv_inner_splits(split)
            cpcv_inner_manifest.extend(inner_entries)
            scores = {alpha: [] for alpha in alphas}
            for inner in inner_entries:
                for alpha in alphas:
                    beta_inner = self.fit(inner["train_dates"], alpha)
                    inner_result = self.score(beta_inner, inner["validation_dates"])
                    value = inner_result["summary"]["rank_ic_mean"]
                    scores[alpha].append(float(value) if value is not None else float("-inf"))
                    cpcv_inner_rows.append({
                        "parent_cpcv_split_id": split["split_id"],
                        "inner_split_id": inner["inner_split_id"],
                        "validation_group_id": inner["validation_group_id"],
                        "alpha": alpha,
                        "rank_ic_mean": value,
                        "n_days": inner_result["summary"]["n_days"],
                        "train_dates_sha256": inner["train_dates_sha256"],
                        "validation_dates_sha256": inner["validation_dates_sha256"],
                    })
            alpha_means = {a: float(np.mean(v)) for a, v in scores.items()}
            selected = sorted(alphas, key=lambda a: (-alpha_means[a], a))[0]
            cpcv_selected_alphas[split["split_id"]] = selected
            beta = self.fit(split["train_dates"], selected)
            pred_path = self.pred_dir / f"{split['split_id']}.npz"
            result = self.score(beta, split["test_dates"], pred_path)
            daily_by_split[split["split_id"]] = result["daily"]
            cpcv_metrics.append({
                "split_id": split["split_id"],
                "test_group_ids": split["test_group_ids"],
                "selected_alpha": selected,
                "inner_mean_rankic_by_alpha": {str(a): alpha_means[a] for a in alphas},
                **result["summary"],
                "train_dates_sha256": date_hash(split["train_dates"]),
                "test_dates_sha256": date_hash(split["test_dates"]),
                "prediction_file": pred_path.relative_to(self.out).as_posix(),
                "prediction_sha256": sha_file(pred_path),
                "coefficient_sha256": hashlib.sha256(beta.tobytes()).hexdigest(),
            })
            print(f"[cpcv] {no}/28 {split['split_id']} alpha={selected} ic={result['summary']['rank_ic_mean']}", flush=True)

        path_metrics: list[dict[str, Any]] = []
        for path in self.split["cpcv"]["paths"]:
            daily = [row for split_id in path["split_ids"] for row in daily_by_split[split_id]]
            dates = [row["date"] for row in daily]
            if len(dates) != len(set(dates)):
                raise RuntimeError(f"{path['path_id']}: CPCV path contains duplicate dates")
            daily.sort(key=lambda row: row["date"])
            summary = metric_summary(
                [row["rank_ic"] for row in daily if row["rank_ic"] is not None],
                [row["turnover_top30"] for row in daily if row["turnover_top30"] is not None],
            )
            path_metrics.append({
                "path_id": path["path_id"],
                "split_ids": path["split_ids"],
                "group_coverage": path["group_coverage"],
                "daily_date_sha256": date_hash([row["date"] for row in daily]),
                **summary,
            })

        pd.DataFrame(inner_rows).to_parquet(self.out / "inner_selection_results.parquet", index=False)
        pd.DataFrame(cpcv_inner_rows).to_parquet(
            self.out / "cpcv_inner_selection_results.parquet", index=False
        )
        write_json(self.out / "cpcv_inner_split_manifest.json", {
            "schema_version": "certalpha.cpcv-inner-selection/v1",
            "entries": cpcv_inner_manifest,
            "rule": self.protocol["selection"]["cpcv_alpha_rule"],
        })
        pd.DataFrame(outer_metrics).to_parquet(self.out / "outer_metrics.parquet", index=False)
        pd.DataFrame(cpcv_metrics).to_parquet(self.out / "cpcv_split_metrics.parquet", index=False)
        pd.DataFrame(path_metrics).to_parquet(self.out / "cpcv_path_metrics.parquet", index=False)
        write_json(self.out / "preprocessing_fit_manifest.json", {
            "schema_version": "certalpha.fold-local-preprocessing/v1",
            "entries": preprocessing,
            "claim_boundary": "Every listed model fit and alpha selection uses only registered train dates. The daily rank transform is stateless across dates.",
        })
        return {
            "selected_alphas": selected_alphas,
            "cpcv_selected_alphas": cpcv_selected_alphas,
            "outer_metrics": outer_metrics,
            "cpcv_split_metrics": cpcv_metrics,
            "cpcv_path_metrics": path_metrics,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    from certalpha.dual_isolation import RETIRED_REASON
    if RETIRED_REASON:
        parser.error(RETIRED_REASON)
    if args.out.exists():
        raise RuntimeError(f"output exists; immutable runs require a new directory: {args.out}")
    split = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    runner = RidgeExecution(split, protocol, args.out)
    write_json(args.out / "execution_protocol.json", {
        **protocol,
        "protocol_file_sha256": sha_file(args.protocol),
        "split_manifest_file_sha256": sha_file(args.split_manifest),
        "split_layer_sha256": split["layer_sha256"],
    })
    result = runner.run()

    artifact_paths = sorted(
        p for p in args.out.rglob("*") if p.is_file() and p.name != "execution_manifest.json"
    )
    artifacts = [
        {"rel": p.relative_to(args.out).as_posix(), "bytes": p.stat().st_size, "sha256": sha_file(p)}
        for p in artifact_paths
    ]
    manifest = {
        "schema_version": "certalpha.model-isolation-execution/v1",
        "status": "execution_complete_pending_independent_verification",
        "model": "weighted_ridge_closed_form",
        "protocol_sha256": sha_file(args.protocol),
        "split_manifest_sha256": sha_file(args.split_manifest),
        "split_layer_sha256": split["layer_sha256"],
        "data_manifest_sha256": runner.data_manifest_sha256,
        "feature_manifest_sha256": content_hash(runner.feature_manifest),
        "code_sha256": sha_file(Path(__file__)),
        "holdout_start": protocol["data"]["holdout_start"],
        "holdout_access_count": 0,
        "holdout_opened": False,
        "outer_split_ids": [x["split_id"] for x in split["outer_splits"]],
        "inner_split_ids": [
            x["split_id"] for outer in split["inner_splits"].values() for x in outer
        ],
        "cpcv_split_ids": [x["split_id"] for x in split["cpcv"]["splits"]],
        "cpcv_path_ids": [x["path_id"] for x in split["cpcv"]["paths"]],
        "selected_alphas": result["selected_alphas"],
        "cpcv_selected_alphas": result["cpcv_selected_alphas"],
        "artifacts": artifacts,
        "elapsed_seconds": round(time.time() - runner.started, 3),
        "claim_boundary": protocol["claim_boundary"],
    }
    body = dict(manifest)
    manifest["manifest_sha256"] = content_hash(body)
    write_json(args.out / "execution_manifest.json", manifest)
    print(canonical_json({
        "status": manifest["status"],
        "out": str(args.out),
        "manifest_sha256": manifest["manifest_sha256"],
        "elapsed_seconds": manifest["elapsed_seconds"],
    }))


if __name__ == "__main__":
    main()
