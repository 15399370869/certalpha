# -*- coding: utf-8 -*-
"""pku_distill — frozen D2 catr_RA 的解释性代理（D3，非模型重训）。

教师固定为 ``pku_oof_v1/predictions/oof_catr_RA.parquet``。本脚本只读取已
冻结的 OOF 预测；不读取标签参与任何选择或拟合，也不修改 D2 产物。对每个
outer fold：

1. 用该折前 70% 日期做特征筛选与透明决策树拟合；
2. 在余下 30% 日期报告对教师的时间后移保真度；
3. 用该折全体教师预测重拟合同一受限树，以导出解释面板与可读规则。

这是模型行为的事后解释，绝不是独立 alpha，也不能作为 B2 与 B1 的独立腿。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from certalpha import pku_data as tm  # noqa: E402
from certalpha import pku_factor_runtime as tf  # noqa: E402
from certalpha.orchestrator import compile_expression  # noqa: E402


RUNS = REPO / "certalpha_runs" / "pku_distill"
D2_EXP = REPO / "certalpha_runs" / "pku_ml" / "pku_oof_v1"
DEFAULT_FREEZE_SHA16 = "3ec59071a41a6d9b"
SEED = 42
INNER_TRAIN_SHARE = 0.70
MAX_SCREEN_ROWS = 160_000
MAX_FIT_ROWS = 220_000
TOP_FEATURES = 12
MAX_DEPTH = 4
MIN_SAMPLES_LEAF = 2_000


@dataclass(frozen=True)
class Source:
    """一个教师输入的可解释来源；alpha 是折内已冻结表达式。"""

    key: str
    label: str
    kind: str  # ``raw`` 或 ``alpha``
    expression: str | None = None
    direction: int = 1


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(4 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, obj: object) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str),
                   encoding="utf-8")
    os.replace(tmp, path)


def deterministic_sample(pos: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    if pos.size <= limit:
        return np.sort(pos)
    return np.sort(rng.choice(pos, size=limit, replace=False))


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 3:
        return float("nan")
    xv, yv = x[ok], y[ok]
    sx, sy = float(xv.std()), float(yv.std())
    if sx == 0.0 or sy == 0.0:
        return float("nan")
    return float(np.corrcoef(xv, yv)[0, 1])


def daily_rank_corr(dates: np.ndarray, left: np.ndarray, right: np.ndarray,
                    min_n: int = 30) -> tuple[float, int]:
    """逐日 Spearman 均值。仅作报告；不参与树/特征选择。"""
    frame = pd.DataFrame({"date": dates, "left": left, "right": right})
    vals: list[float] = []
    for _, g in frame.groupby("date", sort=False):
        g = g.replace([np.inf, -np.inf], np.nan).dropna()
        if len(g) >= min_n:
            value = g["left"].rank().corr(g["right"].rank())
            if pd.notna(value):
                vals.append(float(value))
    return (float(np.mean(vals)) if vals else float("nan"), len(vals))


def top_decile_overlap(dates: np.ndarray, teacher: np.ndarray,
                       proxy: np.ndarray, min_n: int = 100) -> tuple[float, int]:
    frame = pd.DataFrame({"date": dates, "teacher": teacher, "proxy": proxy})
    values: list[float] = []
    for _, g in frame.groupby("date", sort=False):
        g = g.replace([np.inf, -np.inf], np.nan).dropna()
        n = len(g)
        if n < min_n:
            continue
        k = max(1, int(np.ceil(n * 0.10)))
        a = set(g.nlargest(k, "teacher").index)
        b = set(g.nlargest(k, "proxy").index)
        values.append(len(a & b) / len(a | b))
    return (float(np.mean(values)) if values else float("nan"), len(values))


def tree_metrics(dates: np.ndarray, teacher: np.ndarray, proxy: np.ndarray,
                 label: np.ndarray) -> dict[str, float | int]:
    resid = teacher - proxy
    ss_res = float(np.sum(resid ** 2))
    centered = teacher - float(np.mean(teacher))
    ss_tot = float(np.sum(centered ** 2))
    teacher_label, n_label = daily_rank_corr(dates, teacher, label)
    proxy_label, _ = daily_rank_corr(dates, proxy, label)
    fidelity_rank, n_fidelity = daily_rank_corr(dates, teacher, proxy)
    top_overlap, n_top = top_decile_overlap(dates, teacher, proxy)
    return {
        "n_eval_rows": int(len(teacher)),
        "r2_teacher": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "rmse_teacher": float(np.sqrt(np.mean(resid ** 2))),
        "pearson_teacher": pearson(teacher, proxy),
        "daily_rank_corr_teacher": fidelity_rank,
        "n_rank_days": int(n_fidelity),
        "top_decile_jaccard": top_overlap,
        "n_top_days": int(n_top),
        # 仅旁证：绝不用于挑特征/树/深度，也不替代 D2 的冻结评分。
        "teacher_rankic_vs_label": teacher_label,
        "proxy_rankic_vs_label": proxy_label,
        "n_label_days": int(n_label),
    }


def validate_freeze(freeze_path: Path, expected_sha16: str) -> dict:
    actual = sha256(freeze_path)
    if not actual.startswith(expected_sha16):
        raise RuntimeError(
            f"冻结件哈希不匹配: expected prefix={expected_sha16}, actual={actual[:16]}"
        )
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    primary = freeze.get("primary", {})
    if primary.get("model") != "catr" or primary.get("featset") != "RA":
        raise RuntimeError(f"冻结件 primary 不是 catr_RA: {primary}")
    return {"path": str(freeze_path), "sha256": actual, "freeze": freeze}


def load_teacher(oof_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[int, pd.DatetimeIndex]]:
    oof = pd.read_parquet(oof_path)
    required = {"date", "code", "outer_fold", "prediction", "label"}
    miss = required - set(oof.columns)
    if miss:
        raise RuntimeError(f"OOF 缺列: {sorted(miss)}")
    if oof.duplicated(["date", "code"]).any():
        raise RuntimeError("OOF (date, code) 非唯一")
    oof["date"] = pd.to_datetime(oof["date"])
    teacher = oof.pivot(index="date", columns="code", values="prediction").sort_index()
    labels = oof.pivot(index="date", columns="code", values="label").reindex_like(teacher)
    folds = {int(k): pd.DatetimeIndex(pd.to_datetime(g["date"].unique())).sort_values()
             for k, g in oof.groupby("outer_fold", sort=True)}
    expected = {1, 2, 3, 4}
    if set(folds) != expected:
        raise RuntimeError(f"outer folds != {expected}: {sorted(folds)}")
    return teacher, labels, oof, folds


def raw_sources() -> list[Source]:
    manifest = tm.load_feature_manifest()
    names = sorted(sum(manifest["families"].values(), []))
    if len(names) != int(manifest.get('feature_count', len(names))) or len(set(names)) != len(names):
        raise RuntimeError(f"D2 R 特征清单异常: n={len(names)}, unique={len(set(names))}")
    return [Source(key=f"raw::{name}", label=name, kind="raw") for name in names]


def alpha_sources(fold: int) -> list[Source]:
    path = D2_EXP / "alpha" / f"fold{fold}_selected.json"
    selected = json.loads(path.read_text(encoding="utf-8"))
    top = selected.get("top", [])
    if len(top) != 20:
        raise RuntimeError(f"fold{fold} RA alpha 数量不是 20: {len(top)}")
    result = []
    for i, row in enumerate(top, 1):
        expression, direction = row["expression"], int(row["direction"])
        result.append(Source(key=f"alpha::{i}", label=f"alpha_{i:02d}: {expression} × {direction:+d}",
                             kind="alpha", expression=expression, direction=direction))
    return result


def make_alpha_panel() -> tuple[pd.DataFrame, pd.Index]:
    """一次建立表达式求值所需的原始 K 线多字段面板。"""
    panel = tf.build_multifield_panel("train", end=pd.Timestamp(tm.FINAL_VAL_START) - pd.Timedelta(days=1))
    base_cols = panel.xs("close", axis=1, level="field").columns
    return panel, base_cols


def source_values(source: Source, dates: pd.DatetimeIndex, codes: pd.Index,
                  flat_pos: np.ndarray, panel: pd.DataFrame | None,
                  base_cols: pd.Index | None) -> np.ndarray:
    """只提取要求的格点，避免将 87 个面板同时置于内存。"""
    if source.kind == "raw":
        name = source.key.split("::", 1)[1]
        path = tm.DATA / "features" / f"{name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
        tm.verify_batch_manifest_binding(path)
        frame = pd.read_parquet(path).reindex(index=dates, columns=codes)
        arr = frame.to_numpy(np.float32, copy=False).ravel()[flat_pos]
        return np.asarray(arr, dtype=np.float32)
    if panel is None or base_cols is None or source.expression is None:
        raise RuntimeError("alpha source 缺少表达式面板")
    factor = compile_expression(tf._Spec(source.expression), panel)(panel)
    if isinstance(factor, pd.Series):
        factor = factor.to_frame()
    frame = factor.reindex(index=dates, columns=base_cols).reindex(columns=codes)
    arr = frame.to_numpy(np.float32, copy=False).ravel()[flat_pos]
    return np.asarray(arr * np.int32(source.direction), dtype=np.float32)


def build_matrix(sources: list[Source], dates: pd.DatetimeIndex, codes: pd.Index,
                 flat_pos: np.ndarray, panel: pd.DataFrame | None,
                 base_cols: pd.Index | None, progress) -> np.ndarray:
    result = np.empty((len(flat_pos), len(sources)), dtype=np.float32)
    for j, source in enumerate(sources):
        result[:, j] = source_values(source, dates, codes, flat_pos, panel, base_cols)
        progress(f"source {j + 1}/{len(sources)}: {source.label}")
    return result


def impute_fit_predict(x_fit: np.ndarray, y_fit: np.ndarray, x_predict: np.ndarray,
                        seed: int) -> tuple[DecisionTreeRegressor, np.ndarray, np.ndarray]:
    med = np.nanmedian(x_fit, axis=0).astype(np.float32)
    med[~np.isfinite(med)] = 0.0
    x_fit = np.where(np.isfinite(x_fit), x_fit, med)
    x_predict = np.where(np.isfinite(x_predict), x_predict, med)
    model = DecisionTreeRegressor(max_depth=MAX_DEPTH, min_samples_leaf=MIN_SAMPLES_LEAF,
                                  random_state=seed, criterion="squared_error")
    model.fit(x_fit, y_fit)
    return model, model.predict(x_predict), med


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="pku_distill_v1", help="certalpha_runs/pku_distill/ 下的目录")
    ap.add_argument("--freeze-sha16", default=DEFAULT_FREEZE_SHA16)
    ap.add_argument("--screen-rows", type=int, default=MAX_SCREEN_ROWS)
    ap.add_argument("--fit-rows", type=int, default=MAX_FIT_ROWS)
    ap.add_argument("--top-features", type=int, default=TOP_FEATURES)
    args = ap.parse_args()
    if not (1 <= args.top_features <= 87):
        raise SystemExit("--top-features 必须在 1..87")

    out = RUNS / args.out
    rules_dir, metrics_dir, pred_dir = out / "rules", out / "metrics", out / "predictions"
    for path in (rules_dir, metrics_dir, pred_dir):
        path.mkdir(parents=True, exist_ok=True)
    log_path = out / "pku_distill.log"
    log = log_path.open("a", encoding="utf-8")

    def say(msg: str) -> None:
        line = f"[pku_distill] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    started = time.time()
    try:
        freeze_path = D2_EXP / "model_freeze.json"
        freeze_info = validate_freeze(freeze_path, args.freeze_sha16)
        oof_path = D2_EXP / "predictions" / "oof_catr_RA.parquet"
        expected_oof = freeze_info["freeze"]["primary"].get("oof_sha16")
        actual_oof = sha256(oof_path)
        if expected_oof and not actual_oof.startswith(expected_oof):
            raise RuntimeError(f"教师 OOF 哈希不匹配: expected={expected_oof}, actual={actual_oof[:16]}")
        say(f"freeze verified sha16={freeze_info['sha256'][:16]} teacher={actual_oof[:16]}")

        teacher, labels, _, fold_dates = load_teacher(oof_path)
        dates, codes = teacher.index, teacher.columns
        flat_teacher = teacher.to_numpy(np.float64, copy=False).ravel()
        flat_label = labels.to_numpy(np.float64, copy=False).ravel()
        flat_proxy = np.full(flat_teacher.size, np.nan, dtype=np.float64)
        fold_by_date = {d: fold for fold, ds in fold_dates.items() for d in ds}
        raw = raw_sources()
        panel, base_cols = make_alpha_panel()
        summaries: list[dict] = []
        input_hashes = {
            "model_freeze.json": freeze_info["sha256"],
            "oof_catr_RA.parquet": actual_oof,
            "feature_manifest.json": sha256(tm.DATA / "feature_manifest.json"),
            "scripts/pku_distill.py": sha256(Path(__file__)),
        }

        for fold in sorted(fold_dates):
            fold_day_mask = dates.isin(fold_dates[fold])
            full_pos = np.flatnonzero(np.repeat(fold_day_mask, len(codes)) & np.isfinite(flat_teacher))
            day_at_pos = dates.to_numpy()[full_pos // len(codes)]
            uniq_days = pd.DatetimeIndex(pd.unique(day_at_pos)).sort_values()
            cut = max(1, int(np.floor(len(uniq_days) * INNER_TRAIN_SHARE)))
            train_days, eval_days = uniq_days[:cut], uniq_days[cut:]
            train_pos = full_pos[np.isin(day_at_pos, train_days)]
            eval_pos = full_pos[np.isin(day_at_pos, eval_days)]
            if not len(train_pos) or not len(eval_pos):
                raise RuntimeError(f"fold{fold} 内部时间切分为空")
            rng = np.random.default_rng(SEED + fold)
            screen_train = deterministic_sample(train_pos, args.screen_rows, rng)
            screen_pos = np.sort(np.concatenate((screen_train,
                                                 deterministic_sample(eval_pos, args.screen_rows, rng))))
            screen_is_train = np.isin(screen_pos, screen_train)
            sources = raw + alpha_sources(fold)
            alpha_path = D2_EXP / "alpha" / f"fold{fold}_selected.json"
            input_hashes[f"alpha/fold{fold}_selected.json"] = sha256(alpha_path)
            say(f"fold{fold}: all={len(full_pos)} train_days={len(train_days)} eval_days={len(eval_days)}; screening {len(sources)} sources")
            x_screen = build_matrix(sources, dates, codes, screen_pos, panel, base_cols,
                                    lambda m: say(f"fold{fold} screen {m}"))
            y_screen = flat_teacher[screen_pos]
            rows = []
            for j, source in enumerate(sources):
                value = pearson(x_screen[screen_is_train, j], y_screen[screen_is_train])
                rows.append({"fold": fold, "source": source.key, "label": source.label,
                             "kind": source.kind, "screen_pearson_teacher": value,
                             "abs_screen_pearson_teacher": abs(value) if np.isfinite(value) else -1.0})
            screen_df = pd.DataFrame(rows).sort_values("abs_screen_pearson_teacher", ascending=False)
            selected_keys = screen_df.head(args.top_features)["source"].tolist()
            selected = [next(s for s in sources if s.key == key) for key in selected_keys]
            screen_df["selected"] = screen_df["source"].isin(selected_keys)
            screen_df.to_csv(metrics_dir / f"fold{fold}_feature_screen.csv", index=False)
            say(f"fold{fold}: selected {len(selected)} sources; materializing full feature matrix")
            x_all = build_matrix(selected, dates, codes, full_pos, panel, base_cols,
                                 lambda m: say(f"fold{fold} full {m}"))
            fit_sel = deterministic_sample(np.flatnonzero(np.isin(full_pos, train_pos)), args.fit_rows, rng)
            eval_sel = np.flatnonzero(np.isin(full_pos, eval_pos))
            y_all = flat_teacher[full_pos]

            # 时间后移保真度：筛选、阈值与树均仅在内部前段拟合。
            cross_tree, cross_pred, _ = impute_fit_predict(x_all[fit_sel], y_all[fit_sel],
                                                             x_all[eval_sel], SEED + fold)
            eval_dates = dates.to_numpy()[full_pos[eval_sel] // len(codes)]
            fidelity = tree_metrics(eval_dates, y_all[eval_sel], cross_pred,
                                    flat_label[full_pos[eval_sel]])

            # 导出用树：仅拟合冻结教师，不引入真实标签；它用于规则与代理面板。
            deploy_sel = deterministic_sample(np.arange(len(full_pos)), args.fit_rows, rng)
            deploy_tree, deploy_pred, medians = impute_fit_predict(x_all[deploy_sel], y_all[deploy_sel],
                                                                     x_all, SEED + 10_000 + fold)
            flat_proxy[full_pos] = deploy_pred
            rule_text = export_text(deploy_tree, feature_names=[s.label for s in selected], decimals=6)
            (rules_dir / f"fold{fold}_tree.txt").write_text(rule_text, encoding="utf-8")
            importances = pd.DataFrame({"source": [s.key for s in selected],
                                        "label": [s.label for s in selected],
                                        "kind": [s.kind for s in selected],
                                        "importance": deploy_tree.feature_importances_,
                                        "train_median_for_missing": medians}) \
                .sort_values("importance", ascending=False)
            importances.to_csv(rules_dir / f"fold{fold}_feature_importance.csv", index=False)
            fidelity.update({"fold": fold, "n_full_rows": int(len(full_pos)),
                             "n_fit_rows": int(len(fit_sel)), "n_deploy_fit_rows": int(len(deploy_sel)),
                             "inner_train_end": str(train_days[-1].date()),
                             "inner_eval_start": str(eval_days[0].date()),
                             "n_leaves": int(deploy_tree.get_n_leaves()),
                             "tree_depth": int(deploy_tree.get_depth()),
                             "n_selected_raw": int(sum(s.kind == "raw" for s in selected)),
                             "n_selected_alpha": int(sum(s.kind == "alpha" for s in selected))})
            summaries.append(fidelity)
            say(f"fold{fold}: temporal fidelity r2={fidelity['r2_teacher']:.4f} "
                f"rank={fidelity['daily_rank_corr_teacher']:.4f} "
                f"top10-jaccard={fidelity['top_decile_jaccard']:.4f}")

        if not np.isfinite(flat_proxy).all():
            raise RuntimeError(f"代理面板仍有 {int((~np.isfinite(flat_proxy)).sum())} 个缺口")
        proxy_panel = pd.DataFrame(flat_proxy.reshape(teacher.shape), index=dates, columns=codes)
        proxy_panel.to_parquet(pred_dir / "distill_oof_panel.parquet")
        long = pd.DataFrame({"date": np.repeat(dates.to_numpy(), len(codes)),
                             "code": np.tile(codes.to_numpy(), len(dates)),
                             "outer_fold": [fold_by_date[d] for d in np.repeat(dates.to_numpy(), len(codes))],
                             "teacher_prediction": flat_teacher,
                             "distill_prediction": flat_proxy,
                             "label": flat_label})
        long = long[np.isfinite(long["teacher_prediction"])].reset_index(drop=True)
        long.to_parquet(pred_dir / "distill_oof_long.parquet", index=False)
        summary = pd.DataFrame(summaries).sort_values("fold")
        summary.to_csv(metrics_dir / "temporal_fidelity_summary.csv", index=False)
        total = tree_metrics(long["date"].to_numpy(), long["teacher_prediction"].to_numpy(),
                             long["distill_prediction"].to_numpy(), long["label"].to_numpy())
        total.update({"scope": "all_oof_deployment_proxy", "warning":
                      "deployment proxy uses each fold's full teacher OOF for interpretation; "
                      "use temporal_fidelity_summary.csv for out-of-time fidelity."})
        atomic_json(metrics_dir / "deployment_proxy_summary.json", total)
        manifest = {
            "kind": "D3 explanatory distillation only",
            "teacher": "D2 frozen catr_RA OOF",
            "freeze_sha256": freeze_info["sha256"],
            "freeze_sha16": freeze_info["sha256"][:16],
            "teacher_oof_sha256": actual_oof,
            "teacher_oof_sha16": actual_oof[:16],
            "head_at_start": os.popen(f'git -C "{REPO}" rev-parse --short HEAD').read().strip(),
            "protocol": {"seed": SEED, "inner_train_share": INNER_TRAIN_SHARE,
                         "screen_rows": args.screen_rows, "fit_rows": args.fit_rows,
                         "top_features": args.top_features, "tree_max_depth": MAX_DEPTH,
                         "min_samples_leaf": MIN_SAMPLES_LEAF},
            "input_sha256": input_hashes,
            "outputs": {"panel": "predictions/distill_oof_panel.parquet",
                        "long": "predictions/distill_oof_long.parquet",
                        "temporal_fidelity": "metrics/temporal_fidelity_summary.csv",
                        "rules": "rules/fold*_tree.txt"},
            "limitations": [
                "代理仅拟合冻结教师预测，不是重新训练的收益预测模型。",
                "解释腿与 B1 教师高度相关，不得在 B2 中作为独立信号腿宣称增量。",
                "部署代理的同折全量拟合仅供解释；时间后移保真度以 temporal_fidelity_summary.csv 为准。",
            ],
            "completed_at": time.strftime("%F %T"), "elapsed_s": round(time.time() - started, 1),
        }
        atomic_json(out / "manifest.json", manifest)
        say(f"DONE {time.time() - started:.1f}s -> {out}")
    finally:
        log.close()


if __name__ == "__main__":
    main()
