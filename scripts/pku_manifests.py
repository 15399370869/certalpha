# -*- coding: utf-8 -*-
"""pku_manifests — 生成北京复赛代表运行的四份 manifest + 协议副本 (收口步, 只读实验产物)。

certalpha_runs/pku_ml/<exp>/protocol.json / feature_manifest.json /
fold_manifest.json / model_manifest.json
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pku_ml as pm  # noqa: E402
from certalpha import pku_data as tm  # noqa: E402

RUNS = REPO / "certalpha_runs" / "pku_ml"


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="pku_oof_v1")
    args = ap.parse_args()
    EXP = RUNS / args.exp

    # ---- protocol 副本 ----
    v1 = REPO / "profiles" / "pku_certalpha" / "ml_protocol_v1.json"
    v11 = REPO / "profiles" / "pku_certalpha" / "ml_protocol_v1.1.json"
    v12 = REPO / "profiles" / "pku_certalpha" / "ml_protocol_v1.2.json"
    proto = {"v1": json.loads(v1.read_text(encoding="utf-8")),
             "v1.1": json.loads(v11.read_text(encoding="utf-8")),
             "v1.2": json.loads(v12.read_text(encoding="utf-8")),
             "sha256_16": {"ml_protocol_v1.json": sha16(v1),
                           "ml_protocol_v1.1.json": sha16(v11),
                           "ml_protocol_v1.2.json": sha16(v12)},
             "copied_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (EXP / "protocol.json").write_text(
        json.dumps(proto, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- feature manifest ----
    feat_man = tm.load_feature_manifest()
    raw_names = sorted(sum(feat_man["families"].values(), []))
    ra = {}
    for k in (1, 2, 3, 4):
        fp = EXP / "alpha" / f"fold{k}_selected.json"
        if fp.is_file():
            d = json.loads(fp.read_text(encoding="utf-8"))
            ra[f"fold{k}"] = {"n": len(d["top"]), "sha16": sha16(fp),
                              "pool": d["pool"],
                              "pool_mining_bound": d["pool_mining_bound"],
                              "select_eval": d["select_eval"],
                              "expressions": [t["expression"] for t in d["top"]]}
    fmanifest = {
        "R": {"n": len(raw_names), "names": raw_names,
              "source": f"{tm.DATA / 'features'}/*.parquet (CSMAR-derived)",
              "source_manifest_sha16": sha16(tm.DATA / "feature_manifest.json"),
              "discipline": feat_man.get("discipline", "keep timeline/mask label/never fabricate return")},
        "RA": {"base": "R", "per_fold_top20": ra,
               "selection": "scripts/pku_alpha_select.py (train-only, 协议 v1.1 修正 A2)"},
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (EXP / "feature_manifest.json").write_text(
        json.dumps(fmanifest, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- fold manifest ----
    close_full = tm.load_panel("train", "close")
    close, y5, lim = pm.build_y5(close_full)
    masks = tm.build_training_mask(close, y5, flag_limit_up=lim,
                                   universe_member=tm.load_panel("train", "universe_member").reindex_like(close),
                                   is_tradable=tm.load_panel("train", "is_tradable").reindex_like(close))
    valid = masks["eval_valid"]
    idx = y5.index
    v0v1 = pm.fold_positions(idx)
    folds = []
    for k, (v0, v1) in sorted(v0v1.items()):
        te, ve = pm.FOLDS[k]
        fit_rows = int((((np.arange(len(idx))[:, None] < v0 - pm.EMB)
                         & valid.to_numpy()).sum()))
        folds.append({
            "fold": k, "train_end": te, "val": [str(idx[v0].date()), str(idx[v1].date())],
            "val_days": int(v1 - v0 + 1),
            "fit_rows_label_valid": fit_rows,
            "fit_cutoff": str(idx[v0 - pm.EMB - 1].date()),
            "EMB": pm.EMB,
        })
    fman2 = {"label": "y5 = close(t+5)/close(t)-1, dev 行物理截断 2023-08-07",
             "holdout_boundary": "2023-08-08 起；本次开发标签先截断再计算，历史使用情况与独立性须另行核验",
             "n_dev_days": int(len(idx)), "n_codes": int(y5.shape[1]),
             "n_codes_scope_note": "matrix columns, including columns with no valid labels",
             "n_codes_with_valid_label": int(valid.any(axis=0).sum()),
             "label_valid_cells": int(valid.sum().sum()),
             "folds": folds,
             "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (EXP / "fold_manifest.json").write_text(
        json.dumps(fman2, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- model manifest ----
    ledger = json.loads((EXP / "trial_ledger.json").read_text(encoding="utf-8"))
    combos = sorted({(e["model"], e["featset"]) for e in ledger})
    import lightgbm as lgb
    import catboost as cb
    rels = ["certalpha/pku_model_kernels.py", "scripts/pku_ml.py", "scripts/pku_alpha_select.py",
            "certalpha/pku_run_binding.py", "certalpha/pku_factor_runtime.py",
            "certalpha/pku_data.py", "certalpha/pku_determinism.py",
            "certalpha/prescreen.py", "requirements.lock"]
    mman = {
        "protocol": pm.PROTOCOL_VERSION,
        "seed": pm.SEED,
        "determinism": {"LGBM": lgb.__version__ and pm.tdet.LGBM_DETERMINISM,
                        "CATBOOST": pm.tdet.CATBOOST_DETERMINISM,
                        "threads": 1},
        "params_by_model": {m: pm._params_of(m) for m, _ in combos},
        "combos": [{"model": m, "featset": f} for m, f in combos],
        "n_trials": len(ledger),
        "trial_budget": "10 configs x 1 main config (<=20), 不调参",
        "code_sha256_16": {r: sha16(REPO / r) for r in rels if (REPO / r).is_file()},
        "versions": {"python": platform.python_version(),
                     "numpy": np.__version__, "pandas": pd.__version__,
                     "lightgbm": lgb.__version__, "catboost": cb.__version__},
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (EXP / "model_manifest.json").write_text(
        json.dumps(mman, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"MANIFESTS_DONE exp={args.exp} combos={len(combos)} trials={len(ledger)}",
          flush=True)


if __name__ == "__main__":
    main()
