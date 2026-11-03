# -*- coding: utf-8 -*-
"""pku_robust — D2 教师模型鲁棒性验证 runner (预注册 d2_robust_v1)。

预注册件: docs/预注册_D2教师鲁棒性验证_v1.md
关系:
  数据/折/掩码/评分/账本/汇总 全部复用 pku_ml (import pku_ml 取其模块级 helper 与常量);
  训练循环按臂参数化 --seed / --iters/--depth/--lr/--l2 / 特征子集 / --perm 标签置换。
  阶段0 只启用 catr/cat; **基准臂等价门**: --arm base + --reference 时逐位比对
  冻结 pku_oof_v1 的 pred sha256 与 rank_ic —— 门过才采信 seed/perm 臂的差异。

冻结纪律:
  不修改 pku_ml.py / model_freeze.json / pku_oof_v1 任何既有件;
  每臂独立 exp 目录 + 独立 trial_ledger (RUNS/<exp>/), 互不 resume 污染;
  holdout (2023-08-08 起) 经 build_y5 物理截断, 本 runner 不可触达。

用法 (云):
  export CERTALPHA_PKU_CSMAR_DATA=/gemini/data-1/d2_robust_001/data
  python3 scripts/pku_robust.py --exp robust_s0_base --arm base --folds 1 --seed 42 \
      --reference profiles/pku_certalpha/robust_reference_folds.json
"""
import os
# v1.3 §6.4 线程合同: 必须在任何数值库导入前 (与 pku_ml 同序)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# --data 须在 pku_ml/tm 导入前生效 (tm.DATA 绑定于导入时)
import sys

if "--data" in sys.argv:
    _i = sys.argv.index("--data")
    if _i + 1 >= len(sys.argv):
        raise SystemExit("--data 需要一个值")
    os.environ["CERTALPHA_PKU_CSMAR_DATA"] = sys.argv[_i + 1]

import argparse
import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np
import pandas as pd

import pku_ml as base  # noqa: E402  (模块级仅 env/常量/断言, 不跑 main)
from certalpha import pku_model_kernels as t5  # noqa: E402
from certalpha import pku_factor_runtime as tf  # noqa: E402
from certalpha import pku_data as tm  # noqa: E402
from certalpha import pku_determinism as tdet  # noqa: E402
from certalpha.pku_run_binding import run_binding, verify_resume, verify_alpha_selection, alpha_selection_binding, package_code_files  # noqa: E402
from certalpha.orchestrator import compile_expression  # noqa: E402
from certalpha.prescreen import daily_rank_ic  # noqa: E402

DATA = tm.DATA
RUNS = REPO / "certalpha_runs" / "pku_ml"
EMB = base.EMB
HALF_LIFE_Y = base.HALF_LIFE_Y
FOLDS = base.FOLDS
PROTOCOL_VERSION = "pku-robust-v0.1"
SUPPORTED_MODELS = ("catr", "cat")
_sha = base._sha_file
_atomic_json = base._atomic_json
_merge_ledger = base._merge_ledger
t5_top_sets = base.t5_top_sets
fold_positions = base.fold_positions
build_y5 = base.build_y5

assert not tdet.check_thread_env(), f"线程合同破坏: {tdet.check_thread_env()}"
if not (DATA / "feature_manifest.json").is_file():
    raise SystemExit(
        f"数据根不存在: {DATA}\n"
        f"请先 export CERTALPHA_PKU_CSMAR_DATA=<已登记的 CSMAR A 股数据目录> 或用 --data <路径>")


def robust_params(model: str, args) -> dict:
    """臂参数记录 (基准臂逐字 = pku_model_kernels 生产参数)。"""
    if model == "catr":
        return {"loss": "YetiRank", "iters": args.iters, "depth": args.depth,
                "l2": args.l2, "lr": args.lr}
    if model == "cat":
        return {"loss": "RMSE", "iters": args.iters, "depth": args.depth,
                "l2": args.l2, "lr": args.lr, "early_stopping": "none(KNOWN_DIFFS)"}
    raise ValueError(model)


def build_X2(cache: dict, alpha_panels: list, fs: str, row_pos: np.ndarray,
             standardize: bool) -> np.ndarray:
    """逐字复制自 pku_ml.build_X2 (pku_ml 内嵌于 main 不可 import)。
    物化 row_pos 行 × 特征; standardize=ridge 路径。等价门即守护本副本不漂移。"""
    srcs = list(cache.values()) + (alpha_panels if fs == "RA" else [])
    n_src = len(srcs)
    W = 2 if standardize else 1
    X = np.empty((row_pos.size, n_src * W), np.float32)
    if standardize:
        j = 0
        for arr in srcs:
            z, ind = t5.zscore_with_missing_indicator(arr)
            X[:, j] = z.ravel()[row_pos]
            X[:, j + 1] = ind.ravel()[row_pos]
            j += 2
            del z, ind
    else:
        flat_cache = [a.ravel() for a in srcs]
        j = 0
        for f in flat_cache:
            X[:, j] = f[row_pos]
            j += 1
    return X


def dayshuffle(y: pd.DataFrame, fit_rows: np.ndarray, rng) -> pd.DataFrame:
    """标签置换 (负对照): 仅训练折窗口内, 逐日在有限值位置间置换 y5。
    性质: 有限值模式逐位不变 (掩码/NaN 图样恒等)、逐日边缘分布不变、
    全局多重集不变 (fit 窗口为完整日的并 → 分位裁剪分位数恒等),
    破坏的恰是 X→y 截面对齐。val 评分恒用原始 y5 (本函数输出只进训练标签)。"""
    a = y.to_numpy(np.float64).copy()
    for r in fit_rows:
        fin = np.flatnonzero(np.isfinite(a[r]))
        if fin.size > 1:
            a[r, fin] = rng.permutation(a[r, fin])
    return pd.DataFrame(a, index=y.index, columns=y.columns)


def main() -> None:
    ap = argparse.ArgumentParser(description="D2 教师鲁棒性验证 runner")
    ap.add_argument("--exp", required=True, help="独立输出目录名, 如 robust_s0_base")
    ap.add_argument("--arm", default="adhoc",
                    help="base|seed43|perm|smoke|adhoc — 记录用; base 才应用 --reference")
    ap.add_argument("--folds", default="1")
    ap.add_argument("--models", default="catr_RA")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--perm", choices=["none", "dayshuffle"], default="none",
                    help="dayshuffle = 训练折内逐日截面标签置换 (负对照)")
    ap.add_argument("--perm-seed", type=int, default=20261011)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--l2", type=float, default=5.0)
    ap.add_argument("--exclude-families", default="",
                    help="逗号分隔特征族, 如 liq (leave-one-family-out)")
    ap.add_argument("--drop-frac", type=float, default=0.0,
                    help="随机删特征比例 (0=不删), 按 --drop-seed 抽样")
    ap.add_argument("--drop-seed", type=int, default=0)
    ap.add_argument("--alpha-topk", type=int, default=20)
    ap.add_argument("--alpha-dir", default=str(RUNS / "pku_oof_v1" / "alpha"),
                    help="折内公式 Alpha 选集来源 (只读)")
    ap.add_argument("--reference", default="",
                    help="冻结参照 JSON; 仅 --arm base 时执行逐位等价门")
    ap.add_argument("--skip-assemble", action="store_true")
    ap.add_argument("--data", default="", help="CERTALPHA_PKU_CSMAR_DATA (须在导入前, 见文件头)")
    args = ap.parse_args()

    fold_sel = [int(x) for x in args.folds.split(",")]
    models = args.models.split(",")
    for mkey in models:
        if mkey.split("_")[0] not in SUPPORTED_MODELS:
            raise SystemExit(
                f"阶段0 runner 仅支持 {SUPPORTED_MODELS} (seed/perm 臂只在 catr/cat 上有定义), "
                f"收到 {mkey}")

    EXP = RUNS / args.exp
    for sub in ("predictions", "metrics", "models", "logs", "alpha"):
        (EXP / sub).mkdir(parents=True, exist_ok=True)
    log = (EXP / "logs" / "pku_robust.log").open("a", encoding="utf-8")

    def p(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    t0 = time.time()
    p(f"[pku_robust] start {time.strftime('%Y-%m-%d %H:%M:%S')} exp={args.exp} "
      f"arm={args.arm} folds={args.folds} models={args.models} seed={args.seed} "
      f"perm={args.perm}({args.perm_seed}) iters={args.iters} depth={args.depth} "
      f"lr={args.lr} l2={args.l2} excl_fam={args.exclude_families or '-'} "
      f"drop_frac={args.drop_frac} alpha_topk={args.alpha_topk}")

    # ---- 协议/指纹 ----
    proto_p = REPO / "profiles" / "pku_certalpha" / "ml_protocol_v1.2.json"
    proto_sha = _sha(proto_p)
    rels = ["scripts/pku_ml.py", "scripts/pku_robust.py",
            "certalpha/pku_model_kernels.py", "certalpha/pku_factor_runtime.py",
            "certalpha/pku_selection.py", "certalpha/pku_run_binding.py",
            "certalpha/pku_data.py", "certalpha/pku_determinism.py",
            "certalpha/prescreen.py", "certalpha/orchestrator.py", "requirements.lock",
            "profiles/pku_certalpha/ml_protocol_v1.json",
            "profiles/pku_certalpha/ml_protocol_v1.1.json"]
    code_sha = {r: _sha(REPO / r)[:16] for r in rels}
    data_sha = tm.batch_data_manifest_hash()
    config = {key: getattr(args, key) for key in (
        "arm", "seed", "perm", "perm_seed", "iters", "depth", "lr", "l2",
        "exclude_families", "drop_frac", "drop_seed", "alpha_topk")}

    def binding_for_entry(entry):
        model, fs, fold = entry["model"], entry["featset"], int(entry["fold"])
        alpha = Path(args.alpha_dir) / f"fold{fold}_selected.json" if fs == "RA" else None
        return run_binding(REPO, data_hash=data_sha, protocol=proto_p, code_files=rels + package_code_files(REPO),
                           configuration={**config, "model": model, "featset": fs, "fold": fold},
                           alpha_file=alpha)
    p(f"[pku_robust] code_sha={code_sha} protocol16={proto_sha[:16]}")

    # ---- 特征子集 ----
    feat_man = tm.load_feature_manifest()
    raw_all = sorted(sum(feat_man["families"].values(), []))
    assert len(raw_all) == int(feat_man['feature_count']), f"R 特征数 {len(raw_all)} != manifest {feat_man['feature_count']}"
    excluded = {x for x in args.exclude_families.split(",") if x}
    fam_keys = set(feat_man["families"])
    if excluded - fam_keys:
        raise SystemExit(f"未知特征族 {excluded - fam_keys}; 合法={sorted(fam_keys)}")
    raw_names = [n for n in raw_all
                 if feat_man["features"][n]["family"] not in excluded]
    if args.drop_frac > 0.0:
        rng_d = np.random.default_rng(args.drop_seed)
        n_drop = int(round(len(raw_names) * args.drop_frac))
        drop_mask = np.zeros(len(raw_names), dtype=bool)
        drop_mask[rng_d.choice(len(raw_names), size=n_drop, replace=False)] = True
        raw_names = [n for n, d in zip(raw_names, drop_mask) if not d]
    if not raw_names:
        raise SystemExit("特征子集为空")
    subset_info = {"n_features": len(raw_names), "excluded_families": sorted(excluded),
                   "drop_frac": args.drop_frac, "drop_seed": args.drop_seed,
                   "features": raw_names}

    # ---- 标签/掩码 (y5, dev 物理截断; 掩码恒由原始 y5 构建) ----
    close_full = tm.load_panel("train", "close")
    close, y5, lim = build_y5(close_full)
    masks = tm.build_training_mask(close, y5, flag_limit_up=lim,
                                   universe_member=tm.load_panel("train", "universe_member").reindex_like(close),
                                   is_tradable=tm.load_panel("train", "is_tradable").reindex_like(close))
    valid = masks["eval_valid"]
    tradable = masks["tradable"]
    idx, cols = y5.index, y5.columns
    T, N = y5.shape
    v0v1 = fold_positions(idx)
    day_i = np.repeat(np.arange(T, dtype=np.int32), N)
    valid_flat = valid.to_numpy().ravel()
    tv_flat = (tradable & valid).to_numpy().ravel()
    p(f"[pku_robust] y5 built T={T} N={N} label_valid={int(valid.sum().sum())} "
      f"tradable={int(tradable.sum().sum())} ({time.time() - t0:.0f}s)")

    # ---- 特征缓存 (子集) ----
    cache_r: dict[str, np.ndarray] = {}
    for i, n in enumerate(raw_names):
        fp = DATA / "features" / f"{n}.parquet"
        tm.verify_batch_manifest_binding(fp)
        cache_r[n] = pd.read_parquet(fp).reindex(index=idx, columns=cols) \
                         .to_numpy(np.float32)
        if (i + 1) % 20 == 0:
            p(f"[pku_robust] feature cache {i + 1}/{len(raw_names)} ({time.time() - t0:.0f}s)")
    p(f"[pku_robust] R cache done: {len(cache_r)} panels ({time.time() - t0:.0f}s)")

    # ---- 面板 (alpha 表达式求值; 仅 RA 需要) ----
    need_ra = any(m.split("_")[1] == "RA" for m in models)
    panel = None
    base_cols = None
    if need_ra:
        panel = tf.build_multifield_panel("train", end=idx[-1])
        base_cols = panel.xs("close", axis=1, level="field").columns

    def load_alphas(k: int) -> tuple[list, dict]:
        fp = Path(args.alpha_dir) / f"fold{k}_selected.json"
        if not fp.is_file():
            raise FileNotFoundError(f"alpha 选集缺件: {fp}")
        d = json.loads(fp.read_text(encoding="utf-8"))
        verify_alpha_selection(d, data_hash=data_sha,
                               selection_code_hash=_sha(REPO / "scripts/pku_alpha_select.py"),
                               label_protocol=base.PROTOCOL_VERSION,
                               selection_binding=alpha_selection_binding(REPO, data_hash=data_sha, fold=k))
        al = [(r["expression"], int(r["direction"])) for r in d["top"][:args.alpha_topk]]
        if len(al) < args.alpha_topk:
            raise SystemExit(f"fold{k} alpha top 不足 {args.alpha_topk}")
        return al, d

    # ---- 账本 (断点续跑; 独立 exp → 独立 ledger) ----
    ledger_p = EXP / "trial_ledger.json"
    ledger = json.loads(ledger_p.read_text(encoding="utf-8")) \
        if ledger_p.exists() else []
    verify_resume(ledger, binding_for_entry)
    done = set()
    for e in ledger:
        pp = EXP / "predictions" / e["pred_file"]
        if not pp.is_file() or e.get("prediction_sha256") != _sha(pp):
            raise RuntimeError(f"历史预测缺失或哈希不符，请使用新的实验目录: {pp}")
        done.add((e["model"], e["featset"], e["fold"]))
    if done:
        p(f"[pku_robust] resume: {len(done)} done entries")

    import catboost as cb

    cat_det = {**tdet.CATBOOST_DETERMINISM, "random_seed": args.seed}
    rng_perm = np.random.default_rng(args.perm_seed)

    ref = json.loads(Path(args.reference).read_text(encoding="utf-8")) \
        if args.reference else None

    for k in fold_sel:
        v0, v1 = v0v1[k]
        fit_mask = (day_i < v0 - EMB) & tv_flat
        val_mask = (day_i >= v0) & (day_i <= v1)
        pos_fit = np.flatnonzero(fit_mask)
        pos_val = np.flatnonzero(val_mask)
        assert pos_fit.size > 0 and pos_val.size > 0, f"fold{k} 空段"
        fit_rows = np.unique(day_i[pos_fit])

        # ---- 训练标签源 (置换臂仅置训练折窗口; 评分恒用原始 y5) ----
        y_tr = y5
        perm_applied = False
        if args.perm == "dayshuffle":
            y_tr = dayshuffle(y5, fit_rows, rng_perm)
            assert y_tr.notna().to_numpy().tolist() == y5.notna().to_numpy().tolist(), \
                "置换改变了 NaN 图样"
            perm_applied = True
        y_flat_tr = y_tr.to_numpy(np.float32).ravel()
        YL = t5.cs_rank_label_np(y_tr.to_numpy(np.float64),
                                 valid.to_numpy()).ravel()
        Gdec = t5.decile_label_np(y_tr.to_numpy(np.float64),
                                  tv_flat.reshape(T, N)).ravel()

        # 时间衰减 (锚 fit 末日, 半衰期 2 年; 同 pku_model_kernels)
        t_end = idx[v0 - EMB - 1]
        age = (t_end - idx).days.to_numpy(dtype=np.float64)
        decay_flat = np.repeat(
            np.where(age >= 0.0, 0.5 ** (age / 365.25 / HALF_LIFE_Y), 0.0)
            .astype(np.float32), N)
        wfit_flat = decay_flat
        q_lo, q_hi = np.quantile(y_flat_tr[pos_fit], [0.01, 0.99])
        yclip_flat = np.clip(y_flat_tr, q_lo, q_hi).astype(np.float32)
        p(f"[fold{k}] fit={pos_fit.size} val={pos_val.size} "
          f"train..{idx[v0 - EMB - 1].date()} val=[{idx[v0].date()}..{idx[v1].date()}] "
          f"perm={args.perm} applied={perm_applied}")

        # RA 折内 alpha (每折求值一次, 只读来源)
        alpha_panels: list = []
        alpha_meta = None
        if need_ra:
            al, alpha_meta = load_alphas(k)
            for expr, d in al:
                f = compile_expression(tf._Spec(expr), panel)(panel)
                if isinstance(f, pd.Series):
                    f = f.to_frame()
                arr = f.reindex(index=idx, columns=base_cols).to_numpy(copy=True) \
                      .astype(np.float32)
                arr[~np.isfinite(arr)] = np.nan
                alpha_panels.append(arr * np.int32(d))
            p(f"[fold{k}] RA alpha panels: {len(alpha_panels)} "
              f"(gates_pass={alpha_meta['n_gates_pass']})")

        for mkey in models:
            model, fs = mkey.split("_")
            if (model, fs, k) in done:
                p(f"[fold{k}] skip {mkey} (resume)")
                continue
            tm0 = time.time()
            if model == "catr":
                Xf = build_X2(cache_r, alpha_panels, fs, pos_fit, False)
                Xv = build_X2(cache_r, alpha_panels, fs, pos_val, False)
                rel = Gdec
                qid = day_i[pos_fit].astype(np.int32)
                gw = t5.catr_group_weights(qid, wfit_flat[pos_fit])
                pool = cb.Pool(Xf, label=rel[pos_fit].astype(np.float64),
                               group_id=qid, group_weight=gw)
                mc = cb.CatBoostRanker(loss_function="YetiRank",
                                       iterations=args.iters, depth=args.depth,
                                       l2_leaf_reg=args.l2, learning_rate=args.lr,
                                       verbose=0, **cat_det)
                mc.fit(pool)
                pred = mc.predict(Xv)
                del Xf, Xv, mc, pool
            else:  # cat (RMSE, 无早停 KNOWN_DIFFS)
                Xf = build_X2(cache_r, alpha_panels, fs, pos_fit, False)
                Xv = build_X2(cache_r, alpha_panels, fs, pos_val, False)
                mc = cb.CatBoostRegressor(loss_function="RMSE",
                                          iterations=args.iters, depth=args.depth,
                                          l2_leaf_reg=args.l2, learning_rate=args.lr,
                                          verbose=0, **cat_det)
                mc.fit(Xf, yclip_flat[pos_fit], sample_weight=wfit_flat[pos_fit])
                pred = mc.predict(Xv)
                del Xf, Xv, mc

            # ---- 写预测 + 同次评分 (outer val 只评分一次, 标签=原始 y5) ----
            Pv = np.full(T * N, np.nan, dtype=np.float64)
            Pv[pos_val] = np.asarray(pred, dtype=np.float64)
            pp = pd.DataFrame(Pv.reshape(T, N), index=idx, columns=cols)
            sl = slice(idx[v0], idx[v1])
            pred_file = f"pred_{model}_{fs}_fold{k}.parquet"
            (EXP / "predictions" / pred_file).parent.mkdir(exist_ok=True)
            if (EXP / "predictions" / pred_file).exists():
                raise RuntimeError(f"发现未登记预测，拒绝覆盖；请使用新的实验目录: {pred_file}")
            pp.loc[sl].to_parquet(EXP / "predictions" / pred_file)
            ic = daily_rank_ic(pp.loc[sl].where(valid.loc[sl]),
                               y5.loc[sl], min_stocks=30)
            cov = float(tm.coverage(pp.loc[sl], y5.loc[sl]).mean())
            sets, _ = t5_top_sets(pp.loc[sl], tradable.loc[sl])
            to = [1 - len(a & b) / len(a | b) for a, b in zip(sets, sets[1:])
                  if a and b]
            m_ic = float(ic.mean()) if len(ic) else np.nan
            pred_sha = _sha(EXP / "predictions" / pred_file)
            ent = {"model": model, "featset": fs, "fold": k,
                   "val_range": [str(idx[v0].date()), str(idx[v1].date())],
                   "n_fit": int(pos_fit.size), "n_val_days": int(len(ic)),
                   "rank_ic_mean": round(m_ic, 5),
                   "rank_ic_std": round(float(ic.std()), 5) if len(ic) else None,
                   "pos_ic_share": round(float((ic > 0).mean()), 4) if len(ic) else None,
                   "coverage": round(cov, 4),
                   "turnover": round(float(np.mean(to)), 4) if to else None,
                   "n_alpha": len(alpha_panels) if fs == "RA" else 0,
                   "seed": args.seed, "protocol": PROTOCOL_VERSION,
                   "protocol_sha16": proto_sha[:16],
                   "arm": args.arm, "perm": args.perm,
                   "perm_seed": args.perm_seed if perm_applied else None,
                   "feat_subset": subset_info,
                   "elapsed_s": round(time.time() - tm0),
                   "pred_file": pred_file, "prediction_sha256": pred_sha,
                   "params": robust_params(model, args),
                   "code_sha16": code_sha}
            ent["runtime_binding_sha256"] = binding_for_entry(ent)
            ledger.append(ent)
            _merge_ledger(ledger_p, ledger)
            p(f"[fold{k} {mkey}] ic={m_ic:+.5f} pos={ent['pos_ic_share']} "
              f"cov={cov:.3f} to={ent['turnover']} seed={args.seed} "
              f"({ent['elapsed_s']}s) sha16={pred_sha[:16]}")

            # ---- 基准臂逐位等价门 (仅 base + reference) ----
            if ref is not None and args.arm == "base":
                key = f"{model}_{fs}"
                want = ref.get(key, {}).get(str(k))
                if want is None:
                    raise SystemExit(f"参照缺件: {key} fold{k}")
                sha_ok = pred_sha == want["prediction_sha256"]
                ic_ok = round(m_ic, 5) == round(want["rank_ic_mean"], 5)
                p(f"[GATE_EQUIV] {key} fold{k} sha_ok={sha_ok} ic_ok={ic_ok} "
                  f"got_sha={pred_sha} want_sha={want['prediction_sha256']} "
                  f"got_ic={m_ic:.5f} want_ic={want['rank_ic_mean']:.5f}")
                if not (sha_ok and ic_ok):
                    log.flush()
                    raise SystemExit(
                        f"GATE_EQUIV FAIL: 基准臂与冻结 pku_oof_v1 不逐位一致 — "
                        f"停止, 不得采信 seed/perm 臂")
                p(f"[GATE_EQUIV] PASS")
            del pred, Pv, pp
        del alpha_panels

    # ---- 汇总 OOF ----
    if args.skip_assemble:
        p(f"[pku_robust] DONE (skip assemble) total={time.time() - t0:.0f}s")
    else:
        base.assemble_oof(EXP, ledger, fold_sel, idx, cols, y5, tradable, valid, p)
        p(f"[pku_robust] DONE total={time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
