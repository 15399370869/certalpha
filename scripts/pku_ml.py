# -*- coding: utf-8 -*-
"""pku_ml — 北京复赛 ML 训练入口 (协议 profiles/pku_certalpha/ml_protocol_v1.1.json)。

复用 pku_model_kernels 数值内核 (zscore/ridge/cs_rank/decile/catr权重/确定性合同), 独立三件事:
  标签 = y5 = close(t+5)/close(t)-1, 行物理截断 dev_end (R8-2 同精神, final_val 行不存在)
  折   = 4 滚动外折 train_end 2019/2020/2021/2022-12-31, EMB=5 (y5 标签 purge, 协议修正 A1)
  输出 = certalpha_runs/pku_ml/<exp>/ (禁触 data/pku_csmar/ml/ 深圳生产账本)
RA    = R + 该折 pku_alpha_select 产出 top20 (train-only 选择, 协议修正 A2)
纪律  = 单主参数配置/固定seed/固定线程/预测与评分同一次写出 (outer val 只评分一次)
"""
import os
# v1.3 §6.4 线程合同: 必须在任何数值库导入前 (与 pku_model_kernels 同序)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np
import pandas as pd

from certalpha import pku_model_kernels as t5  # noqa: E402  (module-level 仅设 env/常量/断言, 不跑 main)
from certalpha import pku_factor_runtime as tf  # noqa: E402
from certalpha import pku_data as tm  # noqa: E402
from certalpha import pku_determinism as tdet  # noqa: E402
from certalpha.pku_run_binding import run_binding, verify_resume, verify_alpha_selection, alpha_selection_binding, package_code_files  # noqa: E402
from certalpha.orchestrator import compile_expression  # noqa: E402
from certalpha.prescreen import daily_rank_ic  # noqa: E402

DATA = tm.DATA
RUNS = REPO / "certalpha_runs" / "pku_ml"
EMB = 5
SEED = 42
HALF_LIFE_Y = 2.0
FOLDS = {1: ("2019-12-31", "2020-12-31"),
         2: ("2020-12-31", "2021-12-31"),
         3: ("2021-12-31", "2022-12-30"),
         4: ("2022-12-31", "2023-08-07")}
DEFAULT_MODELS = "ridge_R,ridge_RA,lgbm_R,lgbm_RA,lgbmr_R,lgbmr_RA," \
                 "cat_R,cat_RA,catr_R,catr_RA"
_bad = tdet.check_thread_env()
assert not _bad, f"线程合同破坏: {_bad}"
assert SEED == tdet.LGBM_DETERMINISM["seed"] == tdet.CATBOOST_DETERMINISM["random_seed"], \
    "SEED 与确定性合同失配"
PROTOCOL_VERSION = "pku-ml-v1.2-development-boundary-4fold-y5"


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _merge_ledger(path: Path, mine: list) -> None:
    """跨进程账本合并写：读最新 → 只补我方新增键 → 原子替换。

    Windows 使用 msvcrt 区域锁；Linux 云容器使用 fcntl.flock。两条路径持有
    同一把 ``trial_ledger.json.lock``，因此云端按模型/折并行时不会丢失别的
    worker 已写入的条目。锁机制不属于数值协议，且两端合并规则完全一致。
    """
    lk = path.with_name(path.name + ".lock")

    def _lock(fh) -> None:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)

    def _unlock(fh) -> None:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    for _ in range(300):
        try:
            with lk.open("a+") as fh:
                _lock(fh)
                try:
                    cur = json.loads(path.read_text(encoding="utf-8")) \
                        if path.exists() else []
                    keys = {(e["model"], e["featset"], e["fold"]) for e in cur}
                    add = [e for e in mine
                           if (e["model"], e["featset"], e["fold"]) not in keys]
                    if add:
                        _atomic_json(path, cur + add)
                finally:
                    _unlock(fh)
            return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError("ledger lock 超时")


def build_y5(close_full: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    lim_full = tm.load_panel("train", "flag_limit_up")
    close, y5 = tm.development_forward_returns(close_full, horizon=5)
    dev_end = close.index[-1]
    lim = lim_full.loc[:dev_end].copy()
    assert y5.index.max() == dev_end, "dev 物理截断失败"
    return close, y5, lim


def fold_positions(idx: pd.DatetimeIndex) -> dict[int, tuple[int, int]]:
    """{k: (v0, v1)} 交易日整数位; train=[0, v0-1], val=[v0, v1], fit 截止 v0-EMB-1。"""
    out = {}
    for k, (te, ve) in FOLDS.items():
        te_t, ve_t = pd.Timestamp(te), pd.Timestamp(ve)
        tr = np.flatnonzero(idx <= te_t)
        vl = np.flatnonzero((idx > te_t) & (idx <= ve_t))
        assert len(tr) > 0 and len(vl) > 0, f"fold{k} 段空"
        assert vl[0] == tr[-1] + 1, f"fold{k} train/val 不连续"
        assert idx[vl[-1]] <= pd.Timestamp(str(FOLDS[4][1])), f"fold{k} val 越界"
        out[k] = (int(vl[0]), int(vl[-1]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="pku_oof_v1")
    ap.add_argument("--folds", default="1,2,3,4")
    ap.add_argument("--models", default=DEFAULT_MODELS)
    ap.add_argument("--skip-assemble", action="store_true",
                    help="并行 worker 用: 结束不写汇总 (最终由一次显式 assemble 统一产出)")
    args = ap.parse_args()
    fold_sel = [int(x) for x in args.folds.split(",")]
    models = args.models.split(",")

    EXP = RUNS / args.exp
    for sub in ("predictions", "metrics", "models", "logs", "alpha"):
        (EXP / sub).mkdir(parents=True, exist_ok=True)
    log = (EXP / "logs" / "pku_ml.log").open("a", encoding="utf-8")

    def p(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    t0 = time.time()
    p(f"[pku_ml] start {time.strftime('%Y-%m-%d %H:%M:%S')} "
      f"exp={args.exp} folds={args.folds} models={args.models}")

    # ---- 协议/指纹 ----
    proto_p = REPO / "profiles" / "pku_certalpha" / "ml_protocol_v1.2.json"
    proto_sha = _sha_file(proto_p)
    rels = ["scripts/pku_ml.py", "scripts/pku_alpha_select.py",
            "certalpha/pku_model_kernels.py", "certalpha/pku_factor_runtime.py",
            "certalpha/pku_selection.py", "certalpha/pku_run_binding.py",
            "certalpha/pku_data.py", "certalpha/pku_determinism.py",
            "certalpha/prescreen.py", "certalpha/orchestrator.py", "requirements.lock",
            "profiles/pku_certalpha/ml_protocol_v1.json",
            "profiles/pku_certalpha/ml_protocol_v1.1.json"]
    code_sha = {r: _sha_file(REPO / r)[:16] for r in rels}
    data_sha = tm.batch_data_manifest_hash()

    def binding_for_entry(entry):
        model, fs, fold = entry["model"], entry["featset"], int(entry["fold"])
        alpha = EXP / "alpha" / f"fold{fold}_selected.json" if fs == "RA" else None
        return run_binding(REPO, data_hash=data_sha, protocol=proto_p, code_files=rels + package_code_files(REPO),
                           configuration={"model": model, "featset": fs, "fold": fold,
                                          "params": _params_of(model), "seed": SEED},
                           alpha_file=alpha)

    # ---- 标签/掩码 (y5, dev 物理截断) ----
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
    y_flat = y5.to_numpy(np.float32).ravel()
    valid_flat = valid.to_numpy().ravel()
    tv_flat = (tradable & valid).to_numpy().ravel()
    YL = t5.cs_rank_label_np(y5.to_numpy(np.float64), valid.to_numpy()).ravel()
    Gdec = t5.decile_label_np(y5.to_numpy(np.float64), tv_flat.reshape(T, N)).ravel()
    p(f"[pku_ml] y5 built T={T} N={N} label_valid={int(valid.sum().sum())} "
      f"tradable={int(tradable.sum().sum())} ({time.time() - t0:.0f}s)")

    # ---- 特征 ----
    feat_man = tm.load_feature_manifest()
    raw_names = sorted(sum(feat_man["families"].values(), []))
    assert len(raw_names) == int(feat_man['feature_count']), f"R 特征数 {len(raw_names)} != manifest {feat_man['feature_count']}"
    cache_r: dict[str, np.ndarray] = {}
    for i, n in enumerate(raw_names):
        fp = DATA / "features" / f"{n}.parquet"
        tm.verify_batch_manifest_binding(fp)
        cache_r[n] = pd.read_parquet(fp).reindex(index=idx, columns=cols) \
                         .to_numpy(np.float32)
        if (i + 1) % 20 == 0:
            p(f"[pku_ml] feature cache {i + 1}/{len(raw_names)} ({time.time() - t0:.0f}s)")
    p(f"[pku_ml] R cache done: {len(raw_names)} panels ({time.time() - t0:.0f}s)")

    # ---- 面板 (alpha 表达式求值用) ----
    panel = tf.build_multifield_panel("train", end=idx[-1])
    base_cols = panel.xs("close", axis=1, level="field").columns

    def load_alphas(k: int) -> tuple[list, dict]:
        """该折 top20 (pku_alpha_select 产出) → [(expr, dir)], 表达式缓存。"""
        fp = EXP / "alpha" / f"fold{k}_selected.json"
        if not fp.is_file():
            raise FileNotFoundError(f"先跑 pku_alpha_select --folds {k}: {fp}")
        d = json.loads(fp.read_text(encoding="utf-8"))
        verify_alpha_selection(d, data_hash=data_sha,
                               selection_code_hash=_sha_file(REPO / "scripts/pku_alpha_select.py"),
                               label_protocol=PROTOCOL_VERSION,
                               selection_binding=alpha_selection_binding(REPO, data_hash=data_sha, fold=k))
        al = [(r["expression"], int(r["direction"])) for r in d["top"]]
        return al, d

    # ---- 账本 (断点续跑) ----
    ledger_p = EXP / "trial_ledger.json"
    ledger = json.loads(ledger_p.read_text(encoding="utf-8")) \
        if ledger_p.exists() else []
    verify_resume(ledger, binding_for_entry)
    done = set()
    for e in ledger:
        pp = EXP / "predictions" / e["pred_file"]
        if not pp.is_file() or e.get("prediction_sha256") != _sha_file(pp):
            raise RuntimeError(f"历史预测缺失或哈希不符，请使用新的实验目录: {pp}")
        done.add((e["model"], e["featset"], e["fold"]))
    if done:
        p(f"[pku_ml] resume: {len(done)} done entries")

    import lightgbm as lgb
    import catboost as cb

    def build_X(cache: dict, alpha_panels: list, fs: str, day_ids: np.ndarray,
                row_pos: np.ndarray, standardize: bool) -> np.ndarray:
        """物化 row_pos 行 × 特征; standardize=ridge 路径 (日截面 z + 缺失指示列)。
        row_pos 必须是 day-major 且仅含 day_ids 中的日子 (z 只用当日截面, 逐行独立)。"""
        srcs = list(cache.values())
        if fs == "RA":
            srcs = srcs + alpha_panels
        n_src = len(srcs)
        W = 2 if standardize else 1
        X = np.empty((row_pos.size, n_src * W), np.float32)
        days_sorted = np.sort(np.unique(day_ids))
        day_map = {int(d): i for i, d in enumerate(days_sorted)}
        j = 0
        for arr in srcs:
            if standardize:
                z, ind = t5.zscore_with_missing_indicator(arr[days_sorted])
                # z/ind 是 (n_days, N) 展平 — 与 row_pos 的 day-major 对齐
                rr = row_pos - days_sorted[0] * N  # 不对: 需按日映射 (见下)
                raise AssertionError("unreachable")
            else:
                X[:, j] = arr.ravel()[row_pos]
                j += 1
        return X

    # build_X 的标准版: 直接按整面板 z (与 pku_model_kernels 语义逐位一致, 行独立所以可日切片)
    def build_X2(cache: dict, alpha_panels: list, fs: str, row_pos: np.ndarray,
                 standardize: bool) -> np.ndarray:
        srcs = list(cache.values()) + (alpha_panels if fs == "RA" else [])
        n_src = len(srcs)
        W = 2 if standardize else 1
        X = np.empty((row_pos.size, n_src * W), np.float32)
        if standardize:
            # 日截面 z 对整面板算后取行 (行独立 = 与 pku_model_kernels 全面板 z 逐位一致)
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

    for k in fold_sel:
        v0, v1 = v0v1[k]
        fit_mask = (day_i < v0 - EMB) & tv_flat
        val_mask = (day_i >= v0) & (day_i <= v1)
        pos_fit = np.flatnonzero(fit_mask)
        pos_val = np.flatnonzero(val_mask)
        assert pos_fit.size > 0 and pos_val.size > 0, f"fold{k} 空段"
        # 时间衰减 (锚 fit 末日, 半衰期 2 年; 同 pku_model_kernels)
        t_end = idx[v0 - EMB - 1]
        age = (t_end - idx).days.to_numpy(dtype=np.float64)
        decay_flat = np.repeat(
            np.where(age >= 0.0, 0.5 ** (age / 365.25 / HALF_LIFE_Y), 0.0)
            .astype(np.float32), N)
        wfit_flat = decay_flat
        q_lo, q_hi = np.quantile(y_flat[pos_fit], [0.01, 0.99])
        yclip_flat = np.clip(y_flat, q_lo, q_hi).astype(np.float32)
        p(f"[fold{k}] fit={pos_fit.size} val={pos_val.size} "
          f"train..{idx[v0 - EMB - 1].date()} val=[{idx[v0].date()}..{idx[v1].date()}]")

        # RA 折内 alpha (每折求值一次)
        alpha_panels: list = []
        alpha_meta = None
        if any(m.split("_")[1] == "RA" for m in models):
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
            if model == "ridge":
                Xf = build_X2(cache_r, alpha_panels, fs, pos_fit, True)
                Xv = build_X2(cache_r, alpha_panels, fs, pos_val, True)
                pred = t5.ridge_fit_predict(
                    Xf, YL[pos_fit].astype(np.float64),
                    wfit_flat[pos_fit], Xv)
                del Xf, Xv
            elif model in ("lgbm", "lgbmr"):
                Xf = build_X2(cache_r, alpha_panels, fs, pos_fit, False)
                Xv = build_X2(cache_r, alpha_panels, fs, pos_val, False)
                if model == "lgbm":
                    tr = lgb.Dataset(Xf, label=yclip_flat[pos_fit],
                                     weight=wfit_flat[pos_fit])
                    gm = dict(objective="regression", metric="l2", learning_rate=0.05,
                              num_leaves=63, min_data_in_leaf=2000,
                              feature_fraction=0.7, bagging_fraction=0.7,
                              bagging_freq=1, lambda_l2=10.0, verbose=-1,
                              **tdet.LGBM_DETERMINISM)
                else:   # LambdaRank 10 档 relevance (同 pku_model_kernels)
                    grp = np.bincount(day_i[pos_fit], minlength=T)
                    grp = grp[grp > 0].astype(np.int32)
                    tr = lgb.Dataset(Xf, label=Gdec[pos_fit].astype(np.int32),
                                     weight=wfit_flat[pos_fit], group=grp)
                    gm = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10],
                              label_gain=[2 ** i - 1 for i in range(10)],
                              learning_rate=0.05, num_leaves=63, min_data_in_leaf=2000,
                              feature_fraction=0.7, bagging_fraction=0.7,
                              bagging_freq=1, lambda_l2=10.0, verbose=-1,
                              **tdet.LGBM_DETERMINISM)
                bst = lgb.train(gm, tr, num_boost_round=400)
                _p = bst.params
                assert _p.get("num_threads") == 1 and _p.get("deterministic") is True \
                    and _p.get("force_col_wise") is True and _p.get("seed") == 42, \
                    f"LGBM 确定性参数未生效: {_p}"
                pred = bst.predict(Xv)
                del Xf, Xv, tr, bst
            elif model in ("cat", "catr"):
                Xf = build_X2(cache_r, alpha_panels, fs, pos_fit, False)
                Xv = build_X2(cache_r, alpha_panels, fs, pos_val, False)
                if model == "catr":   # CatBoost YetiRank (同 pku_model_kernels R6)
                    rel = Gdec
                    qid = day_i[pos_fit].astype(np.int32)
                    gw = t5.catr_group_weights(qid, wfit_flat[pos_fit])
                    pool = cb.Pool(Xf, label=rel[pos_fit].astype(np.float64),
                                   group_id=qid, group_weight=gw)
                    mc = cb.CatBoostRanker(loss_function="YetiRank", iterations=400,
                                           depth=6, l2_leaf_reg=5.0, learning_rate=0.05,
                                           verbose=0, **tdet.CATBOOST_DETERMINISM)
                    mc.fit(pool)
                else:   # RMSE, 无早停 (KNOWN_DIFFS: 早停缩回常数灾难)
                    mc = cb.CatBoostRegressor(loss_function="RMSE", iterations=400,
                                              depth=6, l2_leaf_reg=5.0, learning_rate=0.05,
                                              verbose=0, **tdet.CATBOOST_DETERMINISM)
                    mc.fit(Xf, yclip_flat[pos_fit], sample_weight=wfit_flat[pos_fit])
                pred = mc.predict(Xv)
                del Xf, Xv, mc
            else:
                raise ValueError(f"未知模型: {model}")

            # ---- 写预测 + 同次评分 (outer val 只评分一次) ----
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
            ent = {"model": model, "featset": fs, "fold": k,
                   "val_range": [str(idx[v0].date()), str(idx[v1].date())],
                   "n_fit": int(pos_fit.size), "n_val_days": int(len(ic)),
                   "rank_ic_mean": round(m_ic, 5),
                   "rank_ic_std": round(float(ic.std()), 5) if len(ic) else None,
                   "pos_ic_share": round(float((ic > 0).mean()), 4) if len(ic) else None,
                   "coverage": round(cov, 4),
                   "turnover": round(float(np.mean(to)), 4) if to else None,
                   "n_alpha": len(alpha_panels) if fs == "RA" else 0,
                   "seed": SEED, "protocol": PROTOCOL_VERSION,
                   "protocol_sha16": proto_sha[:16],
                   "elapsed_s": round(time.time() - tm0),
                   "pred_file": pred_file,
                   "prediction_sha256": _sha_file(EXP / "predictions" / pred_file),
                   "params": _params_of(model)}
            ent["runtime_binding_sha256"] = binding_for_entry(ent)
            ledger.append(ent)
            _merge_ledger(ledger_p, ledger)
            p(f"[fold{k} {mkey}] ic={m_ic:+.4f} pos={ent['pos_ic_share']} "
              f"cov={cov:.3f} to={ent['turnover']} ({ent['elapsed_s']}s)")
            del pred, Pv, pp
        # 折完释放该折 alpha
        del alpha_panels

    # ---- 汇总 OOF ----
    if args.skip_assemble:
        p(f"[pku_ml] DONE (skip assemble, worker) total={time.time() - t0:.0f}s")
    else:
        assemble_oof(EXP, ledger, fold_sel, idx, cols, y5, tradable, valid, p)
        p(f"[pku_ml] DONE total={time.time() - t0:.0f}s")


def t5_top_sets(pred_seg: pd.DataFrame, tradable_seg: pd.DataFrame):
    """与 pku_selection.daily_top_sets 同口径 (直接委托, 避免复制漂移)。"""
    from certalpha.pku_selection import daily_top_sets
    return daily_top_sets(pred_seg, tradable_seg)


def _params_of(model: str) -> dict:
    """主参数配置 (单配置纪律; pku_model_kernels 生产参数原样)。"""
    if model == "ridge":
        return {"alpha": 10.0, "n_irls": 1, "label": "cs_rank", "hl_years": HALF_LIFE_Y}
    if model == "lgbm":
        return {"objective": "regression", "lr": 0.05, "leaves": 63, "min_data": 2000,
                "ff": 0.7, "bf": 0.7, "l2": 10.0, "rounds": 400}
    if model == "lgbmr":
        return {"objective": "lambdarank", "lr": 0.05, "leaves": 63, "min_data": 2000,
                "ff": 0.7, "bf": 0.7, "l2": 10.0, "rounds": 400, "relevance": "decile10"}
    if model == "cat":
        return {"loss": "RMSE", "iters": 400, "depth": 6, "l2": 5.0, "lr": 0.05,
                "early_stopping": "none(KNOWN_DIFFS)"}
    if model == "catr":
        return {"loss": "YetiRank", "iters": 400, "depth": 6, "l2": 5.0, "lr": 0.05}
    raise ValueError(model)


def assemble_oof(EXP: Path, ledger: list, fold_sel: list, idx, cols, y5, tradable,
                 valid, p) -> None:
    """每 (model,fs) 合并各折 val 段 → OOF 文件 + model_oof_summary.csv。"""
    from certalpha.prescreen import daily_rank_ic as _dric
    rows, summary = [], []
    groups: dict[tuple, list] = {}
    for e in ledger:
        if e["fold"] in fold_sel:
            groups.setdefault((e["model"], e["featset"]), []).append(e)
    for (model, fs), ents in sorted(groups.items()):
        ents = sorted(ents, key=lambda e: e["fold"])
        parts = []
        for e in ents:
            seg = pd.read_parquet(EXP / "predictions" / e["pred_file"])
            parts.append(seg)
        full = pd.concat(parts)
        full = full[~full.index.duplicated()]
        # 逐折指标 (来自 ledger, 评分即写出时点)
        ics = [e["rank_ic_mean"] for e in ents]
        ic_means = [x for x in ics if x is not None and x == x]
        # 重算 OOF 逐日 IC (拼接后一次, 仅用于滚动图/汇总, 不回写任何模型)
        oof_pred = full.where(valid.reindex(full.index))
        ic_series = _dric(oof_pred, y5.reindex(full.index), min_stocks=30)
        cov = float(tm.coverage(full, y5.reindex(full.index)).mean())
        tos = [e["turnover"] for e in ents if e.get("turnover") is not None]
        mean_ic = float(ic_series.mean()) if len(ic_series) else np.nan
        icir = mean_ic / max(float(ic_series.std()), 1e-9) if len(ic_series) else np.nan
        worst = float(min(ic_means)) if ic_means else np.nan
        pos_share = float((ic_series > 0).mean()) if len(ic_series) else np.nan
        to_mean = float(np.mean(tos)) if tos else np.nan
        fold_std = float(np.std(ic_means, ddof=1)) if len(ic_means) > 1 else 0.0
        score = mean_ic - 0.5 * fold_std - 0.02 * (0 if to_mean != to_mean else to_mean) \
            - 0.5 * max(0.0, -worst)
        # OOF 长表 (按 (date,code) 展平, 与 stack 同序; 全列显式物化)
        T1, N1 = full.shape
        P = full.to_numpy(np.float64)
        m = np.isfinite(P)
        date_fold: dict = {}
        for e in ents:
            for d in pd.read_parquet(EXP / "predictions" / e["pred_file"]).index:
                date_fold[d] = e["fold"]
        pr = pd.DataFrame({
            "date": np.repeat(full.index.to_numpy(), N1)[m.ravel()],
            "code": np.tile(full.columns.to_numpy(), T1)[m.ravel()],
            "outer_fold": np.repeat(full.index.to_numpy(), N1)[m.ravel()],
            "prediction": P[m],
            "label": y5.reindex(full.index).to_numpy(np.float64)[m],
            "tradable": tradable.reindex(full.index).to_numpy(dtype=bool)[m],
        })
        pr["outer_fold"] = pr["date"].map(date_fold)
        pr["prediction_rank"] = pr.groupby("date")["prediction"] \
            .rank(ascending=False, method="first")
        pr = pr[["date", "code", "outer_fold", "prediction", "prediction_rank",
                 "label", "tradable"]]
        fp = EXP / "predictions" / f"oof_{model}_{fs}.parquet"
        pr.to_parquet(fp)
        pr.head(1000).to_csv(EXP / "predictions" / f"oof_{model}_{fs}_head.csv",
                             index=False)
        ic_series.to_frame("rank_ic").to_csv(EXP / "metrics" / f"ic_daily_{model}_{fs}.csv")
        summary.append({"model": model, "featset": fs,
                        "mean_rankic": round(mean_ic, 5),
                        "icir": round(icir, 4),
                        "pos_ic_share": round(pos_share, 4),
                        "worst_fold_rankic": round(worst, 5),
                        "fold_std": round(fold_std, 5),
                        "coverage": round(cov, 4),
                        "turnover": round(to_mean, 4) if to_mean == to_mean else None,
                        "score": round(score, 5),
                        "n_folds": len(ents), "n_oof_days": int(len(ic_series)),
                        "folds": [e["fold"] for e in ents],
                        "oof_file": fp.name,
                        "oof_sha16": _sha_file(fp)[:16]})
        p(f"[oof] {model}_{fs}: mean_ic={mean_ic:+.4f} icir={icir:.2f} "
          f"worst={worst:+.4f} score={score:+.4f} days={len(ic_series)}")
    if summary:
        sdf = pd.DataFrame(summary).sort_values("score", ascending=False)
        sdf.to_csv(EXP / "metrics" / "model_oof_summary.csv", index=False)
        _atomic_json(EXP / "metrics" / "model_oof_summary.json", summary)
        p(f"[oof] summary -> metrics/model_oof_summary.csv "
          f"(best={sdf.iloc[0]['model']}_{sdf.iloc[0]['featset']} "
          f"score={sdf.iloc[0]['score']})")


if __name__ == "__main__":
    main()
