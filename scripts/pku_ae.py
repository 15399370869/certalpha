# -*- coding: utf-8 -*-
"""pku_ae — 路线 B 最小 Autoencoder (D3 深度学习备选, 协议 profiles/pku_certalpha/dl_protocol_v1.json 待建)。

预注册常量 (开跑前冻结, 运行不得改动):
  输入特征   = families mom+kbar+pv+risk+liq 共 51 个 (量价 25 + 波动率 14 + 流动性 12), 排除 state/mkt
  结构       = K(51) -> 32 -> 8 -> 4 (encoder, ReLU); decoder 镜像 4 -> 8 -> 32 -> 51; 损失 MSE
  潜变量     = 4 (AE_Latent_01..04)
  训练       = 每个 outer fold 独立训练; seeds = [42, 43, 44]; Adam lr=1e-3; batch=4096; epochs=30
  标准化     = 仅用该 fold train 段 (fit 截止 v0-EMB-1) 完整行拟合 mean/std, score 段同变换
  评分窗口   = 与 D2 同 val 段 [v0, v1] (fold_positions), 掩码 = build_training_mask label_valid & feature_valid
  标签       = y5 = close(t+5)/close(t)-1 (复用 pku_ml.build_y5, dev 物理截断)
  线程       = OMP=1 合同 + torch threads=1 (与 pku_model_kernels v1.3 §6.4 同序, 不与 D2 抢核)
  输出       = certalpha_runs/pku_dl/pku_ae_v1/{latents/fold{k}_seed{s}.parquet,
               metrics/ae_train.csv, metrics/ae_score.csv, run.json}
纪律  = NaN 不填充 (完整行训练/评分, 覆盖率如实报告); outer val 只评分一次; 预测与评分同一次写出。
"""
import os
# v1.3 §6.4 线程合同: 必须在任何数值库导入前 (与 pku_ml 同序)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np
import pandas as pd

import pku_ml as pm  # noqa: E402  (module-level 只设 env/常量/断言)

DATA = pm.DATA
RUNS = REPO / "certalpha_runs" / "pku_dl" / "pku_ae_v1"
EMB = pm.EMB
FOLDS = pm.FOLDS
AE_FAMILIES = ("mom", "kbar", "pv", "risk", "liq")   # 51 = 15+6+4+14+12
SEEDS = (42, 43, 44)
EPOCHS = 30
BATCH = 4096
LR = 1e-3
LATENT_NAMES = ["AE_Latent_01", "AE_Latent_02", "AE_Latent_03", "AE_Latent_04"]
PROTOCOL_VERSION = "pku-ae-v1-4fold-y5"


def load_input_features(idx, cols, log) -> tuple[list[str], dict[str, np.ndarray]]:
    feat_man = pm.tm.load_feature_manifest()
    names = sorted(n for fam in AE_FAMILIES for n in feat_man["families"][fam])
    assert len(names) == 51, f"AE 输入特征数 {len(names)} != 51"
    cache: dict[str, np.ndarray] = {}
    for i, n in enumerate(names):
        fp = DATA / "features" / f"{n}.parquet"
        pm.tm.verify_batch_manifest_binding(fp)
        cache[n] = pd.read_parquet(fp).reindex(index=idx, columns=cols) \
                           .to_numpy(np.float32)
        if (i + 1) % 15 == 0:
            log(f"[ae] feature cache {i + 1}/{len(names)}")
    log(f"[ae] input cache done: {len(names)} panels")
    return names, cache


def build_model(torch, nn, k: int):
    enc = nn.Sequential(
        nn.Linear(k, 32), nn.ReLU(),
        nn.Linear(32, 8), nn.ReLU(),
        nn.Linear(8, 4),
    )
    dec = nn.Sequential(
        nn.Linear(4, 8), nn.ReLU(),
        nn.Linear(8, 32), nn.ReLU(),
        nn.Linear(32, k),
    )
    return enc, dec


def complete_rows(X: np.ndarray) -> np.ndarray:
    """X: (R, k) -> 完整行布尔掩码 (NaN/Inf 即不完整, 不填充)."""
    return np.isfinite(X).all(axis=1)


def train_one(torch, nn, X_fit: np.ndarray, seed: int, epochs: int,
              batch: int, lr: float) -> tuple[object, object, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    enc, dec = build_model(torch, nn, X_fit.shape[1])
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    loss_fn = nn.MSELoss()
    Xt = torch.from_numpy(X_fit.astype(np.float32))
    n = Xt.shape[0]
    g = torch.Generator().manual_seed(seed)
    last = float("nan")
    for _ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch):
            xb = Xt[perm[i:i + batch]]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(dec(enc(xb)), xb)
            loss.backward()
            opt.step()
        with torch.no_grad():
            last = float(loss_fn(dec(enc(Xt)), Xt))
    return enc, dec, last


def daily_rank_ic(y: np.ndarray, score: np.ndarray, valid: np.ndarray) -> dict:
    """y/score/valid: (T, N). 逐日截面 Spearman, 与 D2 cs_rank 口径一致. """
    from scipy.stats import rankdata  # noqa
    ics = []
    for t in range(y.shape[0]):
        m = valid[t] & np.isfinite(y[t]) & np.isfinite(score[t])
        if m.sum() < 30:
            continue
        ry = rankdata(y[t][m])
        rs = rankdata(score[t][m])
        c = np.corrcoef(ry, rs)[0, 1]
        ics.append(c)
    ics = np.asarray(ics, dtype=float)
    if ics.size == 0:
        return {"ic": float("nan"), "icir": float("nan"), "n_days": 0}
    sd = ics.std(ddof=1) if ics.size > 1 else float("nan")
    return {"ic": float(ics.mean()),
            "icir": float(ics.mean() / sd) if sd and np.isfinite(sd) else float("nan"),
            "n_days": int(ics.size)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="1,2,3,4")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--exp", default="pku_ae_v1")
    ap.add_argument("--score", action="store_true", help="训练后直接出外折 RankIC/稳定性/增量")
    args = ap.parse_args()
    fold_sel = [int(x) for x in args.folds.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    assert set(seeds) <= set(SEEDS), f"seeds {seeds} 超出预注册 {SEEDS}"

    import torch
    import torch.nn as nn
    torch.set_num_threads(1)

    exp = RUNS if args.exp == "pku_ae_v1" else REPO / "certalpha_runs" / "pku_dl" / args.exp
    (exp / "latents").mkdir(parents=True, exist_ok=True)
    (exp / "metrics").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log_f = (exp / "logs").mkdir(exist_ok=True) or (exp / "logs" / "pku_ae.log").open("a", encoding="utf-8")

    def p(msg: str) -> None:
        print(f"[ae] {msg}", flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    p(f"start {time.strftime('%Y-%m-%d %H:%M:%S')} folds={args.folds} seeds={seeds} "
      f"torch={torch.__version__} proto={PROTOCOL_VERSION}")

    # ---- 数据 (与 D2 同源同掩码) ----
    close_full = pm.tm.load_panel("train", "close")
    close, y5, lim = pm.build_y5(close_full)
    masks = pm.tm.build_training_mask(close, y5, flag_limit_up=lim,
                                      universe_member=pm.tm.load_panel("train", "universe_member").reindex_like(close),
                                      is_tradable=pm.tm.load_panel("train", "is_tradable").reindex_like(close))
    valid = masks["eval_valid"]
    idx, cols = y5.index, y5.columns
    v0v1 = pm.fold_positions(idx)
    names, cache = load_input_features(idx, cols, p)
    K = np.stack([cache[n] for n in names], axis=-1)          # (T, N, 51)
    y_arr = y5.to_numpy(np.float64)
    valid_arr = valid.to_numpy()
    p(f"data T={len(idx)} N={len(cols)} K={K.shape[-1]} "
      f"label_valid={int(valid_arr.sum())} ({time.time() - t0:.0f}s)")

    train_rows, score_rows = [], []
    train_rec, score_rec = [], []
    for k in fold_sel:
        v0, v1 = v0v1[k]
        fit_end = v0 - EMB - 1
        fit_i = np.arange(0, fit_end + 1)
        sc_i = np.arange(v0, v1 + 1)

        Xf_all = K[fit_i].reshape(-1, K.shape[-1])
        mf = complete_rows(Xf_all)
        X_fit = Xf_all[mf].astype(np.float32)
        mu = X_fit.mean(axis=0, keepdims=True)
        sd = X_fit.std(axis=0, keepdims=True)
        sd[sd < 1e-8] = 1.0
        X_fit_n = (X_fit - mu) / sd
        p(f"fold{k} fit rows={fit_i[0]}..{fit_i[-1]} complete={int(mf.sum())}/{len(mf)}")

        for s in seeds:
            enc, dec, tr_loss = train_one(torch, nn, X_fit_n, s, args.epochs,
                                          args.batch, args.lr)
            with torch.no_grad():
                Xs_all = K[sc_i].reshape(-1, K.shape[-1])
                ms = complete_rows(Xs_all)
                X_sc = ((Xs_all[ms] - mu) / sd).astype(np.float32)
                lat = enc(torch.from_numpy(X_sc)).numpy()
                rec = float(np.mean((dec(torch.from_numpy(X_sc)).numpy() - X_sc) ** 2))

            lat_full = np.full((len(sc_i), len(cols), 4), np.nan, dtype=np.float32)
            lat_full[ms.reshape(len(sc_i), len(cols))] = lat
            df = pd.DataFrame(
                lat_full.reshape(len(sc_i), -1),
                index=idx[sc_i],
                columns=pd.MultiIndex.from_product([LATENT_NAMES, cols]),
            )
            out_p = exp / "latents" / f"fold{k}_seed{s}.parquet"
            df.to_parquet(out_p)
            train_rec.append({"fold": k, "seed": s, "train_mse": tr_loss,
                              "complete_fit": int(mf.sum()), "n_fit": int(len(mf))})
            score_rec.append({"fold": k, "seed": s, "recon_mse": rec,
                              "complete_score": int(ms.sum()), "n_score": int(len(ms))})
            p(f"fold{k} seed{s} train_mse={tr_loss:.6f} recon_mse={rec:.6f} "
              f"latent-> {out_p.name} ({time.time() - t0:.0f}s)")
            if args.score:
                for li, lname in enumerate(LATENT_NAMES):
                    r = daily_rank_ic(y_arr[sc_i], lat_full[:, :, li],
                                      valid_arr[sc_i] & ms.reshape(len(sc_i), len(cols)))
                    score_rec[-1][f"ic_{lname}"] = r["ic"]
                    score_rec[-1][f"icir_{lname}"] = r["icir"]
                    score_rec[-1][f"ndays_{lname}"] = r["n_days"]
                p(f"fold{k} seed{s} RankIC done")

    pd.DataFrame(train_rec).to_csv(exp / "metrics" / "ae_train.csv", index=False)
    pd.DataFrame(score_rec).to_csv(exp / "metrics" / "ae_score.csv", index=False)
    run = {"proto": PROTOCOL_VERSION, "folds": fold_sel, "seeds": seeds,
           "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
           "input_features": names, "torch": torch.__version__,
           "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(time.time() - t0, 1)}
    (exp / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    p(f"DONE folds={fold_sel} elapsed={time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
