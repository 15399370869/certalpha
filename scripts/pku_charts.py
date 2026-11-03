# -*- coding: utf-8 -*-
"""pku_charts — 北京复赛 Day2 八张核心图 (消费 pku_oof_v1 产物, 只读)。

fig01 模型 OOF RankIC 对比    fig02 R/RA 消融
fig03 各 outer fold 表现       fig04 滚动 RankIC (20日)
fig05 正 IC 日占比             fig06 最差折
fig07 模型 OOF 预测相关矩阵    fig08 换手对比
输出: certalpha_runs/pku_ml/<exp>/metrics/figs/figNN_*.png + figs_index.json
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "certalpha_runs" / "pku_ml"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
STYLE = {"R": "#4C72B0", "RA": "#DD8452"}


def lbl(model: str, fs: str) -> str:
    names = {"ridge": "Ridge", "lgbm": "LGBM-Reg", "lgbmr": "LGBM-LambdaRank",
             "cat": "CatBoost-Reg", "catr": "CatBoost-YetiRank"}
    return f"{names.get(model, model)}\n[{fs}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="pku_oof_v1")
    args = ap.parse_args()
    EXP = RUNS / args.exp
    FIG = EXP / "metrics" / "figs"
    FIG.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(EXP / "metrics" / "model_oof_summary.csv")
    ledger = json.loads((EXP / "trial_ledger.json").read_text(encoding="utf-8"))
    led = pd.DataFrame(ledger)
    keys = [f"{r.model}_{r.featset}" for r in summary.itertuples()]
    summary = summary.assign(key=keys).sort_values("score", ascending=False)
    idx = {r.key: r for r in summary.itertuples()}
    index = []

    def save(fig, name: str, title: str) -> None:
        fp = FIG / f"{name}.png"
        fig.suptitle(title, fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(fp, dpi=140)
        plt.close(fig)
        index.append({"file": fp.name, "title": title})
        print("saved", fp.name, flush=True)

    # fig01 RankIC 对比
    s = summary.sort_values("mean_rankic", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(range(len(s)), s["mean_rankic"],
           color=[STYLE.get(k.split("_")[1], "#888") for k in s["key"]])
    ax.set_xticks(range(len(s)))
    ax.set_xticklabels(s["key"], rotation=30, ha="right", fontsize=8)
    ax.axhline(0, color="k", lw=0.6)
    for i, v in enumerate(s["mean_rankic"]):
        ax.text(i, v + (0.002 if v >= 0 else -0.006), f"{v:.3f}",
                ha="center", fontsize=7)
    ax.set_ylabel("OOF Mean RankIC")
    save(fig, "fig01_oof_rankic_compare", "图01 模型 OOF RankIC 对比 (4折拼接, y5标签)")

    # fig02 R/RA 消融
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    models = ["ridge", "lgbm", "lgbmr", "cat", "catr"]
    x = np.arange(len(models))
    for j, fs in enumerate(["R", "RA"]):
        vals = [idx[f"{m}_{fs}"].mean_rankic if f"{m}_{fs}" in idx else np.nan
                for m in models]
        ax.bar(x + (j - 0.5) * 0.36, vals, width=0.34, label=fs, color=STYLE[fs])
        for xi, v in zip(x, vals):
            if v == v:
                ax.text(xi + (j - 0.5) * 0.36, v + 0.0015, f"{v:.3f}",
                        ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(["Ridge", "LGBM-Reg", "LGBM-LR", "Cat-Reg", "Cat-YetiRank"])
    ax.axhline(0, color="k", lw=0.6)
    ax.legend(title="特征集")
    ax.set_ylabel("OOF Mean RankIC")
    save(fig, "fig02_r_ra_ablation", "图02 R/RA 消融 (RA=+折内top20公式Alpha)")

    # fig03 各折表现
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    folds = [1, 2, 3, 4]
    for i, k in enumerate(keys):
        row = led[(led["model"] + "_" + led["featset"] == k)]
        vals = [row[row["fold"] == f]["rank_ic_mean"].iloc[0] if len(
            row[row["fold"] == f]) else np.nan for f in folds]
        ax.plot(folds, vals, marker="o", label=k, lw=1.4)
    ax.set_xticks(folds)
    ax.set_xticklabels(["fold1\n(val2020)", "fold2\n(val2021)",
                        "fold3\n(val2022)", "fold4\n(val2023H1)"], fontsize=8)
    ax.axhline(0, color="k", lw=0.6)
    ax.legend(fontsize=7, ncol=2)
    ax.set_ylabel("Fold RankIC")
    save(fig, "fig03_fold_rankic", "图03 各 outer fold RankIC (时间滚动, 无随机划分)")

    # fig04 滚动 RankIC
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for k in keys:
        model, fs = k.rsplit("_", 1)
        fp = EXP / "metrics" / f"ic_daily_{model}_{fs}.csv"
        if not fp.exists():
            continue
        ic = pd.read_csv(fp, index_col=0, parse_dates=True)["rank_ic"]
        roll = ic.rolling(20, min_periods=5).mean()
        ax.plot(roll.index, roll.values, lw=1.2, label=k, alpha=0.85)
    ax.axhline(0, color="k", lw=0.6)
    ax.legend(fontsize=7, ncol=2)
    ax.set_ylabel("20日滚动 RankIC")
    save(fig, "fig04_rolling_rankic", "图04 OOF 滚动 RankIC (20日窗口)")

    # fig05 正 IC 日占比
    s5 = summary.sort_values("pos_ic_share", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(range(len(s5)), s5["pos_ic_share"], color="#55A868")
    ax.set_xticks(range(len(s5)))
    ax.set_xticklabels(s5["key"], rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    for i, v in enumerate(s5["pos_ic_share"]):
        ax.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=7)
    ax.axhline(0.5, color="r", lw=0.7, ls="--", label="随机=0.5")
    ax.legend()
    ax.set_ylabel("正 RankIC 日占比")
    save(fig, "fig05_pos_ic_share", "图05 正 RankIC 日占比 (OOF 逐日)")

    # fig06 最差折
    s6 = summary.sort_values("worst_fold_rankic")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    cols = ["#C44E52" if v < 0 else "#4C72B0" for v in s6["worst_fold_rankic"]]
    ax.bar(range(len(s6)), s6["worst_fold_rankic"], color=cols)
    ax.set_xticks(range(len(s6)))
    ax.set_xticklabels(s6["key"], rotation=30, ha="right", fontsize=8)
    ax.axhline(0, color="k", lw=0.6)
    for i, v in enumerate(s6["worst_fold_rankic"]):
        ax.text(i, v + (0.002 if v >= 0 else -0.008), f"{v:.3f}",
                ha="center", fontsize=7)
    ax.set_ylabel("最差折 RankIC")
    save(fig, "fig06_worst_fold", "图06 最差外折 RankIC (风险下限)")

    # fig07 预测相关矩阵 (OOF 日内排名相关, 池化)
    preds = {}
    for k in keys:
        model, fs = k.rsplit("_", 1)
        fp = EXP / "predictions" / f"oof_{model}_{fs}.parquet"
        if not fp.exists():
            continue
        d = pd.read_parquet(fp, columns=["date", "code", "prediction"])
        preds[k] = d
    if len(preds) >= 2:
        base_idx = None
        cols = {}
        for k, d in preds.items():
            srs = d.set_index(["date", "code"])["prediction"]
            cols[k] = srs
        wide = pd.DataFrame(cols).dropna()
        # 日内排名 (Spearman 口径) 后池化相关
        rank = wide.groupby(level=0).rank(pct=True)
        corr = rank.corr(method="pearson")
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(corr)))
        ax.set_yticklabels(corr.index, fontsize=7)
        for i in range(len(corr)):
            for j in range(len(corr)):
                ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center",
                        va="center", fontsize=6.5)
        fig.colorbar(im, shrink=0.8)
        save(fig, "fig07_pred_corr", "图07 模型 OOF 预测相关矩阵 (日内排名池化 Pearson)")

    # fig08 换手对比
    s8 = summary.dropna(subset=["turnover"]).sort_values("turnover")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(range(len(s8)), s8["turnover"], color="#8172B3")
    ax.set_xticks(range(len(s8)))
    ax.set_xticklabels(s8["key"], rotation=30, ha="right", fontsize=8)
    for i, v in enumerate(s8["turnover"]):
        ax.text(i, v + 0.008, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_ylabel("日均 Jaccard 换手 (Top10%)")
    save(fig, "fig08_turnover", "图08 换手对比 (官方 Jaccard 榜单口径)")

    (FIG / "figs_index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"CHARTS_DONE n={len(index)}", flush=True)


if __name__ == "__main__":
    main()
