# -*- coding: utf-8 -*-
"""图9: 挖掘因子各层级的 RankIC/ICIR/wf-ICIR/DSR/PBO 分布区间."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "DejaVu Sans"],
    "axes.edgecolor": "#B8C4D0", "axes.linewidth": 0.8,
    "axes.labelcolor": "#17365D", "xtick.color": "#5A6B7B", "ytick.color": "#5A6B7B",
    "text.color": "#17365D", "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.grid": True, "grid.color": "#E3EAF1", "grid.linewidth": 0.6, "font.size": 10.5,
})
NAVY, BLUE, LBLUE, GRAY, RED = "#17365D", "#00B0F0", "#9DC3E6", "#8496A9", "#C0504D"
d = json.load(open("certalpha_runs/ppt_metric_ranges.json", encoding="utf-8"))

fig, axes = plt.subplots(1, 5, figsize=(12.6, 4.0))
panels = [
    ("RankIC", ["L1_fast", "L2_official_pass"], "rankic", "L1 全体 5,384 → L2 过闸 33"),
    ("ICIR", ["L1_fast", "L2_official_pass"], "icir", "L1 全体 → L2 过闸"),
    ("wf-ICIR", ["L3_confirm"], "wf_icir", "confirm 层 n=9"),
    ("DSR", ["L3_confirm"], "dsr", "confirm 层 n=9"),
    ("PBO", ["L3_confirm"], "pbo", "confirm 层 n=5"),
]
admitted = {"RankIC": d["admitted"]["rankic"], "ICIR": d["admitted"]["icir"],
            "wf-ICIR": d["admitted"]["wf_icir"], "DSR": d["admitted"]["dsr"], "PBO": d["admitted"]["pbo"]}
for ax, (name, layers, key, note) in zip(axes, panels):
    for li, layer in enumerate(layers):
        st = d[layer].get(key)
        if not st:
            continue
        y = 1 - li * 0.45
        if name == "RankIC":
            ax.text(-0.075, y, "候选层" if li == 0 else "过闸层", transform=ax.get_yaxis_transform(),
                    fontsize=8.5, color=GRAY, ha="right", va="center", clip_on=False)
        ax.plot([st["min"], st["max"]], [y, y], color=GRAY, lw=1.2, zorder=1)
        ax.plot([st["p25"], st["p75"]], [y, y], color=BLUE, lw=7, solid_capstyle="butt", alpha=0.75, zorder=2)
        ax.plot(st["p50"], y, "o", color=NAVY, ms=8, zorder=3)
    av = admitted[name]
    ax.plot(av, 0.02, "*", color=RED, ms=16, zorder=4)
    ax.set_title(name, fontsize=12, color=NAVY, pad=8)
    ax.text(0.5, -0.32, note, transform=ax.transAxes, fontsize=8, color=GRAY, ha="center")
    ax.set_ylim(-0.25, 1.35)
    if name == "wf-ICIR":
        ax.set_xlim(1.0, 6.6)
    ax.set_yticks([])
    ax.tick_params(labelsize=8.5)
fig.suptitle("图9  挖掘因子的指标落区：灰线=全距，蓝带=四分位距(IQR)，深蓝点=中位数，红星=入池复合因子",
             fontsize=12, color=NAVY, y=1.02)
fig.savefig("submission_assets/figs/fig9_ranges.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved fig9_ranges.png")
