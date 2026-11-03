# -*- coding: utf-8 -*-
"""图10: 官方过闸层按家族的 RankIC/ICIR 落区 + 图11: confirm 逐个展开."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "DejaVu Sans"],
    "axes.edgecolor": "#B8C4D0", "axes.linewidth": 0.8,
    "axes.labelcolor": "#17365D", "xtick.color": "#5A6B7B", "ytick.color": "#5A6B7B",
    "text.color": "#17365D", "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.grid": True, "grid.color": "#E3EAF1", "grid.linewidth": 0.6, "font.size": 10,
})
NAVY, BLUE, LBLUE, GRAY, RED = "#17365D", "#00B0F0", "#9DC3E6", "#8496A9", "#C0504D"
d = json.load(open("certalpha_runs/ppt_metric_detail.json", encoding="utf-8"))

FAM_CN = {
    "pair": "乖离-量能差", "corrvcema": "量价相关EMA", "corrcaema": "量价相关EMA(收)",
    "corrvcsm": "量价相关平滑", "volstd": "波动率", "volstdema": "波动率EMA",
    "corrvc": "量价相关", "corrca": "量价相关(收)", "cx_pv_fund": "跨风格复合",
}
fams = sorted(d["L2_by_family"].items(), key=lambda kv: -kv[1]["icir"]["p50"])

fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
for ax, key, xmax, thr, thrname in [
    (axes[0], "rankic", 0.085, 0.005, "IC地板 0.005"),
    (axes[1], "icir", 0.68, 0.30, "ICIR地板 0.30"),
]:
    ys = np.arange(len(fams))
    for i, (fam, st) in enumerate(fams):
        s = st[key]
        c = RED if fam == "cx_pv_fund" else (BLUE if s["p50"] >= thr else LBLUE)
        ax.plot([s["min"], s["max"]], [i, i], color=GRAY, lw=1.4, zorder=1)
        ax.plot(s["p50"], i, "o", color=c, ms=9, zorder=3)
        ax.text(xmax*0.99, i, f"n={s['n']}", fontsize=8.5, color=GRAY, ha="right", va="center")
    ax.axvline(thr, color=NAVY, ls="--", lw=1.1)
    ax.text(thr, -0.6, thrname, fontsize=8.5, color=NAVY, ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax.set_yticks(ys)
    if key == "rankic":
        ax.set_yticklabels([FAM_CN.get(f, f) for f, _ in fams], fontsize=9.5)
    else:
        ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_xlabel("RankIC" if key == "rankic" else "ICIR")
fig.suptitle("图10  官方过闸 33 因子按家族落区（灰线=家族内 min~max，圆点=家族中位；红=跨风格复合族）",
             fontsize=12, color=NAVY, y=1.03)
fig.savefig("submission_assets/figs/fig10_families.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved fig10_families.png")

# ---- 图11: confirm 逐个 (4 个不同因子) ----
cd = json.load(open("certalpha_runs/ppt_confirm_detail.json", encoding="utf-8"))
pick = {"d5e345": None, "ba5394": None, "f71cca": None, "516f5b": None}
for r in cd:
    for k in pick:
        if r["run"].endswith(k):
            pick[k] = r
uniq = [pick["d5e345"], pick["ba5394"], pick["f71cca"], pick["516f5b"]]
labels = ["A1复合\n(回填前)", "A1复合\n(回填后)", "低换手变体\n(PBO越线)", "R24跨风格复合\n(入池)"]
# A1 两列: needs_revision(旧) 与 rejected(DSR=0) 同指标不同裁决 → 展示台账回填前后
fig, ax = plt.subplots(figsize=(8.6, 4.0))
x = np.arange(4)
wf = [r["wf_icir"] for r in uniq]
icir = [r["icir"] for r in uniq]
ax.bar(x - 0.18, icir, 0.34, color=LBLUE, label="ICIR")
ax.bar(x + 0.18, [w/5 for w in wf], 0.34, color=BLUE, label="wf-ICIR (÷5 显示)")
for i, r in enumerate(uniq):
    ax.text(i - 0.18, r["icir"] + 0.02, f"{r['icir']:.2f}", ha="center", fontsize=9, color=NAVY)
    ax.text(i + 0.18, r["wf_icir"]/5 + 0.02, f"{r['wf_icir']:.2f}", ha="center", fontsize=9, color=NAVY)
    dsr_txt = f"DSR {r['dsr']}" + (f" | PBO {r['pbo']}" if r.get("pbo") else "")
    col = RED if r["status"] == "rejected" else NAVY
    ax.text(i, -0.12, dsr_txt, ha="center", fontsize=9, color=col, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9.5)
ax.set_ylim(-0.25, 1.35)
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_title("图11  confirm 层 4 个不同因子：表面指标全绿，裁决看 DSR/PBO", fontsize=11.5)
ax.legend(frameon=False, fontsize=9)
fig.savefig("submission_assets/figs/fig11_confirm.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved fig11_confirm.png")
