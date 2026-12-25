import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# -*- coding: utf-8 -*-
"""CertAlpha Figure 1 — 投稿级四面板证据图 (nature-figure Python 轨, v2).

核心结论: 纪律闸门体系既真实否决(假阴性率0.35%), 又能在数据维度
扩展后放行第一个全链通过因子——"它说挖到了你敢信"。
面板推断角色(互不重复):
  a 淘汰漏斗(筛选强度)  b 入池因子分层组合净值(收益证据)
  c 滚动12月RankIC(时域稳定性)  d 初筛假阴性穷举曲线(闸门校准)
v2 修复: 线性漏斗轴+阶段图例 / 对数轴仅基刻度(消除4.55pt小字) /
  IC地板白底框 / 日值降噪+图例 / d箭头收进区内+去y=0灰线 / 标题留白.
"""
import json
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, _ca_path('CERTALPHA_USER_ROOT', r"\AppData\Local\hermes\skills\content\nature-figure\scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
})
C_BLUE, C_RED, C_GRAY, C_ORANGE, C_GREEN = "#1f4e79", "#c0392b", "#7f8c8d", "#e67e22", "#27ae60"
WBBOX = dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85)

D = json.load(open("certalpha_runs/figure_data.json", encoding="utf-8"))
fig, axes = plt.subplots(2, 2, figsize=(7.1, 6.6), dpi=150)
fig.subplots_adjust(left=0.085, right=0.97, top=0.90, bottom=0.085,
                    wspace=0.30, hspace=0.36)

# ── a 淘汰漏斗(线性轴, 数值强调) ──
ax = axes[0, 0]
fn = D["funnel"]
labels = ["候选", "快速过闸", "多样性", "官方复核", "confirm入池"]
vals = [fn["candidates"], fn["fast_pass"], fn["diverse"],
        fn["official_pass"], fn["confirm_admitted"]]
colors = [C_GRAY, C_BLUE, C_BLUE, C_ORANGE, C_GREEN]
y = np.arange(len(vals))[::-1]
ax.barh(y, vals, color=colors, height=0.62)
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6.5)
ax.set_xlim(0, 1400)
for yi, v in zip(y, vals):
    ax.text(v + 18, yi, str(v), va="center", fontsize=6.5, color="#2c3e50")
ax.set_xlabel("候选数")
ax.tick_params(labelsize=6.5)
ax.xaxis.set_major_locator(mticker.MultipleLocator(400))
ax.set_title("a  筛选漏斗: 1110 → 1", loc="left", fontweight="bold", fontsize=8)

# ── b 分层组合净值 ──
ax = axes[0, 1]
nv = D["nav"]
dates = pd.to_datetime(nv["dates"])
nav = np.array(nv["values"])
ax.plot(dates, nav, color=C_BLUE, lw=1.1)
ax.set_yscale("log")
ax.axhline(1.0, color=C_GRAY, lw=0.6, ls="--")
for d0, lab, col in ((nv["train_end"], "train", C_GRAY),
                     (nv["val_end"], "val", C_ORANGE),
                     (nv["holdout_start"], "holdout", C_RED)):
    dd = pd.Timestamp(d0)
    if dates.min() <= dd <= dates.max():
        ax.axvline(dd, color=col, lw=0.7, ls=":", alpha=0.85)
        ax.annotate(lab, xy=(dd, ax.get_ylim()[1]), xytext=(-2, -2),
                    textcoords="offset points", ha="right", fontsize=6.5,
                    color=col, bbox=WBBOX)
ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
ax.yaxis.set_minor_formatter(mticker.NullFormatter())
ax.yaxis.set_major_locator(mticker.LogLocator(numticks=6))
ax.set_ylabel("多空组合净值 (对数)")
ax.set_xlabel("年份")
ax.tick_params(labelsize=6.5)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.legend(handles=[Line2D([], [], color=C_BLUE, lw=1.1, label="Top−Bottom 多空")],
          loc="upper left", fontsize=6.5, frameon=True, facecolor="white",
          edgecolor="none", framealpha=0.85)
ax.set_title("b  入池复合因子分层组合", loc="left", fontweight="bold", fontsize=8)

# ── c 滚动12月 RankIC ──
ax = axes[1, 0]
ri = D["rolling_ic"]
rd = pd.to_datetime(ri["dates"])
roll = pd.Series(ri["roll252"], index=rd)
daily = pd.Series(ri["daily"], index=rd)
ax.plot(rd, daily, color=C_GRAY, lw=0.25, alpha=0.22)
ax.plot(rd, roll, color=C_BLUE, lw=1.2)
ax.axhline(0, color=C_RED, lw=0.7, ls="--")
ax.axhline(0.02, color=C_GRAY, lw=0.5, ls=":")
ax.set_ylim(-0.08, 0.24)
ax.annotate("IC 地板 0.02", xy=(0.985, 0.021), textcoords="axes fraction",
            xytext=(0.985, 0.021), ha="right", va="bottom", fontsize=6.5,
            color=C_GRAY, bbox=WBBOX)
ax.tick_params(labelsize=6.5)
ax.set_ylabel("日 RankIC / 滚动12月均值")
ax.set_xlabel("年份")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.set_xlim(rd.min() - pd.Timedelta(days=200), rd.max() + pd.Timedelta(days=200))
ax.legend(handles=[Line2D([], [], color=C_GRAY, lw=0.4, alpha=0.5, label="日 RankIC"),
                   Line2D([], [], color=C_BLUE, lw=1.2, label="滚动12月均值")],
          loc="lower left", fontsize=6.5, frameon=True, facecolor="white",
          edgecolor="none", framealpha=0.85)
ax.set_title("c  样本外 IC 稳定性", loc="left", fontweight="bold", fontsize=8)

# ── d 初筛假阴性穷举曲线 ──
ax = axes[1, 1]
fc = D["fn_curve"]
ax.step(fc["n"], fc["k"], where="post", color=C_RED, lw=1.2)
ax.set_xlim(0, fc["total_rejected"] + 60)
ax.set_ylim(-0.4, max(fc["k"]) + 4.5)
ax.set_xlabel("已复核被拒因子数")
ax.set_ylabel("官方翻案数")
ax.tick_params(labelsize=6.5)
ax.annotate(f"假阴性率 {fc['fn_found']/fc['total_rejected']:.2%}\n"
            f"({fc['fn_found']}/{fc['total_rejected']}, 全在擦线带)",
            xy=(fc["n"][-1] - 200, fc["k"][-1]), xytext=(0.06, 0.95),
            textcoords="axes fraction", fontsize=6.5, color=C_RED,
            ha="left", va="top",
            arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.7,
                            shrinkA=2, shrinkB=3))
ax.set_title("d  初筛准确率: 4241 穷举复核", loc="left", fontweight="bold", fontsize=8)

fig.suptitle("图 1  CertAlpha 纪律闸门体系: 筛选强度、入池因子证据与闸门自校准",
             x=0.085, ha="left", fontsize=9, fontweight="bold", y=0.965)

out = "certalpha_runs/figure1"
require_matplotlib_panel_alignment(
    fig, json_out=f"{out}.alignment.json",
    tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=False)
fig.savefig(f"{out}.pdf", bbox_inches="tight")
fig.savefig(f"{out}.svg", bbox_inches="tight")
fig.savefig(f"{out}.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{out}.tiff", dpi=600, bbox_inches="tight")
print("saved figure1.pdf/svg/png/tiff")
