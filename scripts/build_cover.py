# -*- coding: utf-8 -*-
"""CertAlpha 参赛封面 v3 — 16:9 简洁版 (1920x1080).
封面只做三件事: 主张 / 三个主数字 / 署名. 其余细节全部留给 PPT 与手册.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

NAVY, BRIGHT, RED, GRAY = "#17365D", "#00B0F0", "#C0504D", "#8A99A8"
plt.rcParams["font.family"] = ["Microsoft YaHei"]

fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 192); ax.set_ylim(0, 108); ax.axis("off")

# 白底 + 上下深蓝条 + 青色细线
ax.add_patch(Rectangle((0, 0), 192, 108, fc="white"))
ax.add_patch(Rectangle((0, 102.5), 192, 5.5, fc=NAVY))
ax.add_patch(Rectangle((0, 0), 192, 5.5, fc=NAVY))
ax.add_patch(Rectangle((0, 101.8), 192, 0.7, fc=BRIGHT))
ax.add_patch(Rectangle((0, 5.5), 192, 0.7, fc=BRIGHT))

# 顶栏: 赛事名
ax.text(96, 105.6, "北大金融 AI 智能体创新大赛 · 方向二", fontsize=13,
        color="#C7D5E4", ha="center")

# 主标题
ax.text(10, 88, "CertAlpha", fontsize=66, color=NAVY, weight="bold")
ax.text(10, 78, "AI 驱动的纪律化因子挖掘智能体", fontsize=24, color=NAVY, weight="bold")
ax.add_patch(Rectangle((10, 73.5), 24, 0.9, fc=BRIGHT))

# 一句话主张
ax.text(10, 66, "让 LLM 负责探索假设，让闸门负责否决。", fontsize=17, color="#5A6B7B")

# 三个主数字
band_y, band_h = 32, 26
ax.add_patch(Rectangle((10, band_y), 172, band_h, fc="#F2F7FB"))
ax.add_patch(Rectangle((10, band_y), 172, 0.55, fc=BRIGHT))
nums = [
    ("5,570", "个候选进入验证流水线", NAVY),
    ("1", "个通过全部五层闸门", RED),
    ("2.73 → 1.23", "独立验证器抓出主管线自身的错误", NAVY),
]
slot = 172 / 3
for i, (num, cap, c) in enumerate(nums):
    x0 = 10 + i * slot
    if i > 0:
        ax.plot([x0, x0], [band_y + 3, band_y + band_h - 3], color="#D4DFE9", lw=1.2)
    ax.text(x0 + slot / 2, band_y + 16.5, num, fontsize=42, color=c, weight="bold", ha="center")
    ax.text(x0 + slot / 2, band_y + 5, cap, fontsize=13, color="#5A6B7B", ha="center")

# 署名
ax.text(96, 20.5, "团队：摸鱼办主任兼副主任", fontsize=16, color=NAVY,
        weight="bold", ha="center")
ax.text(96, 15.5, "2026-09", fontsize=11, color=GRAY, ha="center")

fig.savefig("submission_assets/certalpha_cover.png", dpi=100, facecolor="white")
print("saved 16:9 minimal cover")
