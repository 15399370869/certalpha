# -*- coding: utf-8 -*-
"""CertAlpha 路演 PPT v3 — 论文严格格式 / 冷色偏白 / 26页 / 9张实证图.

结构: 封面 → 摘要+关键词 → §1是什么为什么 → §2做了什么实测 → §3创新点
     → §4同类对比(类别,不点名) → §5商业落地 → §6缺陷不足 → 结论 → 参考文献
配色: 白底, 深藏蓝 17365D, 亮蓝 00B0F0, 浅蓝 9DC3E6, 浅灰边框 D9E2EC
"""
import sys
from pathlib import Path

sys.path.insert(0, ".")
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

NAVY = RGBColor(0x17, 0x36, 0x5D)
BLUE = RGBColor(0x00, 0xB0, 0xF0)
LBLUE = RGBColor(0x9D, 0xC3, 0xE6)
PALE = RGBColor(0xE8, 0xF1, 0xF8)
GRAY = RGBColor(0x5A, 0x6B, 0x7B)
LGRAY = RGBColor(0xD9, 0xE2, 0xEC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xC0, 0x50, 0x4D)
YELLOW = RGBColor(0xE8, 0xA3, 0x1D)
GREEN = RGBColor(0x4E, 0x8F, 0x4E)
FONT = "Microsoft YaHei"

W, H = Inches(13.333), Inches(7.5)
FIGS = Path("submission_assets/figs")

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]


def slide():
    return prs.slides.add_slide(BLANK)


def _set_font(run, size, color=NAVY, bold=False, italic=False):
    f = run.font
    f.name = FONT
    f.size = Pt(size)
    f.color.rgb = color
    f.bold = bold
    f.italic = italic
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        rPr.append(ea)
    ea.set("typeface", FONT)


def text(s, x, y, w, h, lines, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    """lines: list of (txt, size, color, bold) or list of runs-lists."""
    tb = s.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs = ln if isinstance(ln, list) else [ln]
        for (t, sz, col, bd) in runs:
            r = p.add_run()
            r.text = t
            _set_font(r, sz, col, bd)
        p.space_after = Pt(4)
    return tb


def rect(s, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    sp = s.shapes.add_shape(shape, x, y, w, h)
    sp.fill.solid()
    sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line
        sp.line.width = Pt(0.75)
    sp.shadow.inherit = False
    return sp


def header(s, sec, title, sub=None):
    """论文式页眉: 编号小节 + 标题 + 细线."""
    rect(s, Inches(0), Inches(0), W, Inches(0.06), BLUE)
    lines = []
    if sec:
        lines.append((sec, 12, BLUE, True))
    lines.append((title, 24, NAVY, True))
    text(s, Inches(0.55), Inches(0.28), Inches(12.2), Inches(1.1), lines)
    if sub:
        text(s, Inches(0.55), Inches(1.28), Inches(12.2), Inches(0.4),
             [(sub, 12, GRAY, False)])
    rect(s, Inches(0.55), Inches(1.62), Inches(12.23), Emu(11430), LGRAY)


_PG = [1]  # 封面为第 1 页(无页脚), 从摘要起自动计数

def footer(s, n=None):
    _PG[0] += 1
    text(s, Inches(0.55), Inches(7.08), Inches(9), Inches(0.35),
         [("CertAlpha · AI 驱动纪律化因子挖掘智能体", 9, GRAY, False)])
    text(s, Inches(12.3), Inches(7.08), Inches(0.6), Inches(0.35),
         [(str(_PG[0]), 10, GRAY, True)], align=PP_ALIGN.RIGHT)


def pic(s, path, x, y, w=None, h=None):
    return s.shapes.add_picture(str(path), x, y, width=w, height=h)


def table(s, x, y, w, rows, col_w=None, header_fill=NAVY, fs=11, row_h=0.34):
    n_r, n_c = len(rows), len(rows[0])
    gt = s.shapes.add_table(n_r, n_c, x, y, w, Inches(row_h * n_r)).table
    if col_w:
        total = sum(col_w)
        for i, cw in enumerate(col_w):
            gt.columns[i].width = Emu(int(w * cw / total))
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = gt.cell(ri, ci)
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.04)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = str(val)
            if ri == 0:
                _set_font(r, fs, WHITE, True)
                cell.fill.solid(); cell.fill.fore_color.rgb = header_fill
            else:
                _set_font(r, fs, NAVY, ci == 0)
                cell.fill.solid()
                cell.fill.fore_color.rgb = PALE if ci == 0 else (WHITE if ri % 2 else RGBColor(0xF4, 0xF8, 0xFC))
    return gt


def callout(s, x, y, w, h, title, body, bar=BLUE, tcol=NAVY):
    rect(s, x, y, Inches(0.07), h, bar)
    rect(s, x + Inches(0.07), y, w - Inches(0.07), h, RGBColor(0xF7, 0xFA, 0xFD))
    text(s, x + Inches(0.25), y + Inches(0.08), w - Inches(0.4), h - Inches(0.16),
         [(title, 13, tcol, True), (body, 11.5, GRAY, False)])


def bullets(s, x, y, w, h, items, fs=13, gap=6):
    """items: list of (编号文本, 正文) 或 (标题, 正文) — 数字编号, 无圆点."""
    lines = []
    for i, (t, b) in enumerate(items, 1):
        lines.append([(f"{i}  ", fs, BLUE, True), (t, fs, NAVY, True),
                      (("　" + b) if b else "", fs - 1, GRAY, False)])
    tb = text(s, x, y, w, h, lines)
    for p in tb.text_frame.paragraphs:
        p.space_after = Pt(gap)
    return tb


# ============ S1 封面 ============
s = slide()
rect(s, Inches(0), Inches(0), W, H, WHITE)
rect(s, Inches(0), Inches(0), W, Inches(0.12), BLUE)
rect(s, Inches(0), Inches(7.38), W, Inches(0.12), BLUE)
text(s, Inches(1.0), Inches(1.7), Inches(11.3), Inches(0.5),
     [("北大金融AI智能体创新大赛 · 方向二", 14, GRAY, False)])
text(s, Inches(1.0), Inches(2.3), Inches(11.3), Inches(1.6),
     [("CertAlpha", 60, NAVY, True),
      ("AI 驱动纪律化因子挖掘智能体 —— 会自我审计的 AI 因子研究员", 20, BLUE, True)])
text(s, Inches(1.0), Inches(4.5), Inches(11.3), Inches(1.6),
     [("LLM 提假设 → 编译公式 → 闸门验证 → 签发证书 → 台账留痕", 15, NAVY, False),
      ("5,570 个候选因子 · 试验台账 20,342 事件（2026-09-09 实测） · 829/829 回归测试 · 挖掘段 2015-01~2023-08 真 PIT 池三组对账", 13, GRAY, False),
      ("团队名称：摸鱼办主任兼副主任", 12, GRAY, False)])
footer(s)

# ============ S2 摘要 ============
s = slide()
header(s, "ABSTRACT", "摘要", None)
text(s, Inches(0.55), Inches(2.0), Inches(12.2), Inches(3.9), [
    [("问题　", 14, RED, True),
     ("AI 可以一天生成几千个因子，但无法可靠回答「哪个不是运气」。", 14, NAVY, True)],
    ("解决　　CertAlpha 把因子研究变成一条可审计生产线：每次尝试都入台账，每个通过的因子都有可复算的证书。", 13, GRAY, False),
    [("证据　", 13, BLUE, True),
     ("5,570 个候选只有 1 个通过全链；独立验证器抓出并修正了系统自身的 Sharpe 计算 bug（2.73→1.23）；"
      "堵住前视泄漏后过闸数缩水 86%（219→31）。", 13, GRAY, False)],
    ("在中证1000 真实行情上分两段验证——挖掘段 1,243 票（PIT 幸存1000+退市243）×2,085 交易日（2015-01~2023-08 硬截断，"
     "按日 PIT 成分 38 期，2023-09 后数据物理不可见）、确认段 2023-09~2026-09 一次性封存终审，"
     "叠加 5,345 票·份点时（PIT）估值/预期/财务面板。"
     "2026-09-08 时间轴切割+真 PIT 池复审后，曾入池的因子在新协议一次性终审中被拒"
     "（DSR=0、PBO=0.517、确认段平台年化 -12.1%）——系统拒绝了自己签发过的结论，闸门不是摆设。", 12, GRAY, False),
    ("系统的产出是「少而真」：每一个通过都可回读工件复现，每一次拒绝都有台账依据。", 14, NAVY, True),
])
text(s, Inches(0.55), Inches(5.9), Inches(12.2), Inches(0.9), [
    [("三个主数字　", 13, BLUE, True),
     ("5,570", 15, NAVY, True), ("（尝试过的候选）　　", 13, GRAY, False),
     ("1", 15, NAVY, True), ("（通过全链的因子）　　", 13, GRAY, False),
     ("2.73 → 1.23", 15, NAVY, True), ("（系统抓出自己的错误）", 13, GRAY, False)],
    [("关键词　", 12, BLUE, True),
     ("因子挖掘；大语言模型；多重检验修正；点时数据（PIT）；Deflated Sharpe Ratio；可复现性；研究纪律", 12, NAVY, False)],
])
footer(s)

# S2b 裁判速读卡
s = slide()
header(s, "GLOSSARY", "裁判速读卡：四个词看懂全场", "不懂量化也能判断我们在卡什么——每张卡：是什么 / 类比你熟的 / 它卡住谁")
cards = [
    ("IC 准头", "因子预测明天涨跌的准确率", "像 AI 的 Accuracy", "卡「预测不靠谱」"),
    ("ICIR 稳定", "准头是不是天天稳，不是蒙对一次", "像 AI 的 F1-score", "卡「碰运气蒙对」"),
    ("DSR 扣运分", "试了 1 万次总有一次蒙对——DSR 专门扣这个运气分", "像考试防刷题刷出来的高分", "卡「试得多了总有神」"),
    ("PIT 防穿越", "绝不用未来的财报/成分算过去的收益", "像高考不许带明年的答案", "卡「数据穿越作弊」"),
]
for i, (t, d1, d2, d3) in enumerate(cards):
    x = Inches(0.55 + (i % 2) * 6.35)
    y = Inches(2.0 + (i // 2) * 1.95)
    rect(s, x, y, Inches(6.1), Inches(1.7), RGBColor(0xF7, 0xFA, 0xFD))
    rect(s, x, y, Inches(0.09), Inches(1.7), BLUE)
    text(s, x + Inches(0.25), y + Inches(0.12), Inches(5.7), Inches(1.5),
         [(t, 15, NAVY, True), (d1, 12, GRAY, False),
          ("类比：" + d2, 11, BLUE, False), (d3, 11.5, RED, True)])
callout(s, Inches(0.55), Inches(6.05), Inches(12.55), Inches(0.85),
        "为什么给你这张卡",
        "后面每一页的数字都能用这四张卡读懂：预筛卡 IC/ICIR，全检卡 DSR，数据层卡 PIT。"
        "我们卡的不是「数字不好看」，是「数字好看但来路不正」。", NAVY)
footer(s)

# ============ S3 目录（叙事四幕） ============
s = slide()
header(s, "CONTENTS", "目录：四步抓鬼", "陷阱 → 五步法 → 实测 → 自残——每一步都只回答一个问题")
toc = [
    ("1", "致命陷阱", "一个表面完美、实盘必死的「骗子因子」——你会中招吗？"),
    ("2", "抓鬼五步法", "每一层闸门只抓一种作弊手段：红=枪毙 黄=修正 绿=放行"),
    ("3", "测谎仪实测", "抓到了谁（DSR=0）· 误杀了谁（0.35%）· 新口径重跑全记录"),
    ("4", "自我纠错", "系统推翻自己签发的旧结论——铁面无私的证据"),
    ("5", "边界与承诺", "已证明 / 尚未证明对照表 + 复现承诺——Phase 1 交付，Phase 2 验收标准"),
]
for i, (n, t, d) in enumerate(toc):
    y = Inches(2.0 + i * 1.02)
    rect(s, Inches(0.8), y, Inches(0.55), Inches(0.55), PALE)
    text(s, Inches(0.8), y + Inches(0.05), Inches(0.55), Inches(0.5),
         [(n, 20, BLUE, True)], align=PP_ALIGN.CENTER)
    text(s, Inches(1.6), y, Inches(11.0), Inches(0.7),
         [[(t, 18, NAVY, True)], [(d, 12, GRAY, False)]])
footer(s)

# ============ §1 ============
# S4 1.1 是什么
s = slide()
header(s, "1.1", "CertAlpha 是什么", "一句话：一个会自我审计的 AI 因子研究员")
pic(s, FIGS / "fig1_funnel.png", Inches(0.7), Inches(1.95), w=Inches(6.1))
bullets(s, Inches(7.2), Inches(2.0), Inches(5.5), Inches(4.4), [
    ("五步闭环", "LLM 提假设 → 编译为公式 → 秒级预筛 → 五层闸门确认 → 证书+台账"),
    ("产出物", "不是信号，是「证书」：每个入池因子附带全链验证工件，可逐层回读"),
    ("类比", "不是挖矿的铲子，是矿里的质检局——铲子谁都有，质检报告没人出"),
])
callout(s, Inches(0.7), Inches(6.15), Inches(12.0), Inches(0.75),
        "定位声明", "CertAlpha 回答的问题不是「挖到了什么因子」，而是「你挖到的因子敢不敢信」。", BLUE)


# S4b 1.1b 致命陷阱：骗子因子
s = slide()
header(s, "1.1b", "致命陷阱：这个因子你会要吗？", "全部读数来自本系统真实台账（run ws_20260905_152910，旧协议 era）——它曾通过全部五层闸门")
table(s, Inches(0.7), Inches(1.95), Inches(6.6), [
    ["指标", "读数", "外行翻译"],
    ["RankIC", "0.077", "预测下一天涨跌的准头 7.7%（业内 2% 就算能用）"],
    ["ICIR", "0.81", "准头的稳定性——不是蒙对一次，是天天对"],
    ["分层单调", "严格单调", "买最看好的组最赚、最不看好的组最亏——教科书级"],
    ["回撤", "-20.9%", "四个候选里最浅"],
    ["样本外 IC", "0.043", "没参与训练的新数据上依然准"],
], fs=10.5, row_h=0.5)
text(s, Inches(7.6), Inches(2.1), Inches(5.1), Inches(3.6), [
    ("它死在哪？", 15, RED, True),
    ("① 挖掘段偷看了 2023-09 之后的行情（前视）", 12.5, NAVY, False),
    ("② 股票池是「活到今天的 1000 只」——踩过退市飞刀的票根本不在考场里（幸存者偏差）", 12.5, NAVY, False),
    ("③ 回测里买卖不花冲击成本——实盘专挑流动性耗尽的小票成交（成本幻觉）", 12.5, NAVY, False),
    ("", 6, GRAY, False),
    ("三刀砍完：年化 +13.7% → -12.1%", 14, RED, True),
    ("且系统最终用 DSR=0、PBO=0.517 拒绝了它——每一刀都有可回读工件（§2.4 自我纠错②）", 11.5, GRAY, False),
])
callout(s, Inches(0.7), Inches(5.95), Inches(12.0), Inches(0.95),
        "这就是我们做的事",
        "评委现在感受到的「原来好数字也会骗人」，就是 CertAlpha 五层闸门每天在防的事。"
        "下一节：五种作弊手段，五种抓法。", RED)
footer(s)

# S5 1.2 为什么做
s = slide()
header(s, "1.2", "为什么要做：因子研究的三个真痛点", None)
cards = [
    ("① 过拟合泛滥", "回测好看是常态，样本外死亡是结局。学术证据：大量已发表因子在多重检验修正后失效（Harvey et al. 2016 主张 t>3.0）；业界「因子动物园」的可复现率长期存疑。", RED),
    ("② 黑箱不可复现", "多数「AI 挖因子」方案只给结果不给证据链：用了多少试验？权重有没有偷看未来？封存段开过几次？——无人能答，因为无台账。", BLUE),
    ("③ 前视防不胜防", "泄漏藏在三层：数据层（报告期直接 join）、代码层（截断重算）、权重层（全样本 IC 定权重）。肉眼审不完，必须机器闸门化。", NAVY),
]
for i, (t, b, c) in enumerate(cards):
    x = Inches(0.7 + i * 4.15)
    rect(s, x, Inches(2.0), Inches(3.85), Inches(3.9), RGBColor(0xF7, 0xFA, 0xFD))
    rect(s, x, Inches(2.0), Inches(3.85), Inches(0.09), c)
    text(s, x + Inches(0.25), Inches(2.35), Inches(3.4), Inches(3.4),
         [(t, 16, NAVY, True), (b, 12, GRAY, False)])
callout(s, Inches(0.7), Inches(6.2), Inches(12.0), Inches(0.75),
        "我们的立场", "宁可拒绝 100 个真信号，不放过 1 个假信号——并用「双向证据」证明系统两个方向都在真实工作。", BLUE)
footer(s)

# S5b 1.3 如果没有 CertAlpha
s = slide()
header(s, "1.3", "如果没有 CertAlpha，会发生什么", "传统流程的每一步泄漏，都在本系统里留下了实测读数")
table(s, Inches(0.7), Inches(1.95), Inches(12.0), [
    ["研究环节", "传统流程的做法", "本系统实测的代价（工件可查）"],
    ["AI/研究员提假设", "想到什么跑什么，试过就忘", "5,570 个候选若不记账，多重检验修正无从谈起（DSR 分母缺失）"],
    ["回测", "全样本一次跑完，直接出收益", "泄漏口径过闸 219 个；堵住泄漏后仅 31 个（-86%）——旧流程的 86% 「发现」是泄漏"],
    ["发现漂亮结果", "人工挑好看的进报告", "A1 复合表面全绿，DSR=0 否决：最漂亮的那个恰恰是运气"],
    ["人工解释/发布", "负结果不写进任何记录", "AI 生成 4 因子全死于封存段——传统流程会全部发布，本系统全部拦下"],
    ["无人复核", "结果=结论", "独立验证器抓出主管线自身 Sharpe bug（2.73→1.23）——没人复核的系统连自己的错都发现不了"],
], col_w=[2.2, 4.4, 5.4], fs=10.5, row_h=0.8)
callout(s, Inches(0.7), Inches(6.2), Inches(12.0), Inches(0.75),
        "一句话", "传统流程每一步都「可能对」；CertAlpha 让每一步「可验证」。差距不在挖得多少，在错误发现率。", NAVY)
footer(s)

# ============ §2 ============
# S6 2.1 架构
s = slide()
header(s, "2.1", "系统做了什么：五步闭环架构", None)
steps = [
    ("假设生成", "LLM + RAG\n166 篇PDF原件库", "经济逻辑先行\n拒绝无机制表达式"),
    ("编译", "受限 AST\n白名单算子", "杜绝任意代码执行\n任何来源强制编译为受限AST\n验证=机器可判定的结构检查"),
    ("快速预筛", "向量化 IC/ICIR\n秒级", "4,460 因子 354s\n保守带防擦线漏放"),
    ("严格确认", "五层闸门\n封存终审", "前视/协议/预筛/全检/封存\n内含 8 道子闸"),
    ("证书+台账", "带指纹工件\n20,342 事件", "每次试验留痕\nDSR 有真实分母"),
]
for i, (t, m, d) in enumerate(steps):
    x = Inches(0.55 + i * 2.55)
    rect(s, x, Inches(2.1), Inches(2.3), Inches(0.62), NAVY if i == 3 else PALE)
    text(s, x, Inches(2.18), Inches(2.3), Inches(0.5),
         [(t, 14, WHITE if i == 3 else NAVY, True)], align=PP_ALIGN.CENTER)
    text(s, x, Inches(2.9), Inches(2.3), Inches(1.0), [(m, 11, BLUE, True)], align=PP_ALIGN.CENTER)
    text(s, x, Inches(3.9), Inches(2.3), Inches(1.6), [(d, 10.5, GRAY, False)], align=PP_ALIGN.CENTER)
    if i < 4:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x + Inches(2.3), Inches(2.24), Inches(0.26), Inches(0.34))
        ar.fill.solid(); ar.fill.fore_color.rgb = LBLUE; ar.line.fill.background(); ar.shadow.inherit = False
callout(s, Inches(0.55), Inches(5.6), Inches(12.2), Inches(1.15),
        "工程事实", "全量回归 829/829 通过（43 个测试文件）；面板装载 85s→0.7s（pickle 缓存）；"
        "daily_rank_ic 1.9s→0.05s；快速评估 4,460 因子约 354s。所有数字可回读 certalpha_runs/ 工件。", BLUE)
footer(s)

# ---- 2.1a~2.1f 五层闸门逐层讲透（评委零基础向）----
_CN = {"a": "一", "b": "二", "c": "三", "d": "四", "e": "五"}

def gate_slide(no, name, plain, what, prevents, how, fail, code, example, ex_color=BLUE):
    s = slide()
    header(s, no, f"五层闸门 · 第{_CN[no[-1]]}层：{name}", f"这一层只回答一件事：{plain}")
    text(s, Inches(0.55), Inches(1.85), Inches(12.2), Inches(0.55),
         [[(plain, 17, RED, True)]])
    text(s, Inches(0.55), Inches(2.42), Inches(12.2), Inches(0.5),
         [[("一句话", 13, BLUE, True), ("　" + what, 13, NAVY, False)]])
    rows = [
        ("防什么错", prevents, RED),
        ("怎么工作", how, NAVY),
        ("不过会怎样", fail, GRAY),
        ("代码在哪", code, GRAY),
    ]
    y = Inches(3.02)
    for t, b, c in rows:
        rect(s, Inches(0.55), y, Inches(0.07), Inches(0.72), c)
        text(s, Inches(0.75), y + Inches(0.02), Inches(1.7), Inches(0.4), [(t, 12.5, c, True)])
        text(s, Inches(2.5), y, Inches(10.3), Inches(0.8), [(b, 11.5, GRAY, False)])
        y += Inches(0.78)
    callout(s, Inches(0.55), Inches(6.22), Inches(12.2), Inches(0.82),
            "给评委的例子", example, ex_color)
    return s

s = gate_slide("2.1a", "编译与前视检测", "不能偷看答案", "把自由文本变成机器可检查的公式，并检测它有没有偷看未来。",
    "「作弊」——用明天的数据算今天的信号。回测收益虚高的头号来源，肉眼审代码审不完。",
    "① 受限 AST 编译：表达式解析为抽象语法树，节点仅允许白名单算子（rank/ts_mean/corr/delay 等），白名单内不提供任何跨日取值原语，因此「公式执行图中的时间穿越」在结构上不可表达；② 截断重算探针：在探针日期把数据砍断、只用「当时及以前」重算，与全量结果比对，以发现白名单之外的实现层泄漏——任何前视都无法通过「未来数据被砍掉后结果不变」这一检验。",
    "编译不过 = 不可验证 = 直接拒绝，不进入后续任何统计。",
    "orchestrator.process() ② 段；探针 record.stages.lookahead 落 {worst_diff, tol, checked_points} 可回读。",
    "A3 无泄漏重建实验：同一批 4,460 个候选，堵住泄漏后快速过闸 219→31（-86%），官方复核过闸 15→7（-53%）——泄漏的代价第一次被量化，这就是为什么需要闸门而不是人眼。")
footer(s)

s = gate_slide("2.1b", "评估协议", "不能假装能交易", "把因子和收益数据「修正到真实交易世界」，再去检验。",
    "「不可交易」——纸面冠军：信号全来自买不进的涨停股、日成交几百万的小票、没扣的成本。",
    "五个可组合开关：缩尾（1%/99% 分位，防妖股单点扭曲截面）；中性化（对流动性代理按日截面回归取残差，剥离「其实在赌小票」的暴露——低波/SLP 因子 R² 达 17%/16%）；可交易性（信号日涨停剔除，出场日涨跌停/停牌同样 mask）；流动性过滤（成交额低于门槛剔除）；成本模型（规模相关 per-stock 成本，口径三态强制标注）。",
    "这一层不淘汰因子，淘汰的是幻觉：让「更弱」被如实暴露而不是被掩盖（D3+P1 实验：f3 封存段 IC 从 0.0065 降到 0.0043，结论方向不变）。",
    "orchestrator ②c 段；开关全部进 protocol_hash——改协议=换研究，旧结论不继承。",
    "2026-09-08 新口径实测：平方根冲击成本 k·σ·√(订单/日均成交额) 计入平台复刻后，四个因子挖掘段年化从均值 +4.4%（无冲击对照）掉到 -6.7%（同窗对照：幸存者虚增 12.5pp/年；四方对账工件见技术附录）——固定费率掩盖的「流动性耗尽」成本被量化。")
footer(s)

s = gate_slide("2.1c", "廉价预筛", "不能连信号都没有", "秒级回答三个问题：有没有信号、稳不稳、盖得住几只票。",
    "「没信号」——统计上根本站不住的表达式，不值得花分钟级全检。",
    "RankIC≥0.02（A股日频量价因子扣费后经验地板）；ICIR≥0.3（年化≈t 4.7，高于 Harvey et al. 主张的 3.0）；覆盖度≥0.80（低于八成没法建仓）。另产 8 个信息读数（分组单调性+置换检验 p、信号半衰期、年化换手率等）只记录不设闸。",
    "5,570 个候选如果每个都跑全检，机器先死。预筛 0.08 秒/因子（4,460 个 354 秒），把全检候选砍到零头——它是成本漏斗的腰部。",
    "prescreen.py；阈值写死进 PrescreenThresholds 并入协议哈希，不现场调。",
    "千因子两轮实测：5,570 候选 → 过预筛 257 个（4.6%）。候选层 RankIC 中位为负（-0.010）——多数随机构造的表达式没有信号，这正是需要闸门的原因。")
footer(s)

s = gate_slide("2.1d", "昂贵全检（四子闸）", "不能因为试了几千次碰巧赢", "防「运气好」：把「你总共试了多少次」写进数学公式。",
    "「多重检验」——抛硬币选出连抛 15 次正面的「神人」，不是他厉害，是 5000 人里必然出一个。",
    "① walk-forward ICIR≥0.3：训练段切子窗，段段都稳才算稳；② 最差段 z>-1.96：允许某段平庸，不允许某段系统性反向；③ DSR≥0.95（主闸）：由台账试验计数 N 与候选 ICIR 横截面 σ 算出「纯运气门槛 SR₀」，再问你的 SR 超过它的概率；④ PBO≤0.5（条件闸）：参数族训练段最优在验证段掉出前 50% 的概率，无参数族时三态判定。",
    "DSR 不过 = 你的成绩在「试了 N 次」的前提下不算意外——拒绝，且失败同等入台账（分母继续变大）。",
    "fullcheck.py + trial_ledger；创新点：DSR 两个黑盒（N、σ）全部台账实测（9,932 个 ICIR 观测，σ_SR 实测 3.41），幸存者口径偏误 -12.3% 并列落账。",
    "否决面：A1 复合表面全绿（IC 0.041/ICIR 0.376/wf 1.55），DSR 以闸门运行时台账实测 8,928 次探索为分母算出 DSR=0 直接拒绝。放行面：跨风格复合 DSR=1.0、PBO=0.269 入池——闸门不是全拒的摆设。")
footer(s)

s = gate_slide("2.1e", "一次性封存终审", "不能考完试再看答案", "物理隔离最后一段数据，只允许看一次答案。",
    "「背答案」——反复调参调到样本外也通过，等于没有样本外。",
    "切点（现行协议 2023-09-01，经 MIG001 迁移留痕）之后数据在前四层期间物理隔离；过完四层才允许唯一一次检验：方向一致 + |IC|≥0.005 地板 + HAC z≥2（5 日持有期 IC 序列重叠，普通 z 虚高，HAC 才诚实）。检验完无论过否封存段永久作废。",
    "seal 文件落稳定目录（换工作目录绕不过）；seal 键=sha256(切点+代码+数据+协议+冻结候选集)——改任何一项旧封存即失效；2026-09-07 再加全局消耗登记：换阈值/换协议重跑同一切点直接拒绝（防「建闸门的人」自己作弊）。",
    "holdout.py ensure_seal/holdout_ic_check；候选锁 R1：封存前冻结候选清单，封存后新候选不得复用旧封存段。",
    "f3 传统反转因子：前四层全绿，封存段 IC 衰减到 0.0065、z=0.68 → 被第五层拒绝。真实 LLM 闭环 20 轮：4 个 AI 生成因子全过训练段、全死于封存段——AI 会过拟合，闸门会抓住。")
footer(s)

s = slide()
header(s, "2.1f", "抓鬼五步法：一图看懂", "🚦红=枪毙 🟡=修正 🟢=放行——每层只抓一种作弊手段，详细机制口头讲")
steps = [
    ("①编译+前视", "抓「偷看未来」", "毫秒", RED, "🚦枪毙"),
    ("②评估协议", "抓「纸面富贵」", "秒", YELLOW, "🟡修正"),
    ("③廉价预筛", "抓「没信号」", "0.08s/因子", RED, "🚦枪毙"),
    ("④昂贵全检", "抓「运气好」", "分钟", RED, "🚦枪毙"),
    ("⑤封存终审", "抓「背答案」", "一次性", GREEN, "🟢放行"),
]
# 流程条：5 个色块 + 箭头
for i, (t, c, cost, col, light) in enumerate(steps):
    x = Inches(0.45 + i * 2.52)
    rect(s, x, Inches(2.15), Inches(2.25), Inches(1.9), col)
    text(s, x, Inches(2.3), Inches(2.25), Inches(1.7),
         [(t, 14, WHITE, True), (c, 11.5, WHITE, True), ("", 6, WHITE, False),
          (cost, 10.5, WHITE, False), (light, 12, WHITE, True)],
         align=PP_ALIGN.CENTER)
    if i < 4:
        text(s, Inches(2.62 + i * 2.52), Inches(2.75), Inches(0.45), Inches(0.5),
             [("→", 20, NAVY, True)], align=PP_ALIGN.CENTER)
# 下方：判定物与拒绝去向（小字，一句话）
lanes = [
    ("AST白名单+截断重算", "台账留痕"),
    ("5开关修正到真实世界", "不淘汰，修正后送检"),
    ("RankIC/ICIR/覆盖度", "台账留痕"),
    ("wf/最差段/DSR/PBO", "台账留痕"),
    ("方向+地板+HAC z", "封存段永久作废"),
]
for i, (a, b) in enumerate(lanes):
    x = Inches(0.45 + i * 2.52)
    text(s, x, Inches(4.2), Inches(2.25), Inches(0.9),
         [(a, 10, NAVY, True), (b, 9.5, GRAY, False)], align=PP_ALIGN.CENTER)
callout(s, Inches(0.45), Inches(5.35), Inches(12.35), Inches(1.55),
        "为什么是一条流水线而不是一道大闸",
        "成本从毫秒到一次性递增：5,570 个候选的绝大多数死在最便宜的前层，昂贵后层只服务零头——纪律要能规模化才有意义。"
        "每一层的拒绝都同等入台账（失败也是数据），所以第四层的「你试了多少次」有真实分母，第五层的「只看一次」有全局登记锁。"
        "前四层用尽挖掘段数据，封存段根本没参与——顺序本身就是纪律。", BLUE)
footer(s)

# ---- 2.1g Gate Audit / Meta-Gate: 横向审计机制 ----
s = slide()
header(s, "2.1g", "Gate Audit：审计闸门本身的横向机制", "纵向闸门防因子出错，横向审计防闸门自身失效")
table(s, Inches(0.55), Inches(1.95), Inches(12.2), [
    ["审计问题", "机制", "本项目的证据 / 工件"],
    ["① 闸门有没有被调参？", "阈值写死入码并纳入 protocol_hash；改阈值=换协议，旧结论不继承；口径变更触发全量重跑", "三次口径变更（G3 σ前视修复 / 时间轴切割 / 覆盖度池内口径）每次重跑读数都变差；变更有 hash + 台账时间戳可审计"],
    ["② 有没有系统性误杀？", "影子重放：历史拒绝候选按现口径重放，统计错杀与漏放", "5,381 条重放，45 个到 L5，严格错杀 0 / 漏放 0；预筛淘汰理由逐条落账可复核"],
    ["③ 是否重复杀同一批？", "逐层独立判据（结构 / 交易性 / 统计 / 多重检验 / OOS），拒绝原因分域落账", "拒绝原因分域可查：A3 实验中泄漏口径与无泄漏口径过闸集合显著分离（219 vs 31）"],
    ["④ 研究自由度完整入账？", "每次试验 append-only 入台账（含编译失败 / 预筛拒绝）；诚实边界：未运行的脑内草稿无法登记", "台账 pe=10,389（2026-09-09 实测）；N 永为下界、DSR 因此系统性偏乐观——已写入缺陷清单 §6.1"],
], col_w=[2.6, 4.6, 5.0], fs=10.5, row_h=0.86)
callout(s, Inches(0.55), Inches(6.35), Inches(12.2), Inches(0.75),
        "定位", "纵向闸门回答「这个因子可不可信」，Gate Audit 回答「闸门本身可不可信」——验证系统因此可自证，而不只是筛子。", NAVY)
footer(s)

# S7 2.2 数据底座
s = slide()
header(s, "2.2", "数据底座：全部真实抓取，边界如实标注", "akshare 实抓，2026-09-05 冻结快照")
pic(s, FIGS / "fig7_data.png", Inches(0.6), Inches(1.95), w=Inches(6.4))
table(s, Inches(7.3), Inches(2.0), Inches(5.4), [
    ["数据集", "规模", "PIT 处理"],
    ["行情·挖掘段(新)", "1243票×2085日 (2015-01~2023-08)", "按日PIT成分38期+存活mask"],
    ["行情·确认段(新)", "同池 729日 (2023-09~2026-09)", "一次性封存(2023-09-01切点)"],
    ["退市股日线", "268只 (2015-01起, 腾讯源hfq)", "摘牌日逐日剔除(G4)"],
    ["估值", "1800票", "数据日期即生效"],
    ["分析师预期", "1745票", "研报日期 asof"],
    ["财务摘要", "1800票", "保守滞后规则"],
], fs=10.5, row_h=0.38)
bullets(s, Inches(7.3), Inches(4.7), Inches(5.4), Inches(2.2), [
    ("防前视三铁律", "effective_date asof 合并 / 缓存 schema 对齐 / 白名单进编译器必过前视测试"),
    ("诚实标注", "预期 55 票失败=无研报小票；财务无公告日期→年报+4月、季报+2月，宁晚不早"),
    ("时间轴切割(2026-09-08)", "挖掘段硬截断 2023-08-31(MINING_END 守卫入预筛/评估路径，读数落盘 mining_truncated_at)；"
     "封存切点迁移 2024-06-03→2023-09-01 经 migrate_holdout_regime 显式留痕(MIG001)，不静默绕过 G1"),
])
footer(s)

# S8 2.3 漏斗
s = slide()
header(s, "2.3", "挖掘漏斗：5,570 个候选的完整去向", "两轮千因子挖掘（R20–R24），全部真实评估")
pic(s, FIGS / "fig1_funnel.png", Inches(0.7), Inches(2.0), w=Inches(6.2))
table(s, Inches(7.3), Inches(2.05), Inches(5.4), [
    ["轮次", "候选", "快速过闸", "官方过闸"],
    ["千因子(价量)", "4,460", "219", "15"],
    ["R24(价量+新数据)", "1,110", "38", "4"],
    ["A3 无泄漏重建", "4,460", "31", "7"],
], fs=10.5, row_h=0.4)
callout(s, Inches(7.3), Inches(4.1), Inches(5.4), Inches(1.5),
        "A3 实测缩水", "A3 实验：同一候选池，修复因子级前视后快速过闸 219→31（-86%）、官方复核 15→7（-53%）。"
        "泄漏的代价第一次被量化——这就是为什么需要闸门而不是人眼。", RED)
callout(s, Inches(0.7), Inches(6.0), Inches(12.0), Inches(0.9),
        "关键转折", "量价族 5 因子 confirm 全拒 → 补数据维度（估值/预期/财务）→ 跨风格复合首次入池。"
        "「挖掘深度」有边界时，「数据广度」是出路。", BLUE)
footer(s)

# S9 2.4 双向证据
s = slide()
header(s, "2.4", "双向证据：系统既会拒绝，也会放行", "这是本项目的核心主张——两个方向都有实测")
pic(s, FIGS / "fig2_two_sided.png", Inches(0.7), Inches(1.95), w=Inches(7.3))
bullets(s, Inches(8.3), Inches(2.0), Inches(4.5), Inches(4.6), [
    ("否决面", "A1 复合：IC 0.041 / ICIR 0.376 / wf 1.55 表面全绿 → DSR=0 拒绝。闸门以 8,928 次实测探索量否决「运气冠军」（闸门运行时台账实测，见附件图17）"),
    ("入池面", "跨风格复合（旧协议）：ICIR 0.81 / DSR 1.0 / PBO 0.269 / holdout IC 0.043 全链通过"),
    ("自我纠错①", "独立验证器抓出主管线 Sharpe 年化 bug（√244 误用于 5 日收益），2.73→1.23，修复过程入证书"),
    ("自我纠错②(新)", "2026-09-08 时间轴切割+真 PIT 池重审：同一因子在新协议一次性终审被拒——DSR=0（N 为台账实测下界）、PBO=0.517、确认段平台年化 -12.1%。系统公开推翻自己签发过的结论，这才是闸门的最终形态"),
])
footer(s)

# S9b 2.4b AI 不只验证别人，它验证自己（头号案例独立页）
s = slide()
header(s, "2.4b", "AI 不只验证别人——它验证了自己", "本项目最有说服力的一个故事，全过程工件留痕")
chain = [
    ("主管线签发", "Sharpe = 2.73", "旧证书：全链 PASS 入池", NAVY),
    ("独立验证器", "不读主管线代码，仅凭证书工件重算全部闸门判定与净值统计", "", BLUE),
    ("发现", "年化口径错误：√244 误用于 5 日非重叠收益", "虚高 2.2 倍", RED),
    ("修正", "Sharpe = 1.23（ppy 按实际观测频率）", "旧证书 FAIL · 新证书 5/5 PASS", NAVY),
]
x = Inches(0.7)
for i, (t, b, extra, c) in enumerate(chain):
    w = Inches(2.85) if i != 1 else Inches(3.4)
    rect(s, x, Inches(2.3), w, Inches(1.9), RGBColor(0xF7, 0xFA, 0xFD))
    rect(s, x, Inches(2.3), w, Inches(0.08), c)
    text(s, x + Inches(0.18), Inches(2.55), w - Inches(0.36), Inches(1.6),
         [(t, 13, c, True), (b, 12, NAVY, True), (extra, 11, GRAY, False)])
    x += w + Inches(0.18)
    if i < 3:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x - Inches(0.17), Inches(3.05), Inches(0.16), Inches(0.4))
        ar.fill.solid(); ar.fill.fore_color.rgb = LBLUE; ar.line.fill.background(); ar.shadow.inherit = False
text(s, Inches(0.7), Inches(4.55), Inches(12.0), Inches(1.1), [
    ("同一套逻辑后来再次上演：2026-09-08 新协议一次性终审，系统公开推翻自己签发过的入池结论"
     "（DSR=0、PBO=0.517、确认段年化 -12.1%）。两次「自己否决自己」都有台账时间戳与前后证书可查。", 12.5, GRAY, False)])
callout(s, Inches(0.7), Inches(5.8), Inches(12.0), Inches(1.05),
        "为什么这页最重要", "如果验证器只能证明别人是对的，它还不够独立；真正的独立验证器，应该敢于否决自己的主管线。"
        "「自我审计」不是口号——本项目的品牌概念，由这两个实测案例背书。", NAVY)
footer(s)

# S10 2.5 证书读数
s = slide()
header(s, "2.5", "一个成功案例：完整展示一张 CertAlpha 证书", "run ws_20260905_152910（修正口径复跑）——5,570 个候选里走完全部五层的那一个")
table(s, Inches(0.7), Inches(2.0), Inches(7.0), [
    ["闸门", "读数", "阈值", "判定"],
    ["前视检测", "worst_diff=0", "截断重算一致", "PASS"],
    ["RankIC", "0.077", "≥0.005", "PASS"],
    ["ICIR", "0.809", "≥0.3", "PASS"],
    ["walk-forward ICIR", "1.55", "因果权重", "PASS"],
    ["DSR", "1.0", ">0.95", "PASS"],
    ["PBO", "0.269", "<0.5", "PASS"],
    ["封存终审", "holdout IC 0.043", "z_hac≥2.0", "PASS"],
    ["成本", "18.8bps 往返", "v2 四分量", "记录"],
], fs=10.5, row_h=0.42)
pic(s, FIGS / "fig4_monotonic.png", Inches(8.1), Inches(2.0), w=Inches(4.7))
callout(s, Inches(0.7), Inches(6.15), Inches(12.0), Inches(0.8),
        "换手警示（如实）", "annual_turnover 47.13 次/年，未扣成本前通过确认——实盘成本敏感性是已知待办（见 §6）。"
        "⚠ 协议状态：此证书为旧协议签发（2024-01 切点/固定池）。2026-09-08 新时间轴+真 PIT 池复审后，"
        "该因子被新协议一次性终审拒绝（DSR=0、PBO=0.517）——旧证书保留为历史工件并公开标注失效状态，不删除（见 §2.4 自我纠错②）。", RED)
footer(s)

# S11 2.6 证据图 figure1
s = slide()
header(s, "2.6", "入池因子证据总览", "筛选强度 / 分层组合净值 / 样本外 IC / 初筛复核（holdout 切分 2024-01）")
pic(s, Path("certalpha_runs/figure1.png"), Inches(6.9), Inches(1.78), w=Inches(5.07))
bullets(s, Inches(0.7), Inches(2.0), Inches(5.9), Inches(4.2), [
    ("a 筛选强度", "R24 轮 1,110 候选 → 38 快速 → 7 多样性 → 4 官方 → 1 confirm 入池，对数尺度下的断崖就是纪律的形状"),
    ("b 多空净值", "入池复合分层组合，红色虚线为 holdout 切分（2024-01）——切分点之后曲线仍上行，样本外未死"),
    ("c IC 稳定性", "样本外逐日 RankIC 分布，均值 0.043，无方向翻转"),
    ("d 闸门自校准", "4,241 个被拒因子穷举复核：假阴性率 0.35%，错杀全在擦线带——系统连自己的错杀率都有数"),
])
text(s, Inches(0.7), Inches(6.42), Inches(12.0), Inches(0.5),
     [("四面板证据图（源件图1，投稿级渲染，600dpi PDF/TIFF 随包分发）：a 漏斗筛选强度 1110→1；b 入池复合多空净值与 holdout 切分；c 样本外 IC 稳定性；d 初筛 4241 穷举复核", 10.5, GRAY, False)])
footer(s)

# S13 2.8 假阴性审计
s = slide()
header(s, "2.8", "闸门会不会错杀？4,241 个被拒因子的穷举复核", "初筛层假阴性率 0.35%（结论范围：初筛层，非全闸门体系）")
pic(s, FIGS / "fig3_fn_band.png", Inches(0.7), Inches(1.95), w=Inches(6.3))
bullets(s, Inches(7.4), Inches(2.0), Inches(5.3), Inches(4.4), [
    ("方法", "对全部 4,241 个快速拒绝候选用官方 prescreen 穷举复核（断点续跑，逐条落盘 ps_fullverify.jsonl）"),
    ("结果", "官方过闸 15 个，精确假阴性率 0.35%；错杀全部落在擦线带（ICIR 0.301–0.370）"),
    ("交叉验证", "分层抽样 160 个独立审计：假阴性 0.00%，与穷举一致"),
    ("改进方向", "擦线带自动复核机制（已列入 P1 路线图）"),
])
footer(s)

# S14b 2.10 指标落区
s = slide()
header(s, "2.10", "挖掘到的因子，指标落在哪些区间", "三层漏斗 × 五项核心指标，全部实测分布")
pic(s, FIGS / "fig9_ranges.png", Inches(0.55), Inches(1.85), w=Inches(8.1))
table(s, Inches(8.85), Inches(1.95), Inches(3.95), [
    ["层级", "RankIC", "ICIR"],
    ["全体候选 5,389", "-0.064~0.064", "-0.63~0.63"],
    ["中位数", "-0.010", "-0.10"],
    ["官方过闸 33", "0.028~0.076", "0.31~0.60"],
    ["过闸中位", "0.039", "0.356"],
    ["confirm wf-ICIR", "1.55~5.60 (n=9)", ""],
    ["confirm DSR", "两极: 0 或 1.0 (n=9)", ""],
    ["confirm PBO", "0.269~0.557 (n=5)", ""],
    ["入池复合", "0.061", "0.809"],
], fs=9, row_h=0.4)
bullets(s, Inches(0.55), Inches(5.75), Inches(8.1), Inches(1.3), [
    ("读法", "候选层 RankIC 中位为负（-0.010）——多数随机构造的表达式没有信号，这正是需要闸门的原因"),
    ("窄带", "过闸层 ICIR 挤在 0.31–0.60：地板 0.30 之上不宽，入池复合 0.809 是窄带外的离群点"),
    ("二值", "DSR 呈 0/1 两极——闸门是裁决不是打分；PBO 落在 0.269–0.557，仅 1 次越过 0.5 参考线（该运行未入池）"),
])
footer(s)

# S15b 2.11 家族落区
s = slide()
header(s, "2.11", "过闸因子按家族：信号集中在哪几类结构", "官方过闸 33 个的家族分解（图10）")
pic(s, FIGS / "fig10_families.png", Inches(0.55), Inches(1.9), w=Inches(8.3))
bullets(s, Inches(9.05), Inches(2.0), Inches(3.75), Inches(4.6), [
    ("量价相关族", "corrvcema/corrcaema/corrvcsm/corrvc/corrca 共 15 个，ICIR 中位 0.32–0.37——「量价背离」是过闸主力"),
    ("乖离-量能差族", "pair 9 个，ICIR 中位 0.373，RankIC 0.028~0.053"),
    ("跨风格复合", "cx_pv_fund 4 个，ICIR 中位 0.479、RankIC 中位 0.065——唯一显著高于纯量价族的家族，全部含 total_mv 或估值项"),
    ("波动率族", "volstd/volstdema 5 个，贴地板（0.31–0.32）——过闸但边际"),
])
callout(s, Inches(0.55), Inches(6.35), Inches(12.2), Inches(0.75),
        "结构结论", "纯量价族过闸 ICIR 上限 ≈0.39；突破 0.4 的全部是「量价 × 市值/估值」复合——与 B2 负结果（单风格池救不回）互证。", BLUE)
footer(s)

# S15c 2.12 confirm 逐个
s = slide()
header(s, "2.12", "confirm 层逐个裁决：同指标，不同命运", "4 个走到 confirm 的不同因子（图11），9 次运行含复跑")
pic(s, FIGS / "fig11_confirm.png", Inches(0.55), Inches(1.9), w=Inches(7.5))
table(s, Inches(8.3), Inches(2.0), Inches(4.5), [
    ["因子", "ICIR", "wf", "DSR", "PBO", "裁决"],
    ["A1复合(回填前)", "0.376", "1.55", "1.0", "—", "待修订"],
    ["A1复合(回填后)", "0.376", "1.55", "0.0", "—", "拒绝"],
    ["低换手变体", "0.721", "2.88", "1.0", "0.557", "拒绝"],
    ["R24跨风格复合", "0.809", "5.60", "1.0", "0.269", "入池"],
], fs=8.5, row_h=0.4)
bullets(s, Inches(8.3), Inches(4.35), Inches(4.5), Inches(2.4), [
    ("A1 两行同指标", "台账回填 8,906 次探索量前后（n_shared 2,055→10,961），DSR 从 1.0 翻到 0——分母决定裁决"),
    ("低换手变体", "ICIR 0.72 更高，死于 PBO 0.557>0.5——过拟合概率单独一票否决"),
])
footer(s)

# ============ §3 ============
# S15 3.1 创新一
s = slide()
header(s, "3.1", "创新一：试验台账驱动的多重检验修正", "DSR 的两个黑盒（试验数 N、试验波动 σ）全部台账化")
pic(s, FIGS / "fig6_sigma.png", Inches(0.8), Inches(1.95), w=Inches(6.4))
bullets(s, Inches(7.6), Inches(2.0), Inches(5.1), Inches(4.6), [
    ("原理", "DSR 零界 ≈ σ_SR·√(2·ln N)（Bailey & López de Prado 2014）。业界通行拍 σ 常数；我们从 trial_ledger 实测"),
    ("规模", "20,342 事件 = 10,389 process_entry + 9,932 ICIR 观测（2026-09-09 实测） / 检验力比 331×（远超 n≥30 下限）"),
    ("幸存者对照", "并列输出「仅幸存子集」口径 σ=2.99，量化 -12.3% 偏误——多数机构台账只记幸存者，该偏误系统性压低拒绝门槛"),
])
footer(s)

# S16 3.2 创新二
s = slide()
header(s, "3.2", "创新二：独立证书验证器", "证书由被审计系统自身生成 ≠ 第三方可核验")
bullets(s, Inches(0.7), Inches(2.0), Inches(6.3), Inches(4.6), [
    ("五层复核", "L1 结构完整 / L2 数据指纹 / L3 闸门重算 / L4 净值序列重算 / L5 封存一致性——verify_cert.py 不依赖主管线，从工件独立重算"),
    ("实证能力", "上线即抓出真 bug：主管线对 5 日非重叠收益硬编码 √244 年化，Sharpe 虚高 2.2 倍（2.73→1.23）。旧证书 FAIL、修复复跑 PASS——纠错过程本身入证书"),
    ("答辩价值", "评委可现场运行验证器复核任何一张证书，无需信任主管线"),
])
rect(s, Inches(7.3), Inches(2.0), Inches(5.3), Inches(4.5), RGBColor(0xF7, 0xFA, 0xFD))
text(s, Inches(7.6), Inches(2.2), Inches(4.8), Inches(4.1), [
    ("验证器输出（实测）", 13, BLUE, True),
    ("旧证书 ws_...516f5b", 11.5, NAVY, True),
    ("  L1✓ L2✓ L3✓ L4✗ Sharpe不一致 L5✓", 11, RED, False),
    ("复跑 ws_...1a0022", 11.5, NAVY, True),
    ("  L1✓ L2✓ L3✓ L4✓ L5✓  5/5 PASS", 11, NAVY, False),
    ("", 8, GRAY, False),
    ("python scripts/verify_cert.py <run_id>", 11, BLUE, False),
])
footer(s)

# S17 3.3 创新三
s = slide()
header(s, "3.3", "创新三：PIT 数据接入纪律", "三条铁律让「按日真实成分」从路线图变成现实")
bullets(s, Inches(0.7), Inches(2.0), Inches(12.0), Inches(4.6), [
    ("铁律一", "每个数据集带 effective_date，面板装载 asof 向后合并，禁止按报告期直接 join——估值 1800 票、预期 1745 票、财务 1800 票全部走此通道，14 个专项测试锁定"),
    ("铁律二", "缓存 schema 对齐现有行情缓存（票级 CSV + 抓取元数据），重试 3 次 + 失败清单落盘，断点续跑幂等"),
    ("铁律三", "新变量进编译器白名单必须走前视专项测试，全量回归绿后才开批量挖掘——漏洞 6（白名单 8 字段只挂 4）即被此纪律抓出"),
])
footer(s)

# S17b 3.4 第五层公信力仪表盘
# (影子重放实测数字已硬编码如下, 工件: certalpha_runs/shadow_replay_summary.json
#  2026-09-07 v2 修正版(冷启动根治+embargo): 5381 候选 / 到达影子 L5 45 次 / 严格错杀 0 / 漏放 0
#  影子 L5 判定: pass 42 + watch 3; watch 3 全被裁决段救回(verdict z 3.24~6.83, 45/45 符号一致)
#  二值判定口径下这 3 次会被处决 → 三级判定净挽回 3; 保守计数错杀率 0.0667 仅在"把 watch 记死"口径下成立)

s = slide()
header(s, "3.4", "创新四：第五层封存段的「公信力仪表盘」", "封存段不可重跑 → 阈值校准、错杀举证、失效归因三问全部工程化")
bullets(s, Inches(0.7), Inches(2.0), Inches(6.2), Inches(4.6), [
    ("理论判定力边界(F4)", "闭式回答「0.005 地板是否盲调」：封存段 660 日×5日持有→132 个IC观测，MDE=2σ/√n≈0.017>0.005——实际门槛由显著性闸决定，地板不 binding；IC 整体萎缩时公式直接给出需多长封存段，不偷看数据"),
    ("三级判定+观察名单(F2)", "pass/fail 之外新增 watch：IC 方向对但证据不足 → 不发布不入库，进哈希链封存的观察名单，等全新数据一次性终裁——边缘因子不再被二值处决"),
    ("市场结构差异标签(F3)", "拒绝报告强制附训练/封存段波动率·涨跌停占比·成交额对比；差异>40% 标「制度切换不适用」而非过拟合——预注册阈值，标签≠自动复活"),
    ("影子封存段重放(F1)", "≤2021 训练 → 2022-01~2023-09 扮演封存段 → 2023-10+ 从未触碰的数据做裁决：5,381 候选全量重放完成——影子第五层裁决 45 次，严格错杀 0 / 漏放 0（裁决段 z 3.24~6.83、45/45 符号一致）；watch 触发 3 次且全部被裁决段救回——三级判定的净挽回被实测"),
])
rect(s, Inches(7.2), Inches(2.0), Inches(5.4), Inches(4.5), RGBColor(0xF7, 0xFA, 0xFD))
text(s, Inches(7.5), Inches(2.2), Inches(4.9), Inches(4.1), [
    ("三问三答（对评委）", 13, BLUE, True),
    ("Q 阈值怎么定的？", 11.5, NAVY, True),
    ("A 不是教条：MDE 功效曲线入证书，机器可算", 11, GRAY, False),
    ("Q 错杀了多少真因子？", 11.5, NAVY, True),
    ("A 影子重放经验先验：45 次裁决严格错杀 0/漏放 0（下界估计，口径已披露）；若用二值判定会错杀 3——watch 机制净挽回 3", 11, GRAY, False),
    ("Q 拒绝会不会是冤枉？", 11.5, NAVY, True),
    ("A watch 给生路 + 结构差异标签给归因，复活走新数据", 11, GRAY, False),
    ("", 8, GRAY, False),
    ("工件：holdout.py / shadow_replay_summary.json", 10, BLUE, False),
])
footer(s)

# ============ §5 ============
# S19 5.1 定位客群
s = slide()
header(s, "5.1", "谁愿意为 CertAlpha 付钱？", "三个客户 · 一句定位：我们卖的不是 AI 因子生成器，而是 Factor Research Governance（因子研究可信层）")
cards = [
    ("① 量化私募 / 自营团队", "需求：提高研究效率、减少数据挖掘错误、保留研究审计记录",
     "付费理由：因子过拟合是最大亏损源，且没有试验台账就无法归因亏损"),
    ("② 券商 / 资管研究团队", "需求：研究过程标准化、结果可复核、团队知识沉淀",
     "付费理由：合规要求可审计流程；研究员离职 = 流程与负结果一起失传"),
    ("③ AI 量化平台 / 因子平台", "需求：给 AI 生成的因子加一层「可信度」",
     "付费理由：AI 因子泛滥之后，平台需要质量分层才能留住资金方"),
]
for i, (t, d, pay) in enumerate(cards):
    x = Inches(0.7 + i * 4.15)
    rect(s, x, Inches(2.05), Inches(3.85), Inches(3.0), RGBColor(0xF7, 0xFA, 0xFD))
    rect(s, x, Inches(2.05), Inches(3.85), Inches(0.09), BLUE)
    text(s, x + Inches(0.25), Inches(2.35), Inches(3.4), Inches(2.6),
         [(t, 14.5, NAVY, True), (d, 11.5, GRAY, False), (pay, 11.5, BLUE, False)])
text(s, Inches(0.7), Inches(5.25), Inches(12.0), Inches(0.4),
     [("定价与进入路径：① 证书 API（因子提交→验证→签发，按证书数计费，对标研报单篇成本）　② 私有化部署（台账+验证器进内网，年费制）　③ 赛事验证 + 核心组件开源建立标准话语权", 11.5, GRAY, False)])
callout(s, Inches(0.7), Inches(5.85), Inches(12.0), Inches(1.05),
        "为什么这个定位更抗复制", "「又一个 AI 因子挖掘工具」会被更大的模型/平台碾压；"
        "「可信研究基础设施」反而是所有生成器（含竞品）的下游——它们生成得越多，越需要我们来判定哪些不是运气。", NAVY)
footer(s)

# S20b 5.2 从信号到实盘
s = slide()
header(s, "5.2", "我们卖什么：失效归因台账，不承诺收益", "一句话：不承诺帮客户赚钱，只承诺让客户「死」得明明白白")
cards = [
    ("时间节约（实测）", "4,460 个因子人工审要几周，系统 354 秒",
     "① 假设→编译→预筛全自动，人工只看终审短名单；② 全链工件化，接手别人研究从「读代码猜意图」变成「读证书看读数」；"
     "③ 回归 829 项自动跑，改一行代码的验证成本≈0。", GREEN),
    ("合规审计（刚需）", "证书可第三方复算，台账 append-only",
     "① 每个因子带指纹证书，监管/出资方/尽调方 30 秒定位工件；② 拒绝与失败同等入账，没有「只报喜」的研究记录；"
     "③ 封存段全局登记——「做过什么尝试」本身可审计。", BLUE),
    ("失效归因（差异点）", "中小私募最大亏损不是策略失效，是不知道为什么失效",
     "① 五层拒绝原因分域落账：结构/交易性/统计/多重检验/OOS，逐条可回读；"
     "② 策略「死」的时候，台账直接告诉你死在第几层、什么原因、哪天开始失效；"
     "③ 新协议复审已实锤：连我们自己签发的结论都能被公开推翻并归因。", RED),
]
for i, (t, k, b, c) in enumerate(cards):
    x = Inches(0.55 + i * 4.35)
    rect(s, x, Inches(2.05), Inches(4.1), Inches(3.4), RGBColor(0xF7, 0xFA, 0xFD))
    rect(s, x, Inches(2.05), Inches(4.1), Inches(0.09), c)
    text(s, x + Inches(0.22), Inches(2.3), Inches(3.7), Inches(3.0),
         [(t, 14, NAVY, True), (k, 11.5, c, True), (b, 10.5, GRAY, False)])
callout(s, Inches(0.55), Inches(5.7), Inches(12.5), Inches(1.1),
        "刻意不卖的东西",
        "我们不卖「能赚钱的因子」——新协议终审刚把自己唯一的入池因子否决了（§2.4 自我纠错②），我们比谁都清楚回测与实盘的距离。"
        "换手高、容量千万级、对冲成本未建模等实盘限制清单完整保留在附录与缺陷页（§6），正文不回避也不粉饰。", RED)
footer(s)

# S20c 5.3 两阶段 KPI
s = slide()
header(s, "5.3", "两阶段 KPI：为什么现在只有 1 个因子", "主动定义指标，不留给评委误读空间")
text(s, Inches(0.7), Inches(2.0), Inches(12.0), Inches(0.5), [
    ("直面提问：「跑了这么久只找到 1 个？」——对，这就是第一阶段的设计目标。现在要证明的不是「多」，是「可信」。", 13.5, NAVY, True)])
cards = [
    ("第一阶段（已完成）：验证纪律闭环", "KPI = 拒绝错误发现的能力，不是因子数量。",
     "实测答卷：5,570 候选仅 1 个全链通过；A1 表面全绿被拒；AI 生成 4 因子死于封存段；"
     "验证器抓出主管线自身 bug。每一条「拒绝」都是这个阶段的产出物。", RED),
    ("第二阶段（进行中）：吞吐量提升", "KPI = 纪律不下降的前提下提高有效因子吞吐量。",
     "路径：新数据族深挖（预期差/另类数据）、复合策略扩池、降频改造解成本约束。"
     "验收口径不变：每个新入池因子仍需全链证书+一次性封存终审。", BLUE),
]
for i, (t, k, b, c) in enumerate(cards):
    x = Inches(0.7 + i * 6.15)
    rect(s, x, Inches(2.7), Inches(5.9), Inches(3.1), RGBColor(0xF7, 0xFA, 0xFD))
    rect(s, x, Inches(2.7), Inches(5.9), Inches(0.09), c)
    text(s, x + Inches(0.25), Inches(2.98), Inches(5.4), Inches(2.75),
         [(t, 14, NAVY, True), (k, 12.5, c, True), (b, 11.5, GRAY, False)])
callout(s, Inches(0.7), Inches(6.05), Inches(12.0), Inches(0.85),
        "指标逻辑", "「少而真」是可审计系统的必然形态：分母越大、闸门越严，幸存越少——这恰是可信度的来源。"
        "吞吐量可以在不放松纪律的前提下提高（更多独立数据族 → 更多真信号），但放松过的纪律换回来的数量一文不值。", NAVY)
footer(s)

# ============ §6 ============
# S20 6.1 数据层缺陷
s = slide()
header(s, "6.1", "缺陷与不足（一）：数据层", "主动披露——每一条都有工件可查证")
bullets(s, Inches(0.7), Inches(2.0), Inches(12.0), Inches(4.8), [
    ("RAG 文章库自建", "166 篇 PDF 原件（arXiv/期刊/研报混合爬取），覆盖面受抓取偏好影响，非权威索引；深度架构类论文提取 0 个可编译因子（已如实记录），知识库对「假设质量」的贡献未经消融实验证明"),
    ("PIT 不完美", "财务摘要无公告日期列→只能保守滞后（年报+4月/季报+2月），存在重述污染风险；分析师预期存在研报修订污染；两者均如实入证书而非静默处理"),
    ("幸存者偏差", "成分快照回测天然缺退市输家；原「430 只长历史子集」的小市值/次新股欠采样已修复（2026-09-06 重建 1000票×2253日全区间面板，晚上市股纳入，gap_rate 质检误杀 719 只同步根修），但当前成分仍是快照——退市股缺失未解决，需含退市股面板"),
    ("单一 universe", "以中证1000 为主，HS300 上价值族全拒；跨市场/跨风格泛化未验证"),
])
footer(s)

# S21 6.2 系统层缺陷
s = slide()
header(s, "6.2", "缺陷与不足（二）：系统层", None)
bullets(s, Inches(0.7), Inches(2.0), Inches(12.0), Inches(4.8), [
    ("实盘可行性未证", "入池因子换手 47.13 次/年，未扣成本前通过确认；成本敏感性闸门在路线图上，尚未落地——「回测入池」≠「可交易」"),
    ("protocol hash 漂移未根治", "动态 holdout 切点会改变协议域，V9 的 campaign 域回退是补丁不是根治；跨协议 DSR 可比性有已知裂缝"),
    ("封存机制是短板", "冻结集覆盖率 1/9,932（0.9999 集外）——当前封存是「一次性短名单」而非滚动机制，每个新 campaign 需新开 holdout 段，新段封存性随研究推进递减"),
    ("1 个通过 = 阶段设计", "第一阶段的 KPI 不是因子数量，而是「拒绝错误发现的能力」——5,570→1 恰好证明闸门真实工作。第二阶段 KPI：在纪律不下降的前提下提高有效因子吞吐量（新数据族深挖在路线图上）。吞吐量是待证问题，不是已定缺陷，两阶段指标分列于 §5.3"),
    ("初筛保守带", "premium 复测值（0.0031）与早期记录（0.017）存在口径差异待溯源——材料统一采用可复测值"),
])
footer(s)

# S21b 6.3 三个 bug 的故事：漏洞盘点 = 工程审计能力的证据
s = slide()
header(s, "6.3", "我们挖出的最有价值的「bug」，有三个", "每个都按 Bug → Why → Fix → Guard 走完闭环——缺陷清单因此是壁垒，不是负债")
bugs = [
    ("① gap_rate 误杀 719 只股票", RED,
     [("Bug", "数据质检按「全面板日历」算缺失率，1000 只票里 719 只晚上市股票被当成缺数据剔除"),
      ("Why", "一只 2022 年上市的股票，2017~2022 对它不是缺失、是不存在——日历口径错了"),
      ("Fix", "gap_rate 改按股票自身上市区间计算；重建面板后 1000/1000 通过质检"),
      ("Guard", "重跑器加规模守卫：装载 <900 只直接拒绝开跑，已在重建期间实战拦截 3 次")]),
    ("② Sharpe 2.73 → 1.23", BLUE,
     [("Bug", "主管线对 5 日非重叠收益硬编码 √244 年化，Sharpe 虚高 2.2 倍"),
      ("Why", "年化因子按错误频率套用——所有统计口径仍绿，没人盯着净值数字"),
      ("Fix", "验证器重算净值序列抓出，改按实际观测频率（ppy=期数/年）年化并复跑"),
      ("Guard", "验证器为独立工件（不依赖主管线代码）；旧证书 FAIL 留痕，修复过程入新证书")]),
    ("③ 前视泄漏：4,460 候选虚过闸", NAVY,
     [("Bug", "挖掘口径在全样本上算 RankIC，候选筛选「看过」了封存段汇总统计"),
      ("Why", "泄漏不在代码里，在数据边界里——肉眼审计覆盖不到这种口径级泄漏"),
      ("Fix", "A3 无泄漏重建：train-only 硬截断后同批候选快速过闸 219→31（-86%）"),
      ("Guard", "MINING_END 截断接进预筛/评估路径并每次落 mining_truncated_at 读数，物理不可见")]),
]
for i, (t, c, rows) in enumerate(bugs):
    x = Inches(0.55 + i * 4.15)
    text(s, x, Inches(1.95), Inches(3.9), Inches(0.35), [(t, 13, c, True)])
    y = Inches(2.42)
    for k, v in rows:
        rect(s, x, y, Inches(0.07), Inches(1.0), c)
        text(s, x + Inches(0.18), y, Inches(0.62), Inches(0.35), [(k, 10.5, c, True)])
        text(s, x + Inches(0.85), y, Inches(3.05), Inches(1.0), [(v, 10, GRAY, False)])
        y += Inches(1.06)
callout(s, Inches(0.55), Inches(6.62), Inches(12.3), Inches(0.55),
        "讲给评委", "我们不是只展示漂亮结果的系统——三个 bug 的发现、根因、修复、防再犯全程工件留痕，这才叫做过工程审计。", NAVY)
footer(s)

# ============ 已证明 / 尚未证明 ============
# S21c 边界声明页
s = slide()
header(s, "7.0", "我们已经证明 / 尚未证明", "与其被评委问出来，不如自己先画清边界")
half = Inches(6.0)
rect(s, Inches(0.7), Inches(2.0), half - Inches(0.15), Inches(0.42), RGBColor(0xE8, 0xF5, 0xE9))
rect(s, Inches(6.85), Inches(2.0), half - Inches(0.15), Inches(0.42), RGBColor(0xFD, 0xEB, 0xEE))
text(s, Inches(0.85), Inches(2.04), Inches(5.5), Inches(0.35), [("✓ 已经证明（有工件）", 13.5, RGBColor(0x1B, 0x5E, 0x20), True)])
text(s, Inches(7.0), Inches(2.04), Inches(5.5), Inches(0.35), [("✗ 尚未证明（如实挂着）", 13.5, RGBColor(0xB7, 0x1C, 0x1C), True)])
proved = [
    "AI 能提出可检验的经济假设（LLM+RAG，5,570 假设留痕）",
    "前视/口径泄漏可以被系统性发现并量化（A3：-86%）",
    "试验历史完整入账，DSR 有真实分母（台账 20,342 事件）",
    "独立验证器能抓出主管线自身的 bug（2.73→1.23）",
    "一次性封存终审制度可运行（seal 三哈希 + 消耗登记）",
    "排序信号在跨池/含退市口径下真实存在（RankIC 四方稳定）",
]
unproved = [
    "实盘长期赚钱（换手 47 倍 × 冲击成本=账面年化转负，已量化）",
    "因子吞吐量可规模化（当前入池 1 个，是阶段设计而非终点）",
    "跨市场/跨风格泛化（单一 universe 中证1000，未验证）",
    "容量与冲击成本的精确边界（k=0.5 未对 A 股校准）",
    "客户愿意为证书付多少钱（未做过任何付费访谈）",
    "长期 live trading 记录（纸面验证 ≠ 实盘）",
]
text(s, Inches(0.85), Inches(2.62), Inches(5.6), Inches(3.9),
     [(("• " + x), 11.5, GRAY, False) for x in proved])
text(s, Inches(7.0), Inches(2.62), Inches(5.6), Inches(3.9),
     [(("• " + x), 11.5, GRAY, False) for x in unproved])
callout(s, Inches(0.7), Inches(6.35), Inches(12.0), Inches(0.75),
        "一句话", "这是一个已完成 Phase 1（纪律闭环）、正在进入 Phase 2（吞吐与实盘验证）的科研/产品系统——左列是 Phase 1 的交付，右列是 Phase 2 的验收标准。", NAVY)
footer(s)

# ============ 结论 ============
# S22 结论
s = slide()
header(s, "7", "结论", None)
text(s, Inches(0.7), Inches(2.1), Inches(12.0), Inches(3.2), [
    ("CertAlpha 证明了四件事", 16, NAVY, True),
    ("1  AI 可以提出有经济机制的因子假设，且假设质量可被闸门体系度量（5,570 候选的完整分布留痕）", 13, GRAY, False),
    ("2  纪律可以工程化：五层闸门 + 台账 + 证书 + 独立验证器，让「可信」从口头承诺变成可回读工件", 13, GRAY, False),
    ("3  双向证据成立：系统否决过表面全绿的因子（DSR=0），也放行了经得起封存终审的因子（5/5 PASS）", 13, GRAY, False),
    ("4  自我纠错成立：独立验证器抓出主管线真实缺陷并如实入证书——审计者接受审计", 13, GRAY, False),
])
callout(s, Inches(0.7), Inches(5.5), Inches(12.0), Inches(1.2),
        "复现承诺", "冻结数据快照随包分发；四层复现预算：30 秒（证书+验证器演示）→ 3 分钟（单因子全链）→ 15 分钟（千因子预筛）→ 35 分钟（全量回归 829 测试）。"
        "所有材料数字可回读 certalpha_runs/ 工件。", BLUE)
footer(s)

# S23 参考文献
s = slide()
header(s, "REF", "参考文献", None)
refs = [
    "Harvey, C. R., Liu, Y., & Zhu, H. (2016). ...and the Cross-Section of Expected Returns. Review of Financial Studies, 29(1), 5–68.",
    "Bailey, D. H., & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality. Journal of Portfolio Management, 40(5), 94–107.",
    "Grinold, R. C., & Kahn, R. E. (2000). Active Portfolio Management (2nd ed.). McGraw-Hill.",
    "Romano, Y., Sesia, S., & Candès, E. (2020). Classification with Valid and Adaptive Coverage. NeurIPS 2020.",
    "Kim, A. G., Muhn, M., & Nikolaev, V. V. (2024). Financial Statement Analysis with Large Language Models. arXiv:2407.17866.",
    "内部工件：certalpha_runs/（试验台账 20,342 事件、ps_fullverify.jsonl 4,241 条穷举复核、证书 run ws_20260905_152910）。",
]
lines = []
for i, r in enumerate(refs, 1):
    lines.append([(f"[{i}]  ", 11.5, BLUE, True), (r, 11.5, GRAY, False)])
text(s, Inches(0.7), Inches(1.95), Inches(12.0), Inches(4.9), lines)
footer(s)

# S26b 附录C(一) 尖锐问答: 收益与实盘
s = slide()
header(s, "附录 B-1", "尖锐问答（一）：收益与实盘", "每题两栏：系统怎么答（有据）/ 不足（如实）")
table(s, Inches(0.7), Inches(1.9), Inches(12.0), [
    ["追问", "解释（工件可回读）", "不足（如实）"],
    ["47.7% 扣完还剩多少？", "§5.2 逐项扣减表：成本-8.9pp、幸存者-10~12pp → 净 25~30%", "区间是粗估，非逐日净值为基准的重回测"],
    ["holdout IC 已衰减 44%，凭什么 2027 不衰减到 0？", "衰减是信号拥挤的普遍规律，系统不承诺不衰减——半衰期读数+滚动IC监控+台账复验提供「何时失效」的可测口径", "无运行中的失效监控回路，衰减预警在路线图未落地"],
    ["Sharpe 1.23 / 回撤 33%，机构会买单吗？", "定位即答案：卖判定不卖信号，入池因子是验收用例（§5.1）；回撤/收益均如实入证书而非藏起", "未做过「机构愿为证书付多少钱」的任何访谈/付费验证"],
    ["47 倍换手小票策略容量多少？", "§5.2 粗估：调仓额<单票日成交额5% → 千万级上限", "冲击成本未建模，容量是推算非实测"],
    ["T+1 / 涨跌停 / 停牌处理了吗？", "next_open 成交+5日持有已建模；未建模项在 §5.2 清单逐项标 ✗", "涨跌停/停牌约束下真实可成交量未量化——可能高估"],
    ["多空怎么对冲？对冲成本？", "§5.2：融券费率+期指贴水未建模，Top-10 多头口径 1.32 更接近可实施", "对冲后净收益可能显著低于多空账面，未测"],
], fs=9.5, row_h=0.62)
footer(s)

# S26c 附录C(二) 尖锐问答: 商业·统计·数据
s = slide()
header(s, "附录 B-2", "尖锐问答（二）：商业、统计与数据", "同上：解释 / 不足分栏")
table(s, Inches(0.7), Inches(1.9), Inches(12.0), [
    ["追问", "解释（工件可回读）", "不足（如实）"],
    ["客户为什么不自己搭？护城河？", "台账+封存+独立验证器是流程资产；证书可第三方复算（§5.2 callout）", "单人项目，bus factor=1；无任何外部客户试用证据"],
    ["166 篇 RAG + 829 测试，维护成本谁出？", "新字段接入实测 0.5–1 人日；RAG 按需爬取（脚本化）；回归全自动", "长期维护成本无量化预算，开源后靠社区还是收费未验证"],
    ["confirm 层 n=9、DSR 只有 0/1，闸门有区分度吗？", "DSR 是阈值裁决不是打分，二值输出是设计；区分度由两侧证据支撑：否决面 DSR=0 拒表面全绿、放行面 5/5 验证器 PASS；连续分布问题由 0.35% 穷举审计代答", "DSR 连续值在过闸边界附近的分辨率未标定（样本天然少——这正是纪律的代价）"],
    ["RAG 对因子质量的贡献有消融吗？", "无消融——§6.1 已主动披露；当前唯一反馈通道是 Negative Prompt（实测验证后入池）", "「知识库提升假设质量」是未证主张，材料中已降级为背景描述"],
    ["430 票是幸存者子集，ICIR 0.81 全成分上成立吗？", "入池结论恰在更宽的 981 票确认段面板上签发（§2.2 两段披露），部分覆盖此问；挖掘段 IC 证据在窄子集上", "430 vs 981 的 ICIR 敏感性对比未做（旧面板已被 TTL 刷新覆盖，需重建后复算）"],
    ["复权方式？后复权有前视吗？", "数据源为 akshare hfq 后复权（hfq 因子按当前股本计算）——分红再投口径存在已知争议", "复权方式对换手型因子 IC 的影响未量化"],
], fs=9.5, row_h=0.62)
footer(s)
s = slide()
header(s, "附录 C", "成本-衰减交互读数", "cost.py ic_decay_after_cost()，挂 orchestrator ④b")
pic(s, FIGS / "fig8_breakeven.png", Inches(0.8), Inches(1.95), w=Inches(6.6))
bullets(s, Inches(7.7), Inches(2.1), Inches(5.0), Inches(4.2), [
    ("实测", "入池复合 ic_decay=0.0000、breakeven=None（20 日内成本未翻转净 IC 符号）"),
    ("解读", "None 是诚实答案：0.03 量级单因子 IC 在任何持有期都盖不住 18.8bps 往返成本"),
    ("推论", "单因子救不了 → 跨风格复合摊薄是入池前提，与 §2.3 关键转折互证"),
])
footer(s)

# S26 致谢/联系
s = slide()
rect(s, Inches(0), Inches(0), W, H, WHITE)
rect(s, Inches(0), Inches(0), W, Inches(0.12), BLUE)
rect(s, Inches(0), Inches(7.38), W, Inches(0.12), BLUE)
text(s, Inches(1.0), Inches(2.6), Inches(11.3), Inches(2.4), [
    ("谢谢观看", 44, NAVY, True),
    ("每一个数字，都可以回到工件复现。", 18, BLUE, True),
    ("", 10, GRAY, False),
    ("团队名称：摸鱼办主任兼副主任　·　复现包：冻结快照 + 四层复现预算随提交材料分发", 13, GRAY, False),
])
footer(s)

out = Path("submission_assets/CertAlpha_路演_v3.pptx")
prs.save(out)
print("saved", out, len(prs.slides.__iter__.__self__._sldIdLst), "slides")
