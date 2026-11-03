# -*- coding: utf-8 -*-
"""路演 PPT v2: 叙事升级"零幸存"→"双向证据+首因子入池".

改动: slide4 实证数字刷新 / 新增 R24 里程碑页(图1) / slide11 重写为双向证据 /
     slide12 收尾数字刷新。另存新文件, 不覆盖原件。
"""
import copy
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor

SRC = "../submission_assets/CertAlpha_路演.pptx"
DST = "../submission_assets/CertAlpha_路演_v2.pptx"
FIG = "certalpha_runs/figure1.png"

prs = Presentation(SRC)
C_DARK = RGBColor(0x17, 0x36, 0x5D)
C_BLUE = RGBColor(0x1F, 0x4E, 0x79)
C_RED = RGBColor(0xC0, 0x39, 0x2B)

def set_body(slide, idx, lines):
    sh = slide.shapes[idx]
    tf = sh.text_frame
    tf.clear()
    for i, (txt, bold, color, size) in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run = para.add_run()
        run.text = txt
        run.font.bold = bold
        run.font.size = Pt(size)
        if color is not None:
            run.font.color.rgb = color

# ── slide 4: 核心实证刷新 ──
s4 = prs.slides[4]
set_body(s4, 1, [
    ("工作台台账 200+ 次真实运行，trial_ledger 8904 次试验全部留痕", False, None, 14),
    ("真实 DeepSeek 20 轮闭环：4/20 过训练段预筛，全部死于封存终审", False, None, 14),
    ("千因子挖掘 4460 候选：219 快速过闸 → confirm 0 入池；train-only 无泄漏重建后快速过闸 219→31（-86%）", False, None, 14),
    ("A1 复合因子表面全绿（IC/ICIR/wf 全过）→ DSR 用 11085 条实测 ICIR 横截面修正后 = 0，正确否决", False, None, 14),
    ("SLP 因子被 PBO=0.707 首秀毙掉 — 知识库锚点最厚的因子也过不了闸门", False, None, 14),
])

# ── 新增 R24 里程碑页(插在 slide4 后) ──
def duplicate_slide(prs, index):
    src = prs.slides[index]
    layout = src.slide_layout
    dst = prs.slides.add_slide(layout)
    for sh in src.shapes:
        el = sh._element
        dst.shapes._spTree.append(copy.deepcopy(el))
    return dst

blank = prs.slides[2].slide_layout  # 借用内容页版式
snew = prs.slides.add_slide(blank)
# 清掉版式自带占位符
for sh in list(snew.shapes):
    sh._element.getparent().remove(sh._element)
# 标题
tb = snew.shapes.add_textbox(Inches(0.6), Inches(0.25), Inches(12.2), Inches(0.8))
r = tb.text_frame.paragraphs[0].add_run()
r.text = "里程碑：接入 PIT 新数据后，第一个因子通过全链闸门"
r.font.size = Pt(28); r.font.bold = True; r.font.color.rgb = C_DARK
# 图1
pic = snew.shapes.add_picture(FIG, Inches(0.55), Inches(1.15), height=Inches(5.6))
# 右侧要点
tb2 = snew.shapes.add_textbox(Inches(7.6), Inches(1.3), Inches(5.4), Inches(5.4))
tf2 = tb2.text_frame; tf2.word_wrap = True
items = [
    ("跨风格复合入池", True, C_BLUE, 16),
    ("RankIC 0.061 · ICIR 0.81", False, None, 14),
    ("DSR 1.0（实测横截面）· PBO 0.269", False, None, 14),
    ("封存段 IC 0.043 通过 · 多空 Sharpe 1.23(修正口径)", False, None, 14),
    ("", False, None, 8),
    ("闸门自校准：4241 个被拒因子穷举复核", True, C_BLUE, 16),
    ("假阴性率 0.35%，错杀全在擦线带", False, None, 14),
    ("且与已入池信号同源 — 闸门既狠又准", False, None, 14),
    ("", False, None, 8),
    ("路径：数据维度扩展（估值/预期/财务 PIT）", True, C_BLUE, 16),
    ("→ 独立风格维度（|ρ|<0.1）→ 复合过全链", False, None, 14),
]
for i, (txt, bold, color, size) in enumerate(items):
    para = tf2.paragraphs[0] if i == 0 else tf2.add_paragraph()
    run = para.add_run(); run.text = txt
    run.font.size = Pt(size); run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color

# 移到 slide4 之后: add_slide 追加在末尾, 重排 XML
xml_slides = prs.slides._sldIdLst
slides = list(xml_slides)
xml_slides.remove(slides[-1])
xml_slides.insert(5, slides[-1])  # 0-based: 插到第6位(原slide5前)

# ── slide 11(现12): 双向证据重写 ──
s11 = prs.slides[12]
set_body(s11, 0, [("为什么“它说挖到了你敢信”：双向证据", True, C_DARK, 28)])
set_body(s11, 1, [
    ("否决是真的：8904 次试验拒绝 8903 次；对 4241 个被拒因子穷举复核，假阴性率仅 0.35%", False, None, 15),
    ("放行是有条件的：入池因子来自 PIT 新数据维度（与旧池 |ρ|<0.1），封存段从未参与标定，DSR 实测修正后仍 = 1.0", False, None, 15),
    ("失败史可查：每次拒绝都有结构化原因码入档，评委可用自己的数据复跑封存终审 + 假阴性审计", False, None, 15),
    ("类比：仪器先做负对照（不该响的时候不响）再做正对照（该响的时候响）— CertAlpha 两头都交了卷", False, C_RED, 15),
])

# ── slide 12(现13): 收尾数字刷新 ──
s12 = prs.slides[13]
set_body(s12, 1, [
    ("闸门关的时候，它是真的会拒绝；闸门开的时候，它是真的不一样。", False, None, 18),
    ("", False, None, 8),
    ("688/688 测试全过 · 8904 次试验留痕 · 首因子全链入池 · 初筛假阴性率 0.35% 穷举自校准", False, None, 15),
    ("160+ 篇文献知识库 · 全流程一键复现", False, None, 15),
    ("", False, None, 8),
    ("CertAlpha 团队 · 北京大学金融 AI 智能体创新大赛", False, None, 13),
])

prs.save(DST)
print("saved", DST, "slides:", len(prs.slides.__iter__.__self__._sldIdLst))
