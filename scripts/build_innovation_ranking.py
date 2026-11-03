# -*- coding: utf-8 -*-
"""CertAlpha 创新点效果排序 — 独立 Word 文档生成器.

排序判据（写入文档，公开可辩）:
  ① 直接改变候选命运的判定覆盖面（多少判定由它执行）
  ② 单次否决/放行的证据强度（实测读数幅度）
  ③ 对核心主张「可信可审计」的支撑度（移除后主张退化多少）
数字全部对回工件（表单 v3 / PPT v3 / 手册 v4 同口径, 2026-09-09）。
"""
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

NAVY = RGBColor(0x17, 0x36, 0x5D)
BRIGHT = RGBColor(0x00, 0xB0, 0xF0)
H2BLUE = RGBColor(0x1F, 0x4E, 0x78)
GRAY = RGBColor(0x5A, 0x6B, 0x7B)
RED = RGBColor(0xC0, 0x50, 0x4D)
ORANGE = RGBColor(0xE3, 0x6C, 0x0A)
GREEN = RGBColor(0x1B, 0x5E, 0x20)
FONT = "Microsoft YaHei"

doc = Document()
for sec in doc.sections:
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.4)
    sec.top_margin, sec.bottom_margin = Cm(2.4), Cm(2.2)

st = doc.styles["Normal"]
st.font.name = FONT
st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
st.paragraph_format.line_spacing = 1.4
st.paragraph_format.space_after = Pt(4)


def _run(p, txt, size=11, color=NAVY, bold=False, italic=False):
    r = p.add_run(txt)
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.color.rgb = color
    r.bold = bold
    r.italic = italic
    r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    return r


def para(txt="", size=11, color=NAVY, bold=False, indent=None, hang=None, space_before=None):
    p = doc.add_paragraph()
    if indent is not None:
        p.paragraph_format.left_indent = Cm(indent)
    if hang is not None:
        p.paragraph_format.first_line_indent = Cm(-hang)
    if space_before is not None:
        p.paragraph_format.space_before = Pt(space_before)
    if txt:
        _run(p, txt, size, color, bold)
    return p


def rich(runs, indent=None, hang=None, space_before=None):
    p = doc.add_paragraph()
    if indent is not None:
        p.paragraph_format.left_indent = Cm(indent)
    if hang is not None:
        p.paragraph_format.first_line_indent = Cm(-hang)
    if space_before is not None:
        p.paragraph_format.space_before = Pt(space_before)
    for (t, sz, c, b) in runs:
        _run(p, t, sz, c, b)
    return p


def h1(num, title):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(8)
    _run(p, num + "  ", 16, BRIGHT, True)
    _run(p, title, 16, NAVY, True)
    p.style = doc.styles["Heading 1"]
    for r in p.runs:
        r.font.name = FONT
        r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    return p


def h2(title):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(5)
    _run(p, title, 13, H2BLUE, True)
    return p


def item(n, head, body="", color=NAVY):
    rich([(f"{n}  ", 11, color, True), (head, 11, color, True),
          (("　" + body) if body else "", 11, NAVY, False)],
         indent=0.85, hang=0.85)


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:fill"), hexcolor)
    tcPr.append(sh)


def table(headers, rows, widths=None, header_fill="17365D", first_col_fill="D9EAF7"):
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for j, htxt in enumerate(headers):
        c = t.rows[0].cells[j]
        c.text = ""
        p = c.paragraphs[0]
        _run(p, htxt, 10, RGBColor(0xFF, 0xFF, 0xFF), True)
        shade(c, header_fill)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.rows[i + 1].cells[j]
            c.text = ""
            p = c.paragraphs[0]
            _run(p, str(val), 9.5, NAVY, j == 0)
            if j == 0 and first_col_fill:
                shade(c, first_col_fill)
    if widths:
        for j, w in enumerate(widths):
            for row in t.rows:
                row.cells[j].width = Cm(w)
    para("", size=6)
    return t


def callout(kind, title, body):
    color, fill = {"key": (ORANGE, "FDF3E7"), "risk": (RED, "FBEDEC"),
                   "note": (GRAY, "F2F4F7")}[kind]
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    c = t.rows[0].cells[0]
    c.text = ""
    p = c.paragraphs[0]
    _run(p, title + "　", 10.5, color, True)
    _run(p, body, 10.5, NAVY, False)
    tcPr = c._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:fill"), fill)
    tcPr.append(sh)
    borders = OxmlElement("w:tcBorders")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "24")
    left.set(qn("w:color"), f"{color}")
    borders.append(left)
    tcPr.append(borders)
    para("", size=6)


# ═══════════════ 封面区 ═══════════════
para("CertAlpha · AI 驱动纪律化因子挖掘智能体", 11, GRAY)
para("创新点效果排序", 26, BRIGHT, True, space_before=6)
para("按「对研究结论的实际改变量」从大到小 · 七项创新点逐项给出实测证据", 13, NAVY, True)
para("2026-09-09 · 数字逐项对回工件（提交表单 v3 / 路演 PPT v3 / 备战手册 v4 同口径）", 10, GRAY)

# ═══════════════ 00 排序判据 ═══════════════
h1("00", "排序判据：什么叫「效果大」")
para("本排序不评「实现难度」或「新颖性」，只回答一个问题：把该创新点从系统里移除，"
     "研究结论会退化多少。判据三条，全部可由实测读数检验：")
item("①", "判定覆盖面", "多少候选的命运由它直接裁决——覆盖面越大，移除后结论改变越多。")
item("②", "证据强度", "它产出的单条读数幅度（否决了多强的对手、量化了多大的虚增）。")
item("③", "主张支撑度", "移除后，「可信可审计」这一核心主张退化到什么程度。")
callout("note", "前提", "七项创新点均为必要机制，本排序不否认任何一项的价值；"
        "它回答的是「若向评委按影响力排序讲、或资源受限时分阶段落地，谁先谁后」。")

# ═══════════════ 01 总排序表 ═══════════════
h1("01", "总排序（效果从大到小）")
table(["排序", "创新点（原编号）", "一句话效果", "关键实测锚点"],
      [["1", "DSR 实测横截面 + 试验台账（创新点 3）",
        "全部候选的命运裁决者：运气冠军的直接否决人",
        "A1 表面全绿被 DSR=0（分母 8,928 实测）"],
       ["2", "一次性封存终审（创新点 1）",
        "样本外纪律的最终执行者：敢杀自己的旗舰结论",
        "AI 4 因子全死于封存段；入池因子新协议终审 DSR=0"],
       ["3", "受限生成链 + 独立验证器（创新点 6）",
        "让「作弊」结构上不可表达，证书第三方可复核",
        "4,460 候选 354 秒全编译；Sharpe 2.73→1.23 被抓"],
       ["4", "PIT 纪律 + 跨风格复合（创新点 4）",
        "放行面证据的来源：独立风格维度由此而来",
        "|ρ|<0.1；幸存者虚增 12.5pp / 冲击 11.2pp 被量化"],
       ["5", "Gate Audit 横向审计（创新点 7）",
        "闸门自身的自证层：回答「谁审计审计者」",
        "重放 5,381 条错杀 0；两口径过闸集 219 vs 31 分离"],
       ["6", "初筛穷举自校准（创新点 2）",
        "把「不滥杀」变成定量读数",
        "4,241 被拒穷举复核，假阴性 0.35% 全在擦线带"],
       ["7", "失败入档 + 统计回注（创新点 5）",
        "预防性机制：切断假设层选择偏差的反馈回路",
        "20,283 事件 append-only（含 propose_fail 21 条）"]],
      widths=[1.1, 4.3, 5.0, 5.6])

# ═══════════════ 02 逐项展开 ═══════════════
h1("02", "逐项展开：效果证据与移除后果")


def block(rank, no, title, eff, evid, removed):
    h2(f"第 {rank} 位 · 创新点 {no}：{title}")
    rich([("效果量　", 11, ORANGE, True), (eff, 11, NAVY, False)], indent=0.3)
    rich([("实测证据　", 11, BRIGHT, True), (evid, 11, NAVY, False)], indent=0.3)
    rich([("若移除　　", 11, RED, True), (removed, 11, NAVY, False)], indent=0.3)


block(1, 3, "DSR 实测横截面 + trial_ledger 试验台账",
      "判定覆盖面最大——所有走到昂贵全检的候选都由它裁决，且它是「运气」的数学否决人。",
      "A1 复合因子常规指标全达标（IC 0.041 / ICIR 0.376 / walk-forward 1.55），仍被以台账真实试验数为分母的 "
      "DSR=0 否决（闸门运行时实测分母 8,928）；4,460 候选快速过闸 219 个，其中绝大多数在多重检验层被拦截。",
      "多重检验修正退化为论文常数或拍脑袋阈值，A1 类「表面全绿的运气冠军」将全部入池——"
      "「5,570 候选仅 1 个通过全链」的筛选强度主张失去主闸支撑。")

block(2, 1, "一次性封存 holdout 终审",
      "证据强度最高——它产出的是终审级读数，且公开执行过对自家旗舰结论的否决。",
      "真实 DeepSeek 闭环中 AI 独立「发现」的 4 个因子全部通过训练段、全部未通过封存终审；"
      "唯一入池因子在 2026-09-08 新协议（时间轴硬截断 + 真 PIT 池）一次性终审被拒（DSR=0、PBO=0.517、"
      "平台年化 −12.07%）——旧证书标注失效留痕，不删除。",
      "样本外纪律消失，「每因子只考一次」的 p-hacking 防线不存在，入池退化为样本内最优；"
      "「闸门敢否决自己」这一最强差异化证据随之消失。")

block(3, 6, "受限生成链 + 沙箱安全 + 证书独立可验证",
      "覆盖面与支撑度并重——生成侧 4,460 候选全部经它编译，验证侧所有证书经它可复核。",
      "21 算子白名单使「公式执行图中的时间穿越」在结构上不可表达；4,460 候选 354 秒完成编译与评估；"
      "31 种逃逸载荷全拦截；独立验证器不 import 主管线代码，曾从证书工件抓出主管线自身 Sharpe 年化口径错误"
      "（2.73→1.23），修正后旧证书 FAIL 留痕、新证书 5/5 PASS。",
      "LLM 自由代码的语法/依赖/语义漂移不可控；证书仅是内部自洽，无第三方复核路径，"
      "「可审计」主张从外部可验证降级为内部声明。")

block(4, 4, "PIT 数据接入纪律 + 跨风格复合",
      "放行面证据的唯一来源——双向证据中的「放行侧」由它建立。",
      "跨风格复合因子与旧池 RankIC 序列相关 |ρ|<0.1（真独立风格维度）；同一机制量出幸存者虚增 12.5pp/年、"
      "冲击成本虚增 11.2pp/年（排名与旧口径反转）——数据纪律本身产出了两笔量化边界。",
      "只剩否决面、没有放行面，「闸门不是只会拒」无从证明；入池因子的独立维度主张与 12.5pp/11.2pp "
      "两条边界量化同时消失。")

block(5, 7, "Gate Audit——审计闸门本身的横向机制",
      "支撑度型创新：不直接裁决候选，但决定全部闸门读数能否被信任。",
      "四问全部有实测：①阈值入 protocol_hash，三次口径变更重跑后读数都变差（若闸门被调参，数字应越修越好看）；"
      "②影子重放 5,381 条历史拒绝，严格错杀 0、漏放 0；③A3 两口径过闸集显著分离（219 vs 31），证明各闸拦截不同维度；"
      "④自由度含 propose_fail 21 条完整入账，N 为诚实下界。",
      "系统仍能筛选，但「闸门没被调参」「没有系统性误杀」只能口头承诺；"
      "「AI 因子筛选器 → 可审计验证系统」的定位升级不成立。")

block(6, 2, "初筛准确率穷举自校准",
      "单点读数清晰但覆盖一层——量化的是初筛一道闸对官方口径的近似误差。",
      "对 4,241 个被初筛拒绝的因子做官方口径穷举复核，翻案率 0.35%（15 个），且全部集中在快速口径擦线带"
      "（|ICIR| 0.26–0.30），未见远离阈值带的系统性误杀；「错杀」被拆解为测量误差与制度性拒绝两层。",
      "「闸门不滥杀」失去定量证明（只能以放行侧漏斗间接推断）；"
      "擦线带自动复核队列与初筛保守带校准失去依据。")

block(7, 5, "失败同等入档 + 统计摘要回注",
      "预防性机制——当前不产出新读数，防的是长期结论的隐性污染。",
      "每次试验 append-only 入账（20,283 事件 = 10,343 次试验 + 9,919 条 ICIR 观测；含编译失败 propose_fail 21 条），"
      "使 DSR 分母 N 为诚实下界；淘汰史仅以带时间窗的统计摘要回注生成端，"
      "阻断「LLM 从失败史推断近期何种形态能过闸」的假设层选择偏差。",
      "短期所有读数不变；但反馈回路污染一旦发生无法检测，"
      "长期运行下假设质量与闸门读数同步失真——这是七项中唯一「移除后当时看不出、之后才付代价」的机制。")

# ═══════════════ 03 口径与工件 ═══════════════
h1("03", "数字口径与工件对照")
para("本文件全部数字与提交表单 v3 / 路演 PPT v3（51 页）/ 备战手册 v4 同口径，关键读数来源：")
table(["读数", "值", "来源工件"],
      [["A1 否决分母", "8,928（闸门运行时实测）", "trial_ledger + 评委例③（图17 CSV）"],
       ["A3 泄漏代价", "快速 219→31（-86%）/ 官方 15→7（-53%）", "A3 无泄漏重建工件"],
       ["终审否决", "DSR=0 / PBO=0.517 / 平台年化 −12.07%", "timeline_2015 四方对账 + confirm_C"],
       ["Sharpe 修正", "2.73→1.23", "verify_cert 复跑 ws_20260905_152910_1a0022"],
       ["独立维度", "|ρ|<0.1", "价值族 × 价量池相关性矩阵"],
       ["边界虚增", "幸存者 12.5pp / 冲击 11.2pp（新口径）", "四方对账_timeline2015.json"],
       ["影子重放", "5,381 条 / 错杀 0", "shadow_replay_summary"],
       ["初筛假阴性", "0.35%（15/4,241）", "ps_fullverify.jsonl"],
       ["台账总量", "20,283 = 10,343 + 9,919（封包快照口径）", "trial_events.jsonl 冻结快照"]],
      widths=[3.2, 6.0, 6.8])
callout("risk", "口径声明", "台账为活账：封包快照后并行写入会使总数继续增长；"
        "本文档引用封包时点快照（与 PPT/手册/表单一致）。任何数字被抽查，"
        "按上表「来源工件」列可在 30 秒内回读。")

doc.save(r"submission_assets/CertAlpha_创新点效果排序.docx")
print("saved submission_assets/CertAlpha_创新点效果排序.docx")
