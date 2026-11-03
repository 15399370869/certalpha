# -*- coding: utf-8 -*-
"""复赛运行视频 v4 静态卡渲染 — 评审论证片改版(方案A 裁定 2026-10-12)。

产出 submission_assets_v4/03_video/cards/*.png (1920x1080):
  s_problem    01 内容: 三个真实漏洞(试错/过拟合/伪理论)
  s_method     02 内容: 受约束研究链(自研)
  s_boundary   02 架构: 外部模型 vs 自研控制层边界图(15s)
  c01..c06     章节过场卡: 每张回答一个评分问题(评审要求)
  s_evidence   05 结果与边界卡: D2冻结+失败案例+不能宣称(真实工件数字)
  99_end_v2    收束卡: 已实现✓ / 边界△ / 评委入口

用法: cd certalpha && ./.venv/Scripts/python.exe -u scripts/render_v4_cards.py
"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "submission_assets_v4" / "03_video" / "cards"
CARDS.mkdir(parents=True, exist_ok=True)

BASE_CSS = """
body{margin:0;background:#0B1F3A;font-family:'Microsoft YaHei',sans-serif;color:#fff;
display:flex;align-items:center;justify-content:center;height:100vh}
.wrap{max-width:1640px;padding:0 96px}
.kicker{color:#7FB3D5;font-size:30px;letter-spacing:6px;margin-bottom:24px}
h1{font-size:68px;margin:0 0 30px;font-weight:700;line-height:1.25}
.sub{font-size:32px;color:#BBD7EE;line-height:1.7}
.q{font-size:34px;color:#FFE58F;line-height:1.65;margin:6px 0 26px}
.tag{display:inline-block;margin-top:40px;border:2px solid #00B0F0;color:#00B0F0;
padding:10px 26px;font-size:26px;border-radius:6px}
.cols{display:flex;gap:56px;margin-top:34px}
.col{flex:1;background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.14);
border-radius:14px;padding:30px 36px}
.col h3{font-size:32px;margin:0 0 20px;color:#00B0F0}
.col h3.warn{color:#FFB84D}
.col ul{margin:0;padding-left:30px}
.col li{font-size:27px;line-height:1.75;margin-bottom:14px;color:#E8F1FA}
.chainbox{margin-top:30px;background:rgba(0,176,240,0.08);
border-left:6px solid #00B0F0;padding:26px 34px}
.chainbox .step{font-size:30px;line-height:2.0;color:#DCEBF9}
.chainbox .step b{color:#00B0F0;font-weight:700}
.small{font-size:24px;color:#8FB4D9;margin-top:22px}
.arch{display:flex;gap:44px;margin-top:30px}
.arch .panel{flex:1;border-radius:16px;padding:28px 34px}
.arch .ext{background:rgba(255,182,77,0.08);border:2px solid #FFB84D}
.arch .self{background:rgba(0,176,240,0.07);border:2px solid #00B0F0}
.arch h3{font-size:31px;margin:0 0 18px}
.arch .ext h3{color:#FFB84D}
.arch .self h3{color:#00B0F0}
.arch li{font-size:26px;line-height:1.7;margin-bottom:10px;color:#E8F1FA}
.arch .verdict{font-size:25px;color:#9FD1F2;margin-top:8px}
.center{text-align:center}
.center .tag{margin-top:34px}
"""


def page(inner: str) -> str:
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<style>{BASE_CSS}</style></head><body><div class='wrap'>{inner}"
            "</div></body></html>")


CARDS_HTML: dict[str, str] = {
    # ── 章节过场卡: 每张回答一个评分问题(评审要求) ──
    "c01": page(
        "<div class='kicker'>摸鱼大队 · ai挖掘因子 · 复赛运行视频</div>"
        "<h1>01 问题</h1>"
        "<div class='q'>评分问题：为什么因子挖掘会被试错、过拟合与伪理论困住？</div>"
        "<div class='sub'>本章给出三个真实漏洞，以及它们为什么必须靠机制而不是自觉来堵。</div>"
        "<div class='tag'>章节 1 / 6</div>"),
    "c02": page(
        "<div class='kicker'>摸鱼大队 · ai挖掘因子 · 复赛运行视频</div>"
        "<h1>02 方法</h1>"
        "<div class='q'>评分问题：自研约束链如何收紧自由度？外部模型的边界在哪里？</div>"
        "<div class='sub'>本章给出受约束研究链与外部模型／自研控制层的分界。</div>"
        "<div class='tag'>章节 2 / 6</div>"),
    "c03": page(
        "<div class='kicker'>摸鱼大队 · ai挖掘因子 · 复赛运行视频</div>"
        "<h1>03 证据假设</h1>"
        "<div class='q'>评分问题：论文证据如何进入一个可证伪的假设？</div>"
        "<div class='sub'>本章从 RAG 文章库出发，真检索一篇论文，展示来源卡与七步假设。</div>"
        "<div class='tag'>章节 3 / 6</div>"),
    "c04": page(
        "<div class='kicker'>摸鱼大队 · ai挖掘因子 · 复赛运行视频</div>"
        "<h1>04 真实运行</h1>"
        "<div class='q'>评分问题：一个候选如何被检查、被拒绝？拒绝凭什么可信？</div>"
        "<div class='sub'>本章展示单轮一次的真实预筛、拒绝原因与可回查留痕。</div>"
        "<div class='tag'>章节 4 / 6</div>"),
    "c05": page(
        "<div class='kicker'>摸鱼大队 · ai挖掘因子 · 复赛运行视频</div>"
        "<h1>05 验证与边界</h1>"
        "<div class='q'>评分问题：什么已被证据支持？什么没有被证明？</div>"
        "<div class='sub'>本章给出生命周期、同口径结果与不能宣称事项。</div>"
        "<div class='tag'>章节 5 / 6</div>"),
    "c06": page(
        "<div class='kicker'>摸鱼大队 · ai挖掘因子 · 复赛运行视频</div>"
        "<h1>06 可操作性</h1>"
        "<div class='q'>评分问题：评委如何在本地启动并复跑？</div>"
        "<div class='sub'>本章完整实录：install → self_check → start → 本地页面 → 离线预筛。</div>"
        "<div class='tag'>章节 6 / 6</div>"),
    # ── 01 内容卡 ──
    "s_problem": page(
        "<div class='kicker'>01 问题</div><h1>三个真实漏洞</h1>"
        "<div class='cols'>"
        "<div class='col'><h3>① 无闸门的试错</h3><ul>"
        "<li>每次尝试都消耗回测预算</li><li>没有预算闸门时，一天能烧掉上百次真实回测</li>"
        "</ul></div>"
        "<div class='col'><h3>② 同数据反复调参</h3><ul>"
        "<li>挑到的是噪声而非信号</li><li>样本外必然衰减，却在样本内看起来很美</li>"
        "</ul></div>"
        "<div class='col'><h3>③ 伪理论</h3><ul>"
        "<li>用“听起来合理”的故事替代可证伪证据</li><li>失败不留痕，下次还会重犯</li>"
        "</ul></div></div>"
        "<div class='tag'>结论：必须靠机制堵，不能靠自觉</div>"),
    # ── 02 方法卡 ──
    "s_method": page(
        "<div class='kicker'>02 方法</div><h1>一条受约束的研究链</h1>"
        "<div class='chainbox'><div class='step'>"
        "<b>证据契约</b>（七步、来源与等级） → <b>白名单 DSL 编译</b> → "
        "<b>前视与窗口检查</b> → <b>canonical / AST 同构去重</b> → "
        "<b>单轮预筛预算</b> → <b>拒绝原因留痕</b> → <b>人工授权严格确认</b>"
        "</div></div>"
        "<div class='sub' style='margin-top:26px'>大模型只做一件事：生成候选表达式；"
        "每一步判定都由自研闸门执行并写入台账。</div>"
        "<div class='tag'>生成可以快，判定必须可审计</div>"),
    # ── 02 边界架构图(15s) ──
    "s_boundary": page(
        "<div class='kicker'>02 方法 · 边界</div><h1>外部模型 与 自研控制层</h1>"
        "<div class='arch'>"
        "<div class='panel ext'><h3>外部 LLM（mimo-v2.6-flash 等）</h3><ul>"
        "<li>对话与候选表达式文本生成</li><li>检索线索整理、假设草稿撰写</li>"
        "<li>不判定阈值 · 不写台账 · 不做授权</li></ul>"
        "<div class='verdict'>职责：提出候选</div></div>"
        "<div class='panel self'><h3>自研研究控制层</h3><ul>"
        "<li>证据契约与七步模板 · 白名单算子 DSL 编译</li>"
        "<li>前视／窗口检查 · canonical-AST 同构去重</li>"
        "<li>单轮预筛预算 · 拒绝原因与台账留痕</li>"
        "<li>人工授权闸门 · 严格确认与封存</li></ul>"
        "<div class='verdict'>职责：判定与留痕</div></div></div>"
        "<div class='tag'>模型说“算过了”不算数，台账说了算</div>"),
    # ── 05 结果与边界卡 ──
    "s_evidence": page(
        "<div class='kicker'>05 验证与边界 · 同一口径</div><h1>结果与边界</h1>"
        "<div class='cols'>"
        "<div class='col'><h3>已完成（工件可回查）</h3><ul>"
        "<li>D2 冻结教师 catr_RA：RankIC 0.12212 · ICIR 1.1743 · 4 折 OOF · 872 交易日 · 10 组合</li>"
        "<li>台账 247 条：预筛 188 = 拒绝 138 / 通过 28（同一台账口径）</li>"
        "<li>失败案例：|RankIC| = 0.0149 &lt; 0.02 → 拒绝并留痕可回查</li>"
        "</ul></div>"
        "<div class='col'><h3 class='warn'>不能宣称</h3><ul>"
        "<li>智能搜索器优于随机搜索：未证明</li>"
        "<li>AI 提高样本外收益：未发生、不宣称</li>"
        "<li>成本模型为生产级成交仿真：不是</li>"
        "<li>预筛通过 = 正式有效：不成立</li>"
        "<li>D3 解释规则直接产生收益：不成立</li>"
        "</ul></div></div>"
        "<div class='tag'>成功与失败进同一台账，口径一致</div>"),
    # ── 收束卡 ──
    "99_end_v2": page(
        "<div class='center'><div class='kicker'>摸鱼大队 · ai挖掘因子 · 复赛运行视频</div>"
        "<h1>受约束的生成，可回查的证据</h1>"
        "<div class='cols' style='text-align:left'>"
        "<div class='col'><h3>已实现 ✓</h3><ul>"
        "<li>证据契约假设 · DSL／前视／去重／预算闸门</li>"
        "<li>单轮预筛与拒绝留痕 · 人工确认闸门</li>"
        "<li>本地可运行演示包（离线演示模式）</li></ul></div>"
        "<div class='col'><h3 class='warn'>边界 △</h3><ul>"
        "<li>预筛不等于正式有效</li><li>D3 只用于解释，不是独立 Alpha</li>"
        "<li>搜索器优越性尚未被证明</li>"
        "<li>组合效果需同口径成本与可交易约束继续验证</li></ul></div></div>"
        "<div class='sub' style='margin-top:30px'>评委入口：06_本地部署 / start_workspace.cmd "
        "· 05_技术证据 / 00_索引.md</div>"
        "<div class='tag'>来源可追溯 · 过程可约束 · 结论可反证</div></div>"),
}


def main() -> int:
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        ctx = b.new_context(viewport={"width": 1920, "height": 1080})
        for name, html in CARDS_HTML.items():
            f = CARDS / f"{name}.html"
            f.write_text(html, encoding="utf-8")
            pg = ctx.new_page()
            pg.goto(f.as_uri(), timeout=15000)
            pg.wait_for_timeout(400)
            pg.screenshot(path=str(CARDS / f"{name}.png"))
            pg.close()
            print(f"[card] {name}.png", flush=True)
        ctx.close()
        b.close()
    print(f"[done] {len(CARDS_HTML)} cards → {CARDS}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
