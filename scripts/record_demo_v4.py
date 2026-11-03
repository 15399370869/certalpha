# -*- coding: utf-8 -*-
"""CertAlpha 演示视频 v4 — 完整研究闭环(对话驱动 mine_factor 工具循环):
爬取论文 → AI 基于论文提出假设 → 命名后 AI 调 mine_factor 预筛+严格确认(单因子)
→ AI 提第二族因子并验证 → AI 复合两因子并验证(多因子) → 历史结果对比。

用法: ./.venv/Scripts/python.exe -u scripts/record_demo_v4.py
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "certalpha_runs" / "demo_video_v4"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:8600"


def api(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.loads(r.read().decode())


def crawl_done() -> bool:
    st = api("/api/workspace/rag/articles").get("crawl") or {}
    return (not st.get("running")) and bool(st.get("finished"))


def wait(p, secs: float):
    p.wait_for_timeout(int(secs * 1000))


def chat_idle(p, timeout_s: int = 420) -> bool:
    """等 AI 回合结束: 无 spinner 且状态为就绪。"""
    t0 = time.time()
    stable = 0
    while time.time() - t0 < timeout_s:
        try:
            busy = p.locator("button:has(svg.animate-spin)").count() > 0 \
                or p.locator("text=思考中").count() > 0 \
                or p.locator("text=生成中").count() > 0
            ready = p.locator("text=● 就绪").count() > 0 or p.locator("text=就绪").count() > 0
            if not busy and ready:
                stable += 1
                if stable >= 2:
                    return True
            else:
                stable = 0
        except Exception:
            pass
        wait(p, 5)
    return False


def ask(p, text: str, shot: str, wait_s: int = 420) -> None:
    inp = p.get_by_label("对话输入框")
    inp.click()
    inp.fill(text)
    p.get_by_role("button", name="发送").click()
    ok = chat_idle(p, wait_s)
    print(f"[chat] {text[:24]}... idle={ok} {time.strftime('%H:%M:%S')}", flush=True)
    wait(p, 2)
    # 滚到底部再截图
    try:
        p.locator("div.overflow-y-auto").last.evaluate(
            "el => el.scrollTop = el.scrollHeight")
    except Exception:
        pass
    wait(p, 1)
    p.screenshot(path=str(OUT / shot))


def main() -> int:
    n0 = len(api("/api/workspace/rag/articles").get("articles") or [])
    print(f"[pre] articles={n0}", flush=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": 1920, "height": 1080},
                                  record_video_dir=str(OUT),
                                  record_video_size={"width": 1920, "height": 1080})
        pg = ctx.new_page()
        pg.goto(BASE, timeout=30000)
        wait(pg, 2.5)

        # ══ 幕1 首页总览 ══
        pg.screenshot(path=str(OUT / "s1_home.png"))
        wait(pg, 1.5)

        # ══ 幕2 RAG 爬取论文 ══
        pg.get_by_role("button", name="RAG 文章库").click()
        wait(pg, 2.5)
        pg.get_by_role("button", name="爬取文章").click()
        wait(pg, 1.2)
        box = pg.locator("div.fixed input").first
        box.click(); box.fill("LLM-driven formulaic alpha mining")
        num = pg.locator("div.fixed input[type='number']").first
        num.click(click_count=3); num.fill("3")
        pg.screenshot(path=str(OUT / "s2_crawl_modal.png"))
        pg.get_by_role("button", name="开始爬取").click()
        t0 = time.time()
        while time.time() - t0 < 240 and not crawl_done():
            wait(pg, 3)
        n1 = len(api("/api/workspace/rag/articles").get("articles") or [])
        print(f"[crawl] {n0}->{n1} in {time.time()-t0:.0f}s", flush=True)
        wait(pg, 4)
        pg.screenshot(path=str(OUT / "s2b_crawled.png"))

        # ══ 幕3 新文章详情(PDF 原版式) ══
        try:
            pg.locator("text=爬取摄入").first.click(timeout=5000)
            wait(pg, 3)
        except Exception:
            pass
        pg.screenshot(path=str(OUT / "s3_article.png"))
        wait(pg, 2)

        # ══ 幕4 AI 对话: 基于论文提出假设(单因子) ══
        pg.get_by_role("button", name="AI 对话").click()
        wait(pg, 2)
        p_new = pg.get_by_role("button", name="新建对话")
        try:
            p_new.click(timeout=4000)
            wait(pg, 2)
        except Exception:
            pass
        ask(pg,
            "基于刚爬取的 LLM 因子挖掘论文，提出一个中证1000单因子假设："
            "用反引号给出一个 DSL 表达式（算子限 rank/ts_mean/ts_std/corr/delay/"
            "ts_delta），说明经济机制。只要一个因子，先不要调用工具。",
            "s4_hypothesis.png")

        # ══ 幕5 命名 → AI 调 mine_factor 预筛+严格确认 ══
        ask(pg,
            "命名『量价背离平滑』。请立即调用 mine_factor 对它做 prescreen 预筛，"
            "预筛通过后按纪律继续调用 mine_factor(mode=confirm) 做严格确认，"
            "把两阶段读数报给我。",
            "s5_single_verify.png", wait_s=600)

        # ══ 幕6 第二族因子: 假设+验证一步到位 ══
        ask(pg,
            "再提出一个与量价背离不同族的因子（动量或波动族），给出反引号表达式，"
            "命名『低波反转』，然后直接调用 mine_factor 完成 prescreen 与 confirm，"
            "报告两阶段读数。",
            "s6_second_factor.png", wait_s=600)

        # ══ 幕7 复合: 多因子 ══
        ask(pg,
            "把『量价背离平滑』与『低波反转』两个已验证因子复合成一个多因子："
            "给出复合表达式（rank 只允许最外层一次），命名『复合跨风格』，"
            "调用 mine_factor 完成 prescreen 与 confirm，并对比单因子说明复合是否"
            "提升了 RankIC 与 ICIR。",
            "s7_combo.png", wait_s=600)

        # ══ 幕8 历史结果: 三个 run 并排对比 ══
        pg.get_by_role("button", name="历史结果").click()
        wait(pg, 4)
        pg.screenshot(path=str(OUT / "s8_history.png"))
        wait(pg, 3)
        try:
            pg.locator("table tbody tr").first.click(timeout=4000)
            wait(pg, 3)
        except Exception:
            pass
        pg.screenshot(path=str(OUT / "s8b_report.png"))
        wait(pg, 3)

        video = pg.video
        ctx.close()
        browser.close()
        print("[video]", video.path(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
