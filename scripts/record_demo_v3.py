# -*- coding: utf-8 -*-
"""CertAlpha 演示视频 v3 — 完整研究闭环:
爬取论文 → LLM 摘要提取 → AI 对话提出假设 → 送实验室 → 单因子预筛验证
→ AI 复合多因子 → 再验证 → 历史读数对比。

用法: ./.venv/Scripts/python.exe -u scripts/record_demo_v3.py
前置: workspace_server 8600 运行中, LLM provider 有 token。
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "certalpha_runs" / "demo_video_v3"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:8600"


def api(path: str, data: dict | None = None) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(data).encode() if data else None,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def crawl_done() -> bool:
    st = api("/api/workspace/rag/articles").get("crawl") or {}
    return (not st.get("running")) and bool(st.get("finished"))


def history_top() -> dict:
    rows = api("/api/workspace/history").get("rows") or []
    return rows[0] if rows else {}


def run_finished(prev_run_id: str) -> dict:
    """最新历史行且不是 prev 的那次 run。"""
    r = history_top()
    return r if r and r.get("runId") != prev_run_id else {}


def wait(p, secs: float):
    p.wait_for_timeout(int(secs * 1000))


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

        # ══ 幕1 首页 ══
        pg.screenshot(path=str(OUT / "s1_home.png"))
        wait(pg, 1.5)

        # ══ 幕2 RAG 爬取论文 ══
        pg.get_by_role("button", name="RAG 文章库").click()
        wait(pg, 2.5)
        pg.get_by_role("button", name="爬取文章").click()
        wait(pg, 1.2)
        box = pg.locator("div.fixed input").first
        box.click(); box.fill("LLM factor mining alpha cross-section")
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

        # ══ 幕3 打开新文章详情(PDF 原版式) ══
        try:
            pg.locator("text=爬取摄入").first.click(timeout=5000)
            wait(pg, 3)
        except Exception:
            pass
        pg.screenshot(path=str(OUT / "s3_article.png"))
        wait(pg, 2.5)

        # ══ 幕4 AI 对话: 基于新论文提出假设 ══
        pg.get_by_role("button", name="AI 对话").click()
        wait(pg, 2)
        inp = pg.get_by_label("对话输入框")
        inp.click()
        inp.fill("基于刚爬取的 LLM 因子挖掘论文，提出一个中证1000量价因子假设："
                 "用反引号给出一个 DSL 表达式（算子限 rank/ts_mean/ts_std/ts_delta/"
                 "corr/delay），并说明经济机制。只要一个因子。")
        pg.get_by_role("button", name="发送").click()
        t0 = time.time()
        while time.time() - t0 < 300:
            try:
                if pg.locator("button:has(svg.animate-spin)").count() == 0 \
                        and pg.locator("text=送入因子实验室验证").count() > 0:
                    break
            except Exception:
                pass
            wait(pg, 4)
        print(f"[chat1] AI 假设完成 {time.time()-t0:.0f}s", flush=True)
        wait(pg, 3)
        pg.screenshot(path=str(OUT / "s4_ai_hypothesis.png"))

        # ══ 幕5 送入实验室 → 单因子预筛 ══
        prev_run = history_top().get("runId", "")
        try:
            pg.locator("text=送入因子实验室验证").last.click(timeout=8000)
            wait(pg, 3)
        except Exception:
            print("[warn] 送实验室按钮未找到", flush=True)
        pg.screenshot(path=str(OUT / "s5_lab_pending.png"))
        try:
            pg.get_by_role("button", name="运行预筛/回测").first.click(timeout=8000)
            wait(pg, 2)
        except Exception:
            # 待验证卡片的按钮在 Lab 页顶部
            try:
                pg.locator("button:has-text('运行预筛')").first.click(timeout=5000)
                wait(pg, 2)
            except Exception as e:
                print("[warn] 预筛触发失败:", e, flush=True)
        try:
            pg.get_by_role("button", name="回测进程").click()
        except Exception:
            pass
        wait(pg, 6)
        pg.screenshot(path=str(OUT / "s6_running.png"))
        t0 = time.time()
        while time.time() - t0 < 300:
            r = run_finished(prev_run)
            if r and r.get("status") in ("passed", "rejected", "needs_revision", "error"):
                break
            wait(pg, 4)
        m1 = (r.get("metrics") or {}) if (r := run_finished(prev_run)) else {}
        print(f"[run1] 单因子: rankic={m1.get('rankic')} icir={m1.get('icir')}", flush=True)
        wait(pg, 4)

        # ══ 幕6 AI 复合: 把单因子与另一族复合成多因子 ══
        pg.get_by_role("button", name="AI 对话").click()
        wait(pg, 2)
        inp = pg.get_by_label("对话输入框")
        inp.click()
        inp.fill("把刚才的量价因子与『20日量价背离』(corr(volume,close,20))复合："
                 "给出一个复合表达式（反引号），rank 只允许最外层一次，"
                 "并说明复合为什么可能提升 ICIR。")
        pg.get_by_role("button", name="发送").click()
        t0 = time.time()
        while time.time() - t0 < 300:
            try:
                btns = pg.locator("text=送入因子实验室验证").count()
                if btns >= 2 and pg.locator("button:has(svg.animate-spin)").count() == 0:
                    break
            except Exception:
                pass
            wait(pg, 4)
        print(f"[chat2] AI 复合完成 {time.time()-t0:.0f}s", flush=True)
        wait(pg, 3)
        pg.screenshot(path=str(OUT / "s7_ai_combo.png"))

        # ══ 幕7 复合因子送实验室 → 预筛 → 对比 ══
        prev_run2 = history_top().get("runId", "")
        try:
            pg.locator("text=送入因子实验室验证").last.click(timeout=8000)
            wait(pg, 3)
            pg.locator("button:has-text('运行预筛')").first.click(timeout=8000)
            wait(pg, 2)
        except Exception as e:
            print("[warn] 复合预筛触发失败:", e, flush=True)
        try:
            pg.get_by_role("button", name="回测进程").click()
        except Exception:
            pass
        wait(pg, 6)
        t0 = time.time()
        while time.time() - t0 < 300:
            r2 = run_finished(prev_run2)
            if r2 and r2.get("status") in ("passed", "rejected", "needs_revision", "error"):
                break
            wait(pg, 4)
        m2 = (r2.get("metrics") or {}) if (r2 := run_finished(prev_run2)) else {}
        print(f"[run2] 复合: rankic={m2.get('rankic')} icir={m2.get('icir')}", flush=True)
        wait(pg, 4)

        # ══ 幕8 历史结果: 两次 run 并排 + 新读数 ══
        pg.get_by_role("button", name="历史结果").click()
        wait(pg, 4)
        pg.screenshot(path=str(OUT / "s8_history.png"))
        wait(pg, 4)
        # 点开最新 run 的报告(若有行点击)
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
