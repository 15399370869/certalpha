# -*- coding: utf-8 -*-
"""CertAlpha 演示视频录制 — 真 UI 全流程: 爬取论文 → LLM 生成因子 → 预筛回测 → 历史读数。

用法:
    ./.venv/Scripts/python.exe scripts/record_demo.py

输出:
    certalpha_runs/demo_video/flow.webm (原始) → CertAlpha_演示视频_v2.mp4 (ffmpeg 转码+加速)

前置: workspace_server 已在 8600 运行; LLM provider 有 token。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "certalpha_runs" / "demo_video"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:8600"
CRAWL_QUERY = "formulaic alpha factor mining large language model"
CRAWL_MAX = 3


def api(path: str, data: dict | None = None) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(data).encode() if data else None,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def article_count() -> int:
    return len(api("/api/workspace/rag/articles").get("articles") or [])


def crawl_state() -> dict:
    return api("/api/workspace/rag/articles").get("crawl") or {}


def main() -> int:
    n0 = article_count()
    print(f"[pre] RAG 文章数: {n0}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(
            viewport={"width": 1920, "height": 1080},
            record_video_dir=str(OUT), record_video_size={"width": 1920, "height": 1080})
        pg = ctx.new_page()
        pg.goto(BASE, timeout=30000)
        pg.wait_for_timeout(2500)

        # ── 幕1: 总览首页 ──
        pg.screenshot(path=str(OUT / "scene1_home.png"))
        pg.wait_for_timeout(2000)

        # ── 幕2: RAG 文章库 → 爬取论文 ──
        pg.get_by_role("button", name="RAG 文章库").click()
        pg.wait_for_timeout(2500)
        pg.get_by_role("button", name="爬取文章").click()
        pg.wait_for_timeout(1200)
        q = pg.get_by_placeholder("").last
        # 弹窗内搜索词输入框: 用 label 定位更稳
        try:
            box = pg.locator("div.fixed input").first
        except Exception:
            box = q
        box.click()
        box.fill(CRAWL_QUERY)
        # 最大篇数
        num = pg.locator("div.fixed input[type='number']").first
        num.click(click_count=3)
        num.fill(str(CRAWL_MAX))
        pg.screenshot(path=str(OUT / "scene2_crawl_modal.png"))
        pg.get_by_role("button", name="开始爬取").click()
        pg.wait_for_timeout(2000)
        # 等爬取完成(轮询后端状态, 页面横幅自动刷新)
        t0 = time.time()
        while time.time() - t0 < 240:
            st = crawl_state()
            if not st.get("running") and st.get("finished"):
                break
            pg.wait_for_timeout(3000)
        n1 = article_count()
        print(f"[crawl] 完成: {n0} → {n1} 篇, 用时 {time.time()-t0:.0f}s")
        pg.wait_for_timeout(4000)  # 让自动刷新后的列表入镜
        pg.screenshot(path=str(OUT / "scene3_crawled.png"))

        # 打开一篇新摄入文章的详情(PDF 原版式渲染) — 点列表第一行
        try:
            pg.locator("text=爬取摄入").first.click(timeout=5000)
            pg.wait_for_timeout(2500)
        except Exception:
            pass
        pg.screenshot(path=str(OUT / "scene3b_article.png"))
        pg.wait_for_timeout(2500)

        # ── 幕3: 因子实验室 → LLM 重新生成候选 ──
        pg.get_by_role("button", name="因子实验室").click()
        pg.wait_for_timeout(2500)
        pg.get_by_role("button", name="重新生成").click()
        t0 = time.time()
        # 等生成完成: spinner 消失(按钮不再 animate-spin)
        while time.time() - t0 < 300:
            try:
                spinning = pg.locator("button:has(svg.animate-spin)").count()
            except Exception:
                spinning = 1
            if spinning == 0:
                break
            pg.wait_for_timeout(3000)
        print(f"[factors] 重新生成完成, 用时 {time.time()-t0:.0f}s")
        pg.wait_for_timeout(3000)
        pg.screenshot(path=str(OUT / "scene4_factors.png"))

        # ── 幕4: 运行预筛/回测 → 回测进程页看进度 ──
        run_btn = pg.get_by_role("button", name="运行预筛/回测").first
        run_btn.click()
        pg.wait_for_timeout(2000)
        try:
            pg.get_by_role("button", name="回测进程").click()
        except Exception:
            pass
        pg.wait_for_timeout(5000)
        pg.screenshot(path=str(OUT / "scene5_running.png"))
        # 等 run 结束(history 最新行 status 非 running)
        t0 = time.time()
        while time.time() - t0 < 300:
            rows = api("/api/workspace/history").get("rows") or []
            if rows and rows[0].get("status") not in ("running", "queued", None, ""):
                break
            pg.wait_for_timeout(4000)
        print(f"[run] 预筛完成, 用时 {time.time()-t0:.0f}s")
        pg.wait_for_timeout(4000)

        # ── 幕5: 历史结果页 — 新读数/平台口径/池校验 ──
        pg.get_by_role("button", name="历史结果").click()
        pg.wait_for_timeout(3500)
        pg.screenshot(path=str(OUT / "scene6_history.png"))
        pg.wait_for_timeout(4000)
        # 点开最新一行看报告详情(若有展开交互)
        try:
            pg.locator("table tbody tr, [role=row]").first.click(timeout=4000)
            pg.wait_for_timeout(3000)
        except Exception:
            pass
        pg.screenshot(path=str(OUT / "scene6b_report.png"))
        pg.wait_for_timeout(3000)

        video = pg.video
        ctx.close()
        browser.close()
        vpath = video.path()
    print("[video]", vpath)
    (OUT / "video_path.txt").write_text(str(vpath), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
