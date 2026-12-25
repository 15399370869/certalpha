# -*- coding: utf-8 -*-
"""录制 CertAlpha「cmd 搭网站」演示视频(单会话 Playwright, 不抓用户桌面).

真实链路: 启动器脚本真的拉起 serve_data_site.py → 服务器真的扫描桌面参赛数据目录并打出启动
日志 → 录制的终端回放页(/terminal)展示的就是这个服务实例自己的 stdout(非伪造文本) →
随后真实浏览站点(首页 KPI/数据表/点开 4,241 行大文件/原始 CSV).

用法:  python scripts/record_site_demo.py [--port 8901] [--out mp4路径]
"""
from __future__ import annotations
import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail


import argparse
import subprocess as sp
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(_ca_path('CERTALPHA_USER_ROOT', "/Desktop/CertAlpha_参赛材料/图表原始数据"))
WORK = Path(_ca_path('CERTALPHA_USER_ROOT', "/AppData/Local/Temp/ca_site_video"))
PY = sys.executable


def log(m: str) -> None:
    print(f"[rec] {m}", flush=True)


def wait_ready(base: str, timeout: float = 30.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(base + "/api/index", timeout=3) as r:
                return r.status == 200
        except Exception:
            time.sleep(0.4)
    return False


def record(base: str, out_dir: Path) -> str:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": 1600, "height": 900},
                                  record_video_dir=str(out_dir),
                                  record_video_size={"width": 1600, "height": 900})
        pg = ctx.new_page()

        # 幕 1 — 终端回放: 命令逐字敲入 + 服务器真实日志逐行打出(/terminal 页动画)
        pg.goto(base + "/terminal", wait_until="networkidle")
        try:
            pg.wait_for_function("window.lines_done === true", timeout=15000)
        except Exception:
            pass
        pg.wait_for_timeout(1200)   # 末行停留
        pg.screenshot(path=str(out_dir / "s1_terminal.png"))

        # 幕 2 — 站点首页: 顶部先停(标题栏+三个主数字), 再缓滚到数据表
        pg.goto(base + "/", wait_until="networkidle")
        pg.wait_for_timeout(3200)
        pg.mouse.wheel(0, 300); pg.wait_for_timeout(1400)
        pg.mouse.wheel(0, 300); pg.wait_for_timeout(1400)
        pg.screenshot(path=str(out_dir / "s2_home.png"))

        # 幕 3 — 点开一个明细表(真实点击链接)
        pg.locator("table.cards td a").nth(1).click()
        pg.wait_for_load_state("networkidle")
        pg.wait_for_timeout(2600)
        pg.screenshot(path=str(out_dir / "s3_detail.png"))

        # 幕 4 — 大文件: 图03(4,241 行穷举复核台账)滚动展示
        pg.goto(base + "/", wait_until="networkidle")
        pg.locator("table.cards td a", has_text="图03").first.click()
        pg.wait_for_load_state("networkidle")
        pg.wait_for_timeout(1100)
        for _ in range(6):
            pg.mouse.wheel(0, 380)
            pg.wait_for_timeout(430)
        pg.screenshot(path=str(out_dir / "s4_big.png"))

        # 幕 5 — 原始 CSV 文本(评委可 curl 复算的同一文件)
        pg.goto(base + "/raw/" + urllib.parse.quote("图02_双向证据.csv"),
                wait_until="networkidle")
        pg.wait_for_timeout(2100)
        pg.screenshot(path=str(out_dir / "s5_raw.png"))

        # 收尾 — 回首页顶部定格
        pg.goto(base + "/", wait_until="networkidle")
        pg.wait_for_timeout(2600)
        pg.screenshot(path=str(out_dir / "s6_end.png"))

        path = pg.video.path()
        ctx.close()
        browser.close()
        return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8901)
    ap.add_argument("--out", default="submission_assets/CertAlpha_网站搭建演示.mp4")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    for old in WORK.iterdir():
        if old.is_file():
            old.unlink()

    base = f"http://127.0.0.1:{args.port}"
    srv = sp.Popen([PY, str(ROOT / "scripts" / "serve_data_site.py"),
                    "--data-dir", str(DATA_DIR), "--port", str(args.port)],
                   stdout=sp.DEVNULL, stderr=sp.DEVNULL)
    try:
        if not wait_ready(base):
            raise RuntimeError("数据站未就绪")
        log(f"数据站就绪 {base}")
        webm = record(base, WORK)
        log(f"webm -> {webm}")
    finally:
        srv.terminate()

    out = Path(args.out)
    r = sp.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", webm, "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                "-r", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
               capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("transcode failed: " + r.stderr[-400:])
    dur = sp.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                  "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout.strip()
    log(f"[saved] {out.resolve()}  {out.stat().st_size//1024} KB  时长 {float(dur):.1f}s")


if __name__ == "__main__":
    main()
