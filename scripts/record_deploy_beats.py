# -*- coding: utf-8 -*-
"""部署演示的浏览器段录制（对已启动的本地 8600 部署实例）。

beat_home: 等 8600 起来 → 打开首页 → 录 3.5s → 关闭
beat_run : 等 step3 预筛完成 → 打开回测进程页 → 找演示预筛行 → 有则录 4s
输出: submission_assets_v4/03_video/clips/deploy/beat_*.webm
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


import os
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(_ca_repo('/submission_assets_v4/03_video/clips/deploy'))
OUT.mkdir(parents=True, exist_ok=True)
TARGET = "http://127.0.0.1:8600/"
STEPLOG = _ca_path('CERTALPHA_USER_ROOT', r"\AppData\Local\hermes\cache\scratch\deploy_steps.log")


def wait_port(deadline_s: float = 240) -> bool:
    import urllib.request
    end = time.time() + deadline_s
    while time.time() < end:
        try:
            urllib.request.urlopen("http://127.0.0.1:8600/api/workspace/overview", timeout=2)
            return True
        except Exception:
            time.sleep(2)
    return False


def wait_step3(deadline_s: float = 420) -> bool:
    end = time.time() + deadline_s
    while time.time() < end:
        try:
            if "step3_demo_done" in Path(STEPLOG).read_text(encoding="utf-8", errors="replace"):
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def record(ctx, fn):
    pg = ctx.new_page()
    fn(pg)
    pg.wait_for_timeout(3500)
    v = pg.video
    pg.close()
    return v


def main() -> int:
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)

        # ── beat_home ──
        if wait_port():
            ctx = b.new_context(viewport={"width": 1600, "height": 900},
                                record_video_dir=str(OUT),
                                record_video_size={"width": 1600, "height": 900})
            pg = ctx.new_page()
            try:
                pg.goto(TARGET, timeout=8000)
                pg.wait_for_timeout(3000)
            except Exception as e:
                print("[home] goto:", type(e).__name__)
            v = pg.video
            pg.close()
            ctx.close()
            if v:
                dst = OUT / "beat_home.webm"
                if dst.exists():
                    dst.unlink()
                os.rename(v.path(), str(dst))
                print("[home] saved", dst, flush=True)
        else:
            print("[home] FAIL: 8600 没起来", flush=True)
            b.close()
            return 1

        # ── beat_run ──
        if wait_step3():
            ctx = b.new_context(viewport={"width": 1600, "height": 900},
                                record_video_dir=str(OUT),
                                record_video_size={"width": 1600, "height": 900})
            pg = ctx.new_page()
            hit = False
            try:
                pg.goto(TARGET, timeout=8000)
                pg.wait_for_timeout(1500)
                # 导航到回测进程
                for sel in ["text=回测进程", "[data-route='runs']", "a:has-text('回测进程')"]:
                    try:
                        pg.click(sel, timeout=2500)
                        break
                    except Exception:
                        continue
                pg.wait_for_timeout(2000)
                body = pg.inner_text("body", timeout=3000)
                keys = ["manual_demo", "DEMO_TURNOVER", "演示动量", "demo"]
                hit = any(k in body for k in keys)
                print("[run] page hit:", hit, flush=True)
            except Exception as e:
                print("[run] err:", type(e).__name__, e, flush=True)
            v = pg.video
            pg.close()
            ctx.close()
            if v:
                if hit:
                    dst = OUT / "beat_run.webm"
                    if dst.exists():
                        dst.unlink()
                    os.rename(v.path(), str(dst))
                    print("[run] saved", dst, flush=True)
                else:
                    try:
                        os.remove(v.path())
                    except Exception:
                        pass
                    print("[run] skip (页面无演示预筛行)", flush=True)
        else:
            print("[run] FAIL: step3 没完成", flush=True)

        b.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
