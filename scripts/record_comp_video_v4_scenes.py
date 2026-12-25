# -*- coding: utf-8 -*-
"""复赛运行视频 v4 场景录制 — 评审论证片改版（方案A 2026-10-12 裁定）。

场景:
  03_src 真检索七步假设: search_papers 检索 PEAD 论文 → 前端"证据来源卡片"
         (标题+来源链接+摘录+证据等级) → 第⑦步引用真实来源 → 消灭
         "角标宣称来源卡已完成但画面无来源卡"的矛盾(评审 P0)。
         LLM 链瞬时 SSL EOF / 无来源卡出现 → abort 丢弃重录(≤3 次)。
         RAG/论文检索不耗 mine/confirm 预算, 不写台账(247 冻结不破)。

用法: cd certalpha && env -u PYTHONPATH -u PYTHONHOME PYTHONUTF8=1 \
      ./.venv/Scripts/python.exe -u scripts/record_comp_video_v4_scenes.py [场景...]
产出: submission_assets_v4/03_video/{clips,timings.json,shots}/
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission_assets_v4" / "03_video"
CLIPS = OUT / "clips"
SHOTS = OUT / "shots"
for d in (CLIPS, SHOTS):
    d.mkdir(parents=True, exist_ok=True)

BASE = "http://127.0.0.1:8600"
TIMINGS_FILE = OUT / "timings.json"
TIMINGS: list[dict] = []
if TIMINGS_FILE.exists():
    try:
        TIMINGS = json.loads(TIMINGS_FILE.read_text(encoding="utf-8"))
    except Exception:
        TIMINGS = []

SCENE_ORDER = ["03_src"]


def save_timings():
    TIMINGS[:] = [t for t in TIMINGS if t["scene"] in SCENE_ORDER] + \
        [t for t in TIMINGS if t["scene"] not in SCENE_ORDER]
    TIMINGS.sort(key=lambda t: SCENE_ORDER.index(t["scene"])
                 if t["scene"] in SCENE_ORDER else 99)
    TIMINGS_FILE.write_text(
        json.dumps(TIMINGS, ensure_ascii=False, indent=1), encoding="utf-8")


def wait(p, secs: float):
    p.wait_for_timeout(int(secs * 1000))


def chat_idle(p, timeout_s: int = 420) -> bool:
    t0 = time.time()
    stable = 0
    while time.time() - t0 < timeout_s:
        try:
            busy = p.locator("button:has(svg.animate-spin)").count() > 0 \
                or p.locator("text=思考中").count() > 0 \
                or p.locator("text=生成中").count() > 0
            ready = p.locator("text=就绪").count() > 0
            if not busy and ready:
                stable += 1
                if stable >= 2:
                    return True
            else:
                stable = 0
        except Exception:
            pass
        wait(p, 4)
    return False


def ask(p, text: str, wait_s: int = 420) -> bool:
    inp = p.get_by_label("对话输入框")
    inp.click()
    inp.fill(text)
    p.get_by_role("button", name="发送").click()
    ok = chat_idle(p, wait_s)
    print(f"[chat] {text[:26]}... idle={ok} {time.strftime('%H:%M:%S')}", flush=True)
    wait(p, 2)
    try:
        p.locator("div.overflow-y-auto").last.evaluate(
            "el => el.scrollTop = el.scrollHeight")
    except Exception:
        pass
    wait(p, 1)
    return ok


def new_scene(pw, name: str):
    sdir = CLIPS / name
    sdir.mkdir(parents=True, exist_ok=True)
    browser = pw.chromium.launch(headless=True)
    ctx = browser.new_context(viewport={"width": 1920, "height": 1080},
                              record_video_dir=str(sdir),
                              record_video_size={"width": 1920, "height": 1080})
    pg = ctx.new_page()
    t0 = time.time()

    def end(shot: str | None = None):
        if shot:
            try:
                pg.screenshot(path=str(SHOTS / shot))
            except Exception as e:
                print(f"[shot-fail] {shot}: {e}", flush=True)
        path = pg.video.path()
        ctx.close()
        browser.close()
        rec = {"scene": name, "start": t0, "end": time.time(),
               "dur": round(time.time() - t0, 1), "clip": str(path)}
        TIMINGS[:] = [t for t in TIMINGS if t["scene"] != name]
        TIMINGS.append(rec)
        save_timings()
        print(f"[scene] {name} dur={time.time()-t0:.1f}s", flush=True)

    def abort():
        try:
            path = pg.video.path()
        except Exception:
            path = None
        ctx.close()
        browser.close()
        if path:
            try:
                Path(path).unlink()
            except Exception as e:
                print(f"[abort-del-fail] {e}", flush=True)
        print(f"[abort] {name} 尝试已丢弃", flush=True)

    end.abort = abort  # type: ignore[attr-defined]
    return pg, end


PROMPT_SEARCH = (
    "请调用工作台内置检索工具 search_papers（就用这个名字，query="
    "`post-earnings announcement drift`，max=3）。不要用 fetch_url，"
    "不要访问维基百科，不要凭记忆作答；把检索到的论文来源卡展示出来即可。"
)
PROMPT_HYP = (
    "基于上面来源卡里的真实论文，按七步模板为『公告后漂移』生成一个可证伪的因子假设。"
    "第⑦步必须逐条给出：论文标题、完整链接、不超过60字的摘录、证据等级"
    "（写明这是论文摘要检索线索、未完成原文核验）。不要调用 mine_factor。"
)


def warm_arxiv(max_tries: int = 6, sleep_s: int = 60) -> bool:
    """arXiv 限流(429)预热: 小探针请求直到恢复, 避免录制中工具 429。"""
    import urllib.parse
    import urllib.request as _u
    api = ("https://export.arxiv.org/api/query?search_query="
           + urllib.parse.quote('all:"post-earnings announcement drift"')
           + "&max_results=1")
    for i in range(max_tries):
        try:
            req = _u.Request(api, headers={"User-Agent": "CertAlpha/0.1"})
            with _u.urlopen(req, timeout=25) as r:
                r.read(200)
            print(f"[warm] arxiv ok (try {i+1})", flush=True)
            return True
        except Exception as e:
            msg = str(e)
            print(f"[warm] try {i+1}: {msg[:80]}", flush=True)
            if "429" not in msg and "EOF" not in msg:
                return True  # 非限流类错误不阻塞(由录制重试兜底)
            time.sleep(sleep_s)
    return False


def main() -> int:
    want = set(sys.argv[1:]) or {"03_src"}
    warm_arxiv()
    with sync_playwright() as pw:
        if "03_src" in want:
            done = False
            for attempt in (1, 2, 3, 4, 5):
                pg, end = new_scene(pw, "03_src")
                pg.goto(BASE, timeout=30000)
                wait(pg, 3)
                try:
                    if attempt > 1:
                        try:
                            pg.get_by_role("button", name="新建对话").click(
                                timeout=5000)
                            wait(pg, 2)
                        except Exception:
                            pass
                    # 轮1: 真检索 → 来源卡
                    ok1 = ask(pg, PROMPT_SEARCH, wait_s=300)
                    cards = pg.locator("text=证据来源卡片").count()
                    fail = pg.locator("text=本轮调用失败").count() > 0 \
                        or pg.locator("text=模型链全部失败").count() > 0
                    if (not ok1) or fail or cards == 0:
                        print(f"[src] turn1 attempt={attempt} idle={ok1} fail={fail} "
                              f"src_cards={cards} → 丢弃重录", flush=True)
                        end.abort()
                        continue
                    wait(pg, 3)
                    # 轮2: 基于来源生成七步假设(第⑦步引用)
                    ok2 = ask(pg, PROMPT_HYP, wait_s=420)
                    fail = pg.locator("text=本轮调用失败").count() > 0 \
                        or pg.locator("text=模型链全部失败").count() > 0
                    if (not ok2) or fail:
                        print(f"[src] turn2 attempt={attempt} idle={ok2} "
                              f"fail={fail} → 丢弃重录", flush=True)
                        end.abort()
                        continue
                    # 停留在来源卡与第⑦步(评审 P0: 来源要被看见)
                    try:
                        pg.locator("text=证据来源卡片").first.scroll_into_view_if_needed(
                            timeout=8000)
                    except Exception:
                        pass
                    wait(pg, 5)
                    pg.screenshot(path=str(SHOTS / "src_card.png"))
                    try:
                        pg.locator("text=证据等级").first.scroll_into_view_if_needed(
                            timeout=5000)
                    except Exception:
                        pass
                    wait(pg, 6)
                    pg.screenshot(path=str(SHOTS / "src_step7.png"))
                    wait(pg, 2)
                    end("03_src.png")
                    done = True
                    break
                except Exception as e:
                    print(f"[err] 03_src attempt={attempt}: {e}", flush=True)
                    end.abort()
                    continue
                finally:
                    if not done and attempt < 5:
                        print("[cool] 120s 冷却(429/SSL 恢复)…", flush=True)
                        time.sleep(120)
            if not done:
                print("[src] 5 次尝试均失败, 03_src 缺件", flush=True)
                return 1

    total = sum(t["dur"] for t in TIMINGS)
    print(f"[done] scenes={len(TIMINGS)} raw_total={total:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
