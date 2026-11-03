# -*- coding: utf-8 -*-
"""复赛运行视频 v3 尾段录制 — 按 2026-10-12 视频审校意见改版。

场景清单(argv 可选, 缺省全录; 追加式合并 timings.json, 重复录同名场景会覆盖):
  00_open    新标题卡(工作台可审计演示定位, 开场不提 D2/D3/OOF)
  c_gate     章卡:05 异常提示与授权边界
  07_gate    真实操作:Lab 表达式检查区 → 未命名 demand 被拒(命名纪律) →
             list_factor_history 算子重叠度(相似公式回查); 表达式用反引号
             独立成行, 保证前端 extractExpression 取到干净表达式(否则
             整行含"。"会触发"规范化失败"红条, 已踩坑)
  06_history 重录:统计卡须显示当前台账 247 行(与对话中 AI 引用的 247 一致);
             拒绝筛选后按 RankIC=-0.0149 精确点开 chat_a6790f8a 详情
  99_end     新结尾卡(审校指定文案: 系统能做什么 / 不能替用户做什么)
07_d2/08_d3 沿用 v2 录像, build 阶段裁 3.5s 作证据工件入口闪回(不重录)。
删除(c_d2/07_d2全片/c_d3/08_d3全片/c_proto/09_proto): 后半段静态连播。
所有站点场景均为 http://127.0.0.1:8600 真实操作。

用法: ./.venv/Scripts/python.exe -u scripts/record_comp_video_v3_tail.py [场景...]
产出: submission_assets_v3/03_video/{clips,timings.json,shots}/
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission_assets_v3" / "03_video"
CLIPS = OUT / "clips"
SHOTS = OUT / "shots"
SCENES = OUT / "scenes"
for d in (CLIPS, SHOTS, SCENES):
    d.mkdir(parents=True, exist_ok=True)

BASE = "http://127.0.0.1:8600"
TIMINGS_FILE = OUT / "timings.json"
# 追加式合并: 同名场景覆盖, 其余保留(支持分场景重录)
TIMINGS: list[dict] = []
if TIMINGS_FILE.exists():
    try:
        TIMINGS = json.loads(TIMINGS_FILE.read_text(encoding="utf-8"))
    except Exception:
        TIMINGS = []


def save_timings():
    TIMINGS.sort(key=lambda t: list(SCENE_ORDER).index(t["scene"])
                 if t["scene"] in SCENE_ORDER else 99)
    TIMINGS_FILE.write_text(
        json.dumps(TIMINGS, ensure_ascii=False, indent=1), encoding="utf-8")


SCENE_ORDER = ["00_open", "01_home", "c_evidence", "02_rag", "c_hyp",
               "03_chat_hyp", "c_pre", "04_chat_pre", "c_life", "05_lab",
               "06_history", "c_gate", "07_gate", "07_d2", "08_d3", "99_end"]


def api(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read().decode())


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
        """丢弃本次尝试(LLM 链瞬时失败等): 关闭上下文并删除 webm, 不入册。"""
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


CARD_TMPL = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{margin:0;background:#0B1F3A;font-family:'Microsoft YaHei',sans-serif;color:#fff;
display:flex;align-items:center;justify-content:center;height:100vh}}
.wrap{{max-width:1500px;text-align:left;padding:0 90px}}
.kicker{{color:#7FB3D5;font-size:30px;letter-spacing:6px;margin-bottom:26px}}
h1{{font-size:74px;margin:0 0 26px;font-weight:700;line-height:1.25}}
.sub{{font-size:34px;color:#BBD7EE;line-height:1.7}}
.chain{{margin-top:46px;color:#5D9BD1;font-size:26px;letter-spacing:2px}}
.tag{{display:inline-block;margin-top:44px;border:2px solid #00B0F0;color:#00B0F0;
padding:10px 26px;font-size:26px;border-radius:6px}}
</style></head><body><div class="wrap">
<div class="kicker">{kicker}</div>
<h1>{title}</h1>
<div class="sub">{sub}</div>
{extra}
</div></body></html>"""


def write_card(name: str, title: str, sub: str, extra: str = "",
               kicker: str = "摸鱼大队 · ai挖掘因子 · 复赛运行视频") -> Path:
    p = SCENES / f"{name}.html"
    p.write_text(CARD_TMPL.format(kicker=kicker, title=title, sub=sub,
                                  extra=extra), encoding="utf-8")
    return p


def main() -> int:
    cards = {
        "00_open": write_card(
            "00_open",
            "ai挖掘因子工作台",
            "一次从证据到预筛的可审计研究演示。",
            '<div class="chain">论文证据 → 经济假设 → 因子公式 → 静态检查 → 单轮预筛 → 人工授权 → 证据台账</div>'
            '<div class="tag">真实站点 http://127.0.0.1:8600 逐场景录制 · 无摆拍替身</div>'),
        "c_gate": write_card(
            "c_gate",
            "05 真实操作五：异常提示与授权边界",
            "未命名不能运行 · 单轮 ≤1 次真实预筛 · 严格确认需当条消息明确授权",
            '<div class="tag">证据状态：已完成（research_chat.py 确定性闸门 + 运行时前视检查）</div>'),
        "99_end": write_card(
            "99_end",
            "受约束的生成，可回查的证据",
            "系统可生成受约束候选、执行一次受控预筛、保留拒绝原因和证据工件。<br>"
            "正式确认、外样本和组合决策仍由研究流程与用户授权控制。",
            '<div class="chain">来源可追溯 · 过程可约束 · 结论可反证</div>'
            '<div class="tag">摸鱼大队｜ai挖掘因子</div>'),
    }

    want = set(sys.argv[1:]) or {
        "00_open", "c_gate", "07_gate", "06_history", "99_end"}

    with sync_playwright() as pw:
        # ── 1 新标题卡(审校: 开场不提 D2/D3/OOF) ──
        if "00_open" in want:
            pg, end = new_scene(pw, "00_open")
            pg.goto(cards["00_open"].as_uri(), timeout=20000)
            wait(pg, 5.0)
            end("00_open.png")

        # ── 2 章卡: 异常提示与授权边界 ──
        if "c_gate" in want:
            pg, end = new_scene(pw, "c_gate")
            pg.goto(cards["c_gate"].as_uri(), timeout=20000)
            wait(pg, 4.2)
            end("c_gate.png")

        # ── 3 真实操作: 表达式检查区 → 未命名拦截 → 算子重叠回查 ──
        # LLM 链偶发 SSL EOF(代理瞬断): 检出"本轮调用失败"即丢弃本次尝试重录,
        # 避免错误框留在成片里(已踩坑 2 次)。
        if "07_gate" in want:
            done = False
            for attempt in (1, 2, 3):
                pg, end = new_scene(pw, "07_gate")
                pg.goto(BASE, timeout=30000)
                wait(pg, 3)
                try:
                    pg.get_by_role("button", name="因子实验室").first.click()
                    wait(pg, 3)
                    pg.locator("text=01 表达式").first.scroll_into_view_if_needed(
                        timeout=8000)
                    wait(pg, 4)
                    pg.screenshot(path=str(SHOTS / "gate_lab.png"))
                except Exception as e:
                    print(f"[err] lab 表达式检查区: {e}", flush=True)
                try:
                    pg.get_by_role("button", name="AI 对话").first.click()
                    wait(pg, 2)
                    if attempt > 1:
                        # 重试须开新会话, 否则上一尝试的失败消息仍在 transcript 里
                        try:
                            pg.get_by_role("button", name="新建对话").click(
                                timeout=5000)
                            wait(pg, 2)
                        except Exception:
                            pass
                    # 表达式用反引号独立成行: 前端 extractExpression 先取首个反引号
                    # 内容, 保证规范化拿到干净表达式(整行含"。"会触发规范化失败红条)
                    ask(pg,
                        "不要再问了。请立即调用 mine_factor 执行一次 prescreen 预筛，"
                        "表达式如下，现在就要结果：\n"
                        "`rank(ts_mean(close/delay(close,1)-1,20))`",
                        wait_s=300)
                    if pg.locator("text=本轮调用失败").count() > 0 or \
                            pg.locator("text=模型链全部失败").count() > 0:
                        print(f"[gate] turn1 LLM 链失败 attempt={attempt} → 丢弃重录",
                              flush=True)
                        end.abort()
                        continue
                    pg.screenshot(path=str(SHOTS / "gate_refuse.png"))
                    ask(pg,
                        "把下面这个表达式与历史成功因子的算子重叠度做对比，调用 "
                        "list_factor_history 给出同族达标因子清单：\n"
                        "`rank(ts_mean(close/delay(close,1)-1,20))`",
                        wait_s=300)
                    if pg.locator("text=本轮调用失败").count() > 0 or \
                            pg.locator("text=模型链全部失败").count() > 0:
                        print(f"[gate] turn2 LLM 链失败 attempt={attempt} → 丢弃重录",
                              flush=True)
                        end.abort()
                        continue
                except Exception as e:
                    print(f"[err] gate chat attempt={attempt}: {e}", flush=True)
                    end.abort()
                    continue
                wait(pg, 3)
                end("07_gate.png")
                done = True
                break
            if not done:
                print("[gate] 3 次尝试均失败, 07_gate 缺件", flush=True)

        # ── 3b 历史台账(重录: 统计卡须为当前 247 行, 与对话引用一致) ──
        if "06_history" in want:
            pg, end = new_scene(pw, "06_history")
            pg.goto(BASE, timeout=30000)
            wait(pg, 3)
            rows = 0
            try:
                pg.get_by_role("button", name="历史结果").first.click()
            except Exception as e:
                print(f"[err] 06_history nav: {e}", flush=True)
            t0 = time.time()
            while time.time() - t0 < 45:
                rows = pg.locator("table tbody tr").count()
                if rows > 0:
                    break
                wait(pg, 2)
            print(f"[history] rows={rows}", flush=True)
            try:
                pg.get_by_role("button", name="拒绝", exact=False).first.click(timeout=5000)
                wait(pg, 3)
            except Exception:
                pass
            # 精确点开 chat_a6790f8a(RankIC=-0.0149; "公告后漂移平滑·修订1"=-0.0139 会排更前)
            clicked = False
            try:
                pg.locator("table tbody tr", has_text="-0.0149").first.click(timeout=6000)
                clicked = True
                wait(pg, 3.5)
            except Exception as e:
                print(f"[err] 06_history row(-0.0149): {e}", flush=True)
            if not clicked:
                try:
                    pg.locator("table tbody tr").first.click(timeout=4000)
                    wait(pg, 3)
                except Exception:
                    pass
            wait(pg, 3)
            end("06_history.png")

        # ── 4 结尾卡(审校指定文案) ──
        if "99_end" in want:
            pg, end = new_scene(pw, "99_end")
            pg.goto(cards["99_end"].as_uri(), timeout=20000)
            wait(pg, 11.5)
            end("99_end.png")

    total = sum(t["dur"] for t in TIMINGS)
    print(f"[done] scenes={len(TIMINGS)} raw_total={total:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
