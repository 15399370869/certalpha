# -*- coding: utf-8 -*-
"""复赛运行视频 v2 录制 — 按《第二版运行视频提示词》逐场景真实录制。

真实链路: 直接打开 http://127.0.0.1:8600 工作台, 走
  首页 → RAG 证据卡 → 七步假设(真实 LLM) → 名称：X 单轮预筛(真实 mine_factor)
  → 因子实验室生命周期 → 历史结果拒绝留痕 → D2/D3 已生成工件展示 → v2 协议与成本边界
章节卡/标题页为 file:// 深蓝 HTML 场景(与站点场景分段录制, 便于后期拼接)。

用法: ./.venv/Scripts/python.exe -u scripts/record_comp_video_v2.py
产出: submission_assets_v2/03_video/clips/*.webm + scenes/timings.json + 每场景截图
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission_assets_v2" / "03_video"
CLIPS = OUT / "clips"
SHOTS = OUT / "shots"
SCENES = OUT / "scenes"
for d in (CLIPS, SHOTS, SCENES):
    d.mkdir(parents=True, exist_ok=True)

BASE = "http://127.0.0.1:8600"
FIGDIR = ROOT / "submission_assets_v2" / "05_figures"
TIMINGS: list[dict] = []


def api(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read().decode())


def hist_rows() -> list:
    try:
        return api("/api/workspace/history?limit=200").get("rows") or []
    except Exception:
        return []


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
        wait(p, 5)
    return False


def ask(p, text: str, wait_s: int = 420) -> bool:
    inp = p.get_by_label("对话输入框")
    inp.click()
    inp.fill(text)
    p.get_by_role("button", name="发送").click()
    ok = chat_idle(p, wait_s)
    print(f"[chat] {text[:30]}... idle={ok} {time.strftime('%H:%M:%S')}", flush=True)
    wait(p, 2)
    try:
        p.locator("div.overflow-y-auto").last.evaluate("el => el.scrollTop = el.scrollHeight")
    except Exception:
        pass
    wait(p, 1)
    return ok


def new_scene(ctx_factory, name: str):
    """开启一段独立录制; 返回 (ctx, page, end_fn)."""
    sdir = CLIPS / name
    sdir.mkdir(parents=True, exist_ok=True)
    browser = ctx_factory()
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
        TIMINGS.append(rec)
        # 增量落盘: 中途失败也不丢已完成场景
        (OUT / "timings_partial.json").write_text(
            json.dumps(TIMINGS, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[scene] {name} dur={time.time()-t0:.1f}s", flush=True)

    return ctx, pg, end


# ── 章节卡/标题页 HTML(深蓝) ──────────────────────────────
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
<div class="kicker">摸鱼大队 · ai挖掘因子 · 复赛运行视频</div>
<h1>{title}</h1>
<div class="sub">{sub}</div>
{extra}
</div></body></html>"""


def write_card(name: str, title: str, sub: str, extra: str = "") -> Path:
    p = SCENES / f"{name}.html"
    p.write_text(CARD_TMPL.format(title=title, sub=sub, extra=extra), encoding="utf-8")
    return p


def make_wrappers() -> dict[str, Path]:
    """D2/D3/协议 的『已生成工件展示』包装页(页内标注状态, 不伪装现场运行)."""
    out = {}
    d2 = SCENES / "view_d2.html"
    d2.write_text(f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{margin:0;background:#0B1F3A;font-family:'Microsoft YaHei',sans-serif;color:#fff}}
.bar{{display:flex;justify-content:space-between;align-items:center;padding:22px 48px;
border-bottom:2px solid #00B0F0}}
.bar h2{{font-size:40px;margin:0}}
.badge{{background:#00B0F0;color:#04253d;padding:8px 20px;border-radius:6px;font-size:26px;font-weight:700}}
.grid{{display:flex;gap:28px;padding:28px 48px}}
img{{background:#fff;border-radius:8px}}
.foot{{padding:6px 48px 30px;color:#9FC4E8;font-size:24px;line-height:1.7}}
.red{{color:#FF7B72;font-weight:700}}
</style></head><body>
<div class="bar"><h2>05 D2 模型冻结：统一 OOF 十模型对照（catr_RA 冻结 / lgbmr 负结果淘汰）</h2>
<span class="badge">证据状态：已完成 · 已生成工件展示</span></div>
<div class="grid">
<img src="{(FIGDIR / 'fig01_d2_model_ranking.png').as_uri()}" style="width:62%">
<img src="{(FIGDIR / 'fig02_d2_daily_rankic_comparison.png').as_uri()}" style="width:36%">
</div>
<div class="foot">证据 E04/E05：model_oof_summary.json · oof_*.parquet · model_freeze.json（4 折 OOF · 872 个 OOF 日期 · 10 个模型/特征组组合）。
本页证明的是 D2 模型选择过程在既定 OOF 协议下可比较、可复查，<span class="red">不证明未来交易收益</span>。</div>
</body></html>""", encoding="utf-8")
    out["d2"] = d2

    d3 = SCENES / "view_d3.html"
    d3.write_text(f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{margin:0;background:#0B1F3A;font-family:'Microsoft YaHei',sans-serif;color:#fff}}
.bar{{display:flex;justify-content:space-between;align-items:center;padding:22px 48px;
border-bottom:2px solid #00B0F0}}
.bar h2{{font-size:40px;margin:0}}
.badge{{background:#00B0F0;color:#04253d;padding:8px 20px;border-radius:6px;font-size:26px;font-weight:700}}
.wrap{{padding:30px 48px}}
img{{background:#fff;border-radius:8px;width:100%}}
.alert{{margin:26px 48px 0;border-left:10px solid #F85149;background:#2D1416;padding:20px 28px;
font-size:32px;color:#FFD7D5;font-weight:700}}
.foot{{padding:20px 48px 30px;color:#9FC4E8;font-size:24px;line-height:1.7}}
</style></head><body>
<div class="bar"><h2>06 D3 解释蒸馏：对冻结教师 catr_RA 的代理树解释（4 折保真度）</h2>
<span class="badge">证据状态：已完成 · 已生成工件展示</span></div>
<div class="wrap"><img src="{(FIGDIR / 'fig03_d3_fidelity.png').as_uri()}"></div>
<div class="alert">解释保真度 ≠ 收益预测能力：D3 解释的是被冻结教师模型的决策近似，不构成新的收益预测或交易策略证明。</div>
<div class="foot">证据 E06：temporal_fidelity_summary.csv · 规则树/特征重要度/折内解释树（教师拟合 R²、Pearson、日度排序相关、Top Decile 重叠、时间后移保真度）。</div>
</body></html>""", encoding="utf-8")
    out["d3"] = d3

    # v2 协议 + 成本边界: 直接内嵌真实文件原文节选
    proto_file = ROOT / "profiles" / "pku_certalpha" / "factor_lab_validation_protocol_v2.json"
    try:
        raw = proto_file.read_text(encoding="utf-8")
        head = "\n".join(raw.splitlines()[:46])
    except Exception as e:
        head = f"(协议文件读取失败: {e})"
    cost_file = ROOT / "docs" / "成本模型v2_完善报告_20261010.md"
    try:
        cost_lines = [ln for ln in cost_file.read_text(encoding="utf-8").splitlines()
                      if ln.strip()][:14]
        cost_txt = "\n".join(cost_lines)
    except Exception as e:
        cost_txt = f"(成本文档读取失败: {e})"
    import html as _h
    proto = SCENES / "view_proto.html"
    proto.write_text(f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{margin:0;background:#0B1F3A;font-family:'Microsoft YaHei',sans-serif;color:#fff}}
.bar{{display:flex;justify-content:space-between;align-items:center;padding:22px 48px;
border-bottom:2px solid #00B0F0}}
.bar h2{{font-size:40px;margin:0}}
.badge{{background:#F0B429;color:#3B2A00;padding:8px 20px;border-radius:6px;font-size:26px;font-weight:700}}
.cols{{display:flex;gap:30px;padding:28px 48px}}
pre{{background:#061428;border:1px solid #1E3A5F;border-radius:8px;padding:20px;
font-size:19px;line-height:1.55;white-space:pre-wrap;width:48%;max-height:640px;overflow:auto;color:#C9E3FA}}
.box{{width:48%}}
h3{{color:#7FB3D5;font-size:28px;margin:0 0 14px}}
.alert{{margin:0 48px;border-left:10px solid #F0B429;background:#2A2107;padding:16px 26px;
font-size:27px;color:#FFE7AE}}
</style></head><body>
<div class="bar"><h2>07 智能搜索 A/B/C/D 对照协议 与 成本/可交易性边界</h2>
<span class="badge">证据状态：工程已就绪 · 效果待验证</span></div>
<div class="cols">
<pre>{_h.escape(head)}</pre>
<div class="box"><h3>成本模型v2_完善报告（原文开头）</h3><pre>{_h.escape(cost_txt)}</pre></div>
</div>
<div class="alert">协议与运行入口已具备；正式多种子比较尚未完成 —— 不主张 Bandit/TPE 优于随机搜索。成本与交易约束为研究级，非生产级真实成交仿真。</div>
</body></html>""", encoding="utf-8")
    out["proto"] = proto
    return out


def main() -> int:
    wrappers = make_wrappers()
    cards = {
        "00_open": write_card(
            "00_open",
            "AI 因子生成，如何避免变成无约束试错？",
            "把经济证据、因子表达式、验证闸门、模型解释与审计台账连成一条可回放的研究流水线。",
            '<div class="chain">论文证据 → 经济假设 → 因子公式 → 验证闸门 → 模型冻结 → 可读规则 → 证据台账</div>'
            '<div class="tag">摸鱼大队｜ai挖掘因子 · 研究工作台实操录制（真实站点 http://127.0.0.1:8600）</div>'),
        "c_evidence": write_card("c_evidence", "01 真实操作一：从证据开始，而不是从公式开始",
                                 "RAG 文章库 · 来源链接 · 引用片段 · 可信等级 · 经济机制与可证伪假设",
                                 '<div class="tag">证据状态：已完成（来源卡 + 七步假设模板）</div>'),
        "c_hyp": write_card("c_hyp", "02 真实操作二：七步可证伪假设",
                            "机制 → 假设 → 变量 → 表达式 → 失效场景 → 验证口径 → 来源等级",
                            '<div class="tag">证据状态：已完成（结构化约束降低无依据输出）</div>'),
        "c_pre": write_card("c_pre", "03 真实操作三：单轮一次的可控预筛",
                            "必须“名称：因子名”才可发起 · 通过不自动 confirm · 拒绝原因进台账",
                            '<div class="tag">证据状态：已完成（单轮限额、明确命名、拒绝留痕）</div>'),
        "c_life": write_card("c_life", "04 人工确认与候选生命周期",
                             "假设 → 公式 → 静态检查 → 预筛 → 确认申请 → 确认 → 外样本 → 组合",
                             '<div class="tag">证据状态：已完成（结论升级权保留给研究员）</div>'),
        "c_d2": write_card("c_d2", "05 D2 模型冻结：从一次判断变成可回放的证据链",
                           "10 个模型/特征组组合 · 4 折 OOF · 872 个 OOF 日期 · 冻结 catr_RA · 保留 lgbmr 负结果",
                           '<div class="tag">证据状态：已完成（model_freeze.json + SHA256）</div>'),
        "c_d3": write_card("c_d3", "06 D3 解释蒸馏：让教师模型的行为可被阅读",
                           "受约束代理树 → 规则 / 特征重要度 / 折内保真度（R²、Pearson、排序相关、Top Decile 重叠、时间后移）",
                           '<div class="tag">证据状态：已完成（解释保真度 ≠ 收益预测能力）</div>'),
        "c_proto": write_card("c_proto", "07 智能搜索协议与成本边界",
                              "A 随机 / B 启发式 / C TPE / D Bandit · 16 seeds × 4 folds · 负对照 → select → outer → bootstrap",
                              '<div class="tag">证据状态：工程已就绪 · 效果待验证（不假装已经赢）</div>'),
        "99_end": write_card("99_end", "让每个因子都有来处、去处与可复查的判断。",
                             "来源可追溯 · 过程可约束 · 结论可反证。",
                             '<div class="chain">已完成：D2 冻结 / D3 蒸馏 / 网页交互防护 / 证据卡片　｜　工程已就绪：智能搜索对照协议　｜　待验证：多种子正式 campaign、组合净收益增量</div>'
                             '<div class="tag">摸鱼大队｜ai挖掘因子</div>'),
    }

    with sync_playwright() as pw:
        def mk():
            return pw.chromium.launch(headless=True)

        def card_scene(name: str, secs: float = 3.2):
            _, pg, end = new_scene(mk, name)
            pg.goto(cards[name].as_uri(), timeout=20000)
            wait(pg, secs)
            end(f"{name}.png")

        def site_scene(name: str):
            _, pg, end = new_scene(mk, name)
            pg.goto(BASE, timeout=30000)
            wait(pg, 3)
            return pg, end

        # ── 1 标题 ──
        card_scene("00_open", 4.0)

        # ── 2 首页总览 ──
        pg, end = site_scene("01_home")
        try:
            for nav in ["AI 对话", "因子实验室", "历史结果", "RAG 文章库"]:
                pg.get_by_role("button", name=nav).first.hover()
                wait(pg, 0.8)
        except Exception:
            pass
        wait(pg, 3)
        end("01_home.png")

        # ── 3 章卡: 证据 ──
        card_scene("c_evidence")

        # ── 4 RAG 证据卡 ──
        pg, end = site_scene("02_rag")
        ok = False
        try:
            pg.get_by_role("button", name="RAG 文章库").first.click(timeout=8000)
            wait(pg, 3)
            try:
                pg.get_by_role("button", name="爬取摄入").first.click(timeout=4000)
                wait(pg, 2)
            except Exception:
                pass
            # 打开第一篇论文条目详情
            items = pg.locator("main li, main [role=button], main article, main tr")
            for sel in ["text=爬取摄入", "main li", "main tr"]:
                try:
                    pg.locator(sel).first.click(timeout=3000)
                    ok = True
                    break
                except Exception:
                    continue
            wait(pg, 3.5)
        except Exception as e:
            print(f"[rag-fail] {e}", flush=True)
        wait(pg, 3)
        print(f"[rag] detail_opened={ok}", flush=True)
        end("02_rag.png")

        # ── 5 章卡: 七步假设 ──
        card_scene("c_hyp")

        # ── 6 对话: 七步假设(真实 LLM) ──
        pg, end = site_scene("03_chat_hyp")
        try:
            pg.get_by_role("button", name="AI 对话").first.click()
            wait(pg, 2)
            try:
                pg.get_by_role("button", name="新建对话").click(timeout=5000)
                wait(pg, 2)
            except Exception:
                pass
            ask(pg,
                "请围绕『盈余公告后漂移（PEAD）』这个市场异象，从 RAG 知识库检索证据，"
                "按七步模板给出一个可证伪假设：① 经济机制 ② 可证伪假设 ③ 可观测变量 "
                "④ 因子表达式（用反引号给出，算子限 rank/ts_mean/ts_std/ts_delta/delay/corr）"
                " ⑤ 已知失效场景 ⑥ 验证口径 ⑦ 证据来源与可信等级。先不要调用工具。",
                wait_s=420)
            wait(pg, 3)
        except Exception as e:
            print(f"[err] 03_chat_hyp: {e}", flush=True)
        end("03_chat_hyp.png")

        # ── 7 章卡: 单轮预筛 ──
        card_scene("c_pre")

        # ── 8 对话: 名称→单轮预筛(真实 mine_factor) ──
        n_before = len(hist_rows())
        pg, end = site_scene("04_chat_pre")
        try:
            pg.get_by_role("button", name="AI 对话").first.click()
            wait(pg, 2)
            ask(pg,
                "名称：公告后漂移平滑。请调用 mine_factor 对该候选执行一次 prescreen 预筛"
                "（本轮只做这一次预筛，不要进入 confirm），完成后报告 RankIC、ICIR、覆盖率、"
                "换手，以及通过或拒绝的原因与协议指纹。",
                wait_s=600)
        except Exception as e:
            print(f"[err] 04_chat_pre: {e}", flush=True)
        wait(pg, 4)
        n_after = len(hist_rows())
        newest = hist_rows()[:1]
        print(f"[verify] history rows {n_before}->{n_after}; newest={json.dumps(newest, ensure_ascii=False)[:300]}",
              flush=True)
        end("04_chat_pre.png")

        # ── 9 章卡: 生命周期 ──
        card_scene("c_life")

        # ── 10 因子实验室: 验证路径/状态 ──
        pg, end = site_scene("05_lab")
        try:
            pg.get_by_role("button", name="因子实验室").first.click()
            wait(pg, 4)
            pg.locator("text=03 样本外回测").first.scroll_into_view_if_needed(timeout=4000)
            wait(pg, 3)
        except Exception as e:
            print(f"[err] 05_lab: {e}", flush=True)
        end("05_lab.png")

        # ── 11 历史结果: 拒绝留痕 ──
        pg, end = site_scene("06_history")
        try:
            pg.get_by_role("button", name="历史结果").first.click()
        except Exception as e:
            print(f"[err] 06_history nav: {e}", flush=True)
        t0 = time.time()
        rows = 0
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
        try:
            pg.locator("table tbody tr").first.click(timeout=5000)
            wait(pg, 3.5)
        except Exception:
            pass
        wait(pg, 3)
        end("06_history.png")

        # ── 12 章卡: D2 ──
        card_scene("c_d2")

        # ── 13 D2 工件展示 ──
        _, pg, end = new_scene(mk, "07_d2")
        pg.goto(wrappers["d2"].as_uri(), timeout=20000)
        wait(pg, 12)
        end("07_d2.png")

        # ── 14 章卡: D3 ──
        card_scene("c_d3")

        # ── 15 D3 工件展示 ──
        _, pg, end = new_scene(mk, "08_d3")
        pg.goto(wrappers["d3"].as_uri(), timeout=20000)
        wait(pg, 11)
        end("08_d3.png")

        # ── 16 章卡: 协议与边界 ──
        card_scene("c_proto")

        # ── 17 v2 协议 + 成本边界(真实文件原文) ──
        _, pg, end = new_scene(mk, "09_proto")
        pg.goto(wrappers["proto"].as_uri(), timeout=20000)
        wait(pg, 12)
        end("09_proto.png")

        # ── 18 结尾卡 ──
        card_scene("99_end", 4.5)

    (OUT / "timings.json").write_text(
        json.dumps(TIMINGS, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(t["dur"] for t in TIMINGS)
    print(f"[done] scenes={len(TIMINGS)} raw_total={total:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
