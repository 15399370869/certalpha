# -*- coding: utf-8 -*-
"""复赛运行视频 v3 合成 — 按 2026-10-12 审校意见改版的场景编排。

与 v2 的差异(审校裁定):
  · 删除后半段静态连播: c_d2/07_d2全片/c_d3/08_d3全片/c_proto/09_proto → 仅保留
    07_d2/08_d3 各 3.5s 作"已生成工件入口闪回"(07_d2 从第 1.2s 起裁, 跳过开页)
  · 新增: c_gate 章卡 + 07_gate 真实操作(静态检查区→未命名拦截→相似公式回查)
  · 新标题卡 00_open(开场不提 D2/D3/OOF)、新结尾卡 99_end(审校指定文案)
  · 06_history 重录(统计卡 247 行, 与对话引用一致)
  · 快放三处, 速度目标见 SPEED_TARGET; 字幕中的倍数/真实耗时由实测动态生成

场景来源: submission_assets_v3/03_video/clips 优先, 缺件回退
submission_assets_v2/03_video/clips(前段 9 个站点场景复用 v2 录像)。

用法: ./.venv/Scripts/python.exe -u scripts/build_comp_video_v3.py
输出: submission_assets_v3/03_video/复赛运行视频_v3.mp4
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission_assets_v3" / "03_video"
V2 = ROOT / "submission_assets_v2" / "03_video"
CLIPS3 = OUT / "clips"
CLIPS2 = V2 / "clips"
SEGS = OUT / "segments"
SEGS.mkdir(exist_ok=True)

ORDER = ["00_open", "01_home", "c_evidence", "02_rag", "c_hyp", "03_chat_hyp",
         "c_pre", "04_chat_pre", "c_life", "05_lab", "06_history",
         "c_gate", "07_gate", "07_d2", "08_d3", "99_end"]

# 场景名 → 输出目标秒数(仅列需要快放的场景)
SPEED_TARGET = {"03_chat_hyp": 52.0, "04_chat_pre": 48.0, "07_gate": 44.0}
# 场景名 → (起裁秒, 时长秒) 裁剪(工件入口闪回)
TRIM = {"07_d2": (1.2, 2.3), "08_d3": (1.2, 2.3)}  # 合计 4.6s ≤5s 且 <2%(审校: D2/D3 静态汇报 0-5秒, 不超过2%)


def narr(speed: dict) -> dict[str, list[str]]:
    """speed: 实测 {scene: {"raw_s","out_s","speedup"}} → 字幕倍数如实动态生成。"""
    def sp(name: str) -> str:
        d = speed.get(name)
        return f"约 {d['speedup']:.1f} 倍" if d else "原速"

    def raws(name: str) -> str:
        d = speed.get(name)
        return f"{d['raw_s']:.0f} 秒" if d else "0 秒"

    return {
        "00_open": ["ai挖掘因子工作台——一次从证据到预筛的可审计研究演示。",
                    "本片为研究工作台真实操作录制（本地站点 127.0.0.1:8600）。"],
        "01_home": ["ai挖掘因子不是让模型直接给出买卖公式，而是把经济证据、因子表达式、",
                    "验证闸门、模型解释与审计台账连接成一条可回放的研究流水线。"],
        "c_evidence": ["第一步：从证据开始，而不是从公式开始。"],
        "02_rag": ["RAG 文章库保留来源链接、引用片段与 PDF 原件：296 篇文档、174 份原件可回查。",
                   "屏幕角标：已完成——来源卡 + 七步假设模板。"],
        "c_hyp": ["第二步：把模型输出约束为七步可证伪假设。"],
        "03_chat_hyp": ["系统要求先给出经济机制与可证伪假设，再进入变量与公式层；",
                        "模型输出不被当作投资结论，而是被约束为可验证的研究假设。",
                        "经济来源支持研究假设，不直接构成投资结论。",
                        f"（AI 回合快放{sp('03_chat_hyp')}，真实耗时 {raws('03_chat_hyp')}）"],
        "c_pre": ["第三步：单轮一次的可控预筛——必须先写“名称：因子名”。"],
        "04_chat_pre": ["预筛是候选筛查，不是最终有效性认定；每轮只允许一次真实预筛。",
                        "本轮真实预筛 1/1：结果为拒绝——|RankIC|=0.0149<0.02、ICIR 不达标。",
                        f"系统不会因对话连续输出而重复消耗回测预算。（快放{sp('04_chat_pre')}，真实耗时 {raws('04_chat_pre')}）"],
        "c_life": ["第四步：预筛通过也不会自动进入确认——结论升级权保留给研究员。"],
        "05_lab": ["因子实验室把每一步留成证据：01 表达式检查、02 机制证据、03 样本外回测；",
                   "候选有状态、可拒绝。"],
        "06_history": ["历史台账保留拒绝原因、协议指纹与完整指标：",
                       "|RankIC|=0.0149<0.02、ICIR=-0.077<0.3；失败不被隐藏。"],
        "c_gate": ["第五步：异常提示与授权边界——未命名不能运行，严格确认需当条消息明确授权。"],
        "07_gate": ["表达式检查与去重留痕：白名单算子、canonical 化、相同表达式历史回查；",
                    "生命周期如实展示：规范化就绪 → 静态检查已留痕 → 预筛拒绝（|RankIC|=0.0149<0.02）；",
                    "严格确认停在“待执行”——预筛通过不会自动晋级，需用户在新一轮明确授权。",
                    "未命名的真实请求被命名纪律拦截；相似公式提示按算子 Jaccard 给出历史同类。",
                    f"（本段快放{sp('07_gate')}，真实耗时 {raws('07_gate')}）"],
        "07_d2": ["模型冻结等已生成工件统一存档，供研究员和评审回查——"],
        "08_d3": ["细节见项目说明与技术证据索引。（历史工件回放 · 已生成工件展示）"],
        "99_end": ["系统可生成受约束候选、执行一次受控预筛、保留拒绝原因和证据工件。",
                   "正式确认、外样本和组合决策仍由研究流程与用户授权控制。",
                   "来源可追溯 · 过程可约束 · 结论可反证。"],
    }


def sh(args: list[str]) -> None:
    r = subprocess.run(args, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print("CMD FAIL:", " ".join(args[:8]), "\n", (r.stderr or "")[-1500:], flush=True)
        sys.exit(1)


def probe(p: Path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(p)],
        capture_output=True, text=True)
    return float(r.stdout.strip())


def load_timings() -> dict[str, dict]:
    t: dict[str, dict] = {}
    for f in (V2 / "timings.json", OUT / "timings.json"):
        if f.exists():
            for rec in json.loads(f.read_text(encoding="utf-8")):
                t[rec["scene"]] = rec  # v3 覆盖 v2
    return t


def main() -> int:
    timings = load_timings()
    missing = [n for n in ORDER if n not in timings]
    if missing:
        print(f"[miss] timings 缺场景: {missing}", flush=True)
        return 1

    # ── 1. 各场景统一编码(1920x1080 / 25fps / x264): 裁剪 + 快放 ──
    seg_dur: dict[str, float] = {}
    for name in ORDER:
        src_dir = CLIPS3 / name
        webms = sorted(src_dir.glob("*.webm"), key=os.path.getmtime) if src_dir.is_dir() else []
        if not webms:
            webms = sorted((CLIPS2 / name).glob("*.webm"), key=os.path.getmtime)
        if not webms:
            print(f"[miss] no clip for {name}", flush=True)
            return 1
        src = webms[-1]
        dst = SEGS / f"{name}.mp4"
        raw = timings[name]["dur"]
        vf = ("scale=1920:1080:force_original_aspect_ratio=decrease,"
              "pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1")
        pre = []
        if name in SPEED_TARGET:
            factor = raw / SPEED_TARGET[name]
            vf = f"setpts=PTS/{factor:.5f}," + vf
        if name in TRIM:
            ss, dur = TRIM[name]
            pre = ["-ss", f"{ss}", "-t", f"{dur}"]
        sh(["ffmpeg", "-y", "-i", str(src), *pre, "-vf", vf, "-r", "25",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-pix_fmt", "yuv420p", "-an", str(dst)])
        seg_dur[name] = probe(dst)
        print(f"[seg] {name}: raw={raw:.1f}s -> out={seg_dur[name]:.1f}s", flush=True)

    # ── 2. 拼接 ──
    concat_txt = OUT / "concat.txt"
    concat_txt.write_text(
        "".join(f"file 'segments/{n}.mp4'\n" for n in ORDER), encoding="utf-8")
    no_subs = OUT / "final_noSubs.mp4"
    sh(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c", "copy", str(no_subs)])
    total = probe(no_subs)
    print(f"[concat] total={total:.1f}s ({total/60:.0f}分{total%60:.0f}秒)", flush=True)

    # 快放实测(用编码后时长算真实倍数, 字幕倍数来自这里)
    speed: dict[str, dict] = {}
    for n in SPEED_TARGET:
        if n in seg_dur and seg_dur[n] > 0:
            speed[n] = {"raw_s": timings[n]["dur"], "out_s": round(seg_dur[n], 1),
                        "speedup": round(timings[n]["dur"] / seg_dur[n], 2)}
    NARRATION = narr(speed)

    # ── 3. 生成 SRT(按各段实际输出时长排布) ──
    def ts(x: float) -> str:
        h = int(x // 3600); m = int(x % 3600 // 60); s = int(x % 60)
        ms = int(round((x - int(x)) * 1000))
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    lines_srt, idx, t_cursor = [], 0, 0.0
    for name in ORDER:
        dur = seg_dur[name]
        texts = NARRATION[name]
        per = dur / len(texts)
        for i, txt in enumerate(texts):
            idx += 1
            st = t_cursor + i * per
            en = t_cursor + (i + 1) * per - 0.08
            lines_srt += [str(idx), f"{ts(st)} --> {ts(en)}", txt, ""]
        t_cursor += dur
    srt = OUT / "subs.srt"
    srt.write_text("\n".join(lines_srt), encoding="utf-8")

    # ── 4. 燃字幕 ──
    final = OUT / "复赛运行视频_v3.mp4"
    style = ("FontName=Microsoft YaHei,FontSize=11,Bold=0,PrimaryColour=&H00FFFFFF,"
             "OutlineColour=&H88000000,BackColour=&H60000000,BorderStyle=1,Outline=1.2,"
             "Shadow=0.6,Alignment=2,MarginV=22")
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", "final_noSubs.mp4",
         "-vf", f"subtitles=subs.srt:force_style='{style}'",
         "-c:v", "libx264", "-preset", "medium", "-crf", "20",
         "-pix_fmt", "yuv420p", "-an", str(final.name)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=str(OUT))
    if r.returncode != 0:
        print("SUB FAIL:", (r.stderr or "")[-1500:], flush=True)
        return 1
    dur_f = probe(final)
    print(f"[final] {final} dur={dur_f:.1f}s ({int(dur_f//60)}分{int(dur_f%60)}秒)", flush=True)

    raw_total = sum(timings[n]["dur"] for n in ORDER)
    speed_log = {"per_scene": speed,
                 "trim": {k: {"skip_s": v[0], "dur_s": v[1]} for k, v in TRIM.items()},
                 "raw_total_s": round(raw_total, 1),
                 "final_s": round(dur_f, 1),
                 "scenes": len(ORDER)}
    (OUT / "speed_log.json").write_text(
        json.dumps(speed_log, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[speed]", json.dumps(speed, ensure_ascii=False), flush=True)
    print(f"[raw_total] {raw_total:.1f}s", flush=True)
    if not (210.0 <= dur_f <= 270.0):
        print(f"[WARN] 成片 {dur_f:.1f}s 不在审校窗口 210–270s 内!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
