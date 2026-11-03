# -*- coding: utf-8 -*-
"""复赛运行视频 v2 合成: 场景片段 → 统一编码 → 加速(如实标注) → 拼接 → 燃字幕。

用法: ./.venv/Scripts/python.exe -u scripts/build_comp_video_v2.py
输入: submission_assets_v2/03_video/{clips,timings.json}
输出: submission_assets_v2/03_video/复赛运行视频_v2.mp4 (+ segments/, final_noSubs.mp4)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission_assets_v2" / "03_video"
CLIPS = OUT / "clips"
SEGS = OUT / "segments"
SEGS.mkdir(exist_ok=True)

ORDER = ["00_open", "01_home", "c_evidence", "02_rag", "c_hyp", "03_chat_hyp",
         "c_pre", "04_chat_pre", "c_life", "05_lab", "06_history",
         "c_d2", "07_d2", "c_d3", "08_d3", "c_proto", "09_proto", "99_end"]

# 场景名 → 输出目标秒数(仅列需要快放的场景)
SPEED_TARGET = {"03_chat_hyp": 76.0, "04_chat_pre": 78.0}

# 旁白字幕(依据《第二版运行视频提示词》文本)
NARRATION: dict[str, list[str]] = {
    "00_open": ["AI 因子生成，如何避免变成无约束试错？",
                "本片为研究工作台真实操作录制（本地站点 127.0.0.1:8600）。"],
    "01_home": ["ai挖掘因子不是让模型直接给出买卖公式，而是把经济证据、因子表达式、",
                "验证闸门、模型解释与审计台账连接成一条可回放的研究流水线。"],
    "c_evidence": ["第一步：从证据开始，而不是从公式开始。"],
    "02_rag": ["RAG 文章库保留来源链接、引用片段与 PDF 原件：296 篇文档、174 份原件可回查。",
               "屏幕角标：已完成——来源卡 + 七步假设模板。"],
    "c_hyp": ["第二步：把模型输出约束为七步可证伪假设。"],
    "03_chat_hyp": ["系统要求先给出经济机制与可证伪假设，再进入变量与公式层；",
                    "模型输出不被当作投资结论，而是被约束为可验证的研究假设。",
                    "（AI 回合快放约 1.8 倍，真实耗时 134 秒）"],
    "c_pre": ["第三步：单轮一次的可控预筛——必须先写“名称：因子名”。"],
    "04_chat_pre": ["预筛是候选筛查，不是最终有效性认定；每轮只允许一次真实预筛。",
                    "本轮真实预筛 1/1：结果为拒绝——|RankIC|=0.0149<0.02、ICIR 不达标。",
                    "系统不会因对话连续输出而重复消耗回测预算。（快放约 1.5 倍，真实耗时 110 秒）"],
    "c_life": ["第四步：预筛通过也不会自动进入确认——结论升级权保留给研究员。"],
    "05_lab": ["因子实验室把每一步留成证据：01 表达式检查、02 机制证据、03 样本外回测；",
               "候选有状态、可拒绝。"],
    "06_history": ["历史台账保留拒绝原因、协议指纹与完整指标：",
                   "|RankIC|=0.0149<0.02、ICIR=-0.077<0.3；失败不被隐藏。"],
    "c_d2": ["第五步：D2 模型冻结——模型选择从一次判断变成可回放的证据链。"],
    "07_d2": ["10 个模型/特征组在统一 OOF 口径下比较：4 折 OOF、872 个 OOF 日期；",
              "冻结 catr_RA，lgbmr 两臂为负、被保留并淘汰。",
              "本页证明选择过程可比较、可复查，不证明未来交易收益。（已生成工件展示）"],
    "c_d3": ["第六步：D3 解释蒸馏——把教师模型的行为变成可读规则。"],
    "08_d3": ["4 折代理树保真度：教师拟合 R²、Pearson、日度排序相关、Top Decile 重叠、时间后移。",
              "解释保真度不等于收益预测能力。（已生成工件展示）"],
    "c_proto": ["第七步：智能搜索协议与成本边界——如实标注状态。"],
    "09_proto": ["A/B/C/D 对照协议与运行入口已具备，正式多种子比较尚未完成：",
                 "工程已就绪、效果待验证，不主张 Bandit/TPE 优于随机搜索；",
                 "成本与交易约束为研究级，非生产级真实成交仿真。"],
    "99_end": ["让每个因子都有来处、去处与可复查的判断。",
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


def main() -> int:
    timings = {t["scene"]: t for t in
               json.loads((OUT / "timings.json").read_text(encoding="utf-8"))}

    # ── 1. 各场景统一编码(1920x1080 / 25fps / x264), 需要的做 setpts 加速 ──
    seg_dur: dict[str, float] = {}
    for name in ORDER:
        clip_dir = CLIPS / name
        webms = sorted(clip_dir.glob("*.webm"))
        if not webms:
            print(f"[miss] no clip for {name}", flush=True)
            return 1
        src = webms[-1]
        dst = SEGS / f"{name}.mp4"
        raw = timings[name]["dur"]
        vf = ("scale=1920:1080:force_original_aspect_ratio=decrease,"
              "pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1")
        if name in SPEED_TARGET:
            factor = raw / SPEED_TARGET[name]
            vf = f"setpts=PTS/{factor:.5f}," + vf
        sh(["ffmpeg", "-y", "-i", str(src), "-vf", vf, "-r", "25",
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
    final = OUT / "复赛运行视频_v2.mp4"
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

    # 快放参数如实登记(供 README/材料引用)
    speed_log = {n: {"raw_s": timings[n]["dur"], "out_s": round(seg_dur[n], 1),
                     "speedup": round(timings[n]["dur"] / seg_dur[n], 2)}
                 for n in SPEED_TARGET}
    (OUT / "speed_log.json").write_text(
        json.dumps({"per_scene": speed_log, "raw_total_s":
                    round(sum(t["dur"] for t in timings.values()), 1),
                    "final_s": round(dur_f, 1)}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print("[speed]", json.dumps(speed_log, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
