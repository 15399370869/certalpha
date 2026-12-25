# -*- coding: utf-8 -*-
"""复赛运行视频 v4 合成 — 方案A 评审论证链全量版（2026-10-12 裁定）。

结构: 6 章 + MP4 章节标记 + TTS 人声旁白(gTTS) + 关键词烧录字幕
  01问题 / 02方法 / 03证据假设 / 04真实运行 / 05验证与边界 / 06可操作性
素材:
  · submission_assets_v3/03_video/segments/*.mp4 —— v3 干净分段(无字幕)
  · submission_assets_v4/03_video/clips/03_src/*.webm —— 真检索重录(来源卡+七步)
  · submission_assets_v4/03_video/clips/deploy/beat_home.webm + scratch/deploy_take4.mp4 —— 部署实录
  · submission_assets_v4/03_video/cards/*.png —— 过场/内容卡
  · submission_assets_v4/03_video/narration/*.mp3 —— 人声旁白
硬约束: 总长 210–270s(3:30–4:30); 码率 8 Mbps 两遍; 章节 6 段;
  D2/D3 工件闪回合计 ≤4.6s 且 <2%; 无白帧(逐 0.5s 扫描)。

用法: cd certalpha && ./.venv/Scripts/python.exe -u scripts/build_comp_video_v4.py
输出: submission_assets_v4/03_video/复赛运行视频_v4.mp4 (+ chapters.txt / speed_log.json)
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


import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "submission_assets_v3" / "03_video"
V4 = ROOT / "submission_assets_v4" / "03_video"
SEGS = V4 / "segments4"
CARDS = V4 / "cards"
NARR = V4 / "narration"
SCRATCH = Path(os.environ.get("HERMES_SCRATCH",
                              _ca_path('CERTALPHA_USER_ROOT', r"\AppData\Local\hermes\cache\scratch")))
DEPLOY_TAKE = SCRATCH / "deploy_take6.mp4"
SEGS.mkdir(exist_ok=True)

# ── 章节顺序(重排: 07_gate 归 04 真实运行) ──
ORDER = [
    "00_open", "c01", "s_problem",
    "c02", "s_method", "s_boundary",
    "c03", "02_rag", "03_src",
    "c04", "04_chat_pre", "z_reason", "c_gate", "07_gate",
    "c05", "05_lab", "06_history", "s_evidence", "07_d2", "08_d3",
    "c06", "deploy", "99_end",
]
CHAPTERS = [  # (标题, 起始场景)
    ("01 问题", "00_open"), ("02 方法", "c02"), ("03 证据假设", "c03"),
    ("04 真实运行", "c04"), ("05 验证与边界", "c05"), ("06 可操作性", "c06"),
]
DUR = {  # 场景时长(旁白超长时 build 内 atempo 压回)
    "00_open": 3.6, "c01": 3.2, "s_problem": 12.0,
    "c02": 3.2, "s_method": 12.5, "s_boundary": 14.5,
    "c03": 3.2, "02_rag": 10.5, "03_src": 26.0,
    "c04": 3.2, "04_chat_pre": 22.0, "z_reason": 6.5, "c_gate": 6.2, "07_gate": 14.0,
    "c05": 3.2, "05_lab": 9.5, "06_history": 9.0, "s_evidence": 13.5,
    "07_d2": 2.2, "08_d3": 2.2,
    "c06": 3.2, "deploy": 21.3, "99_end": 12.5,
}
CARDS_PNG = ["c01", "c02", "c03", "c04", "c05", "c06",
             "s_problem", "s_method", "s_boundary", "s_evidence", "99_end"]

# 常驻数据状态条(评审要求: 环境/数据/是否真实预筛/是否可作效果结论)
STATUS = {
    "default": ["环境: 本地站点 127.0.0.1:8600 · 演示模式(合成面板)",
                "本段预筛=真实执行 · 结果仅验证流程, 不作效果结论"],
    "02_rag": ["环境: 本地站点 127.0.0.1:8600 · RAG 文章库(离线文档)",
               "检索不消耗预筛预算 · 来源链接可回查"],
    "03_src": ["环境: 本地站点 127.0.0.1:8600 · 真检索实录",
               "RAG 检索不消耗预筛预算 · 不碰 247 条台账"],
    "deploy": ["环境: 离线演示包 · 本地 localhost:8600",
               "自检通过 · 预筛 demo=true(合成面板) · 不代表市场收益"],
}
# 快放计时卡(真实耗时实测)
PILL = {
    "03_src": "真检索实录 · 真实 300 秒 → 26 秒",
    "04_chat_pre": "真实 110 秒 → 22 秒 · 快放约 5×",
    "07_gate": "真实 71 秒 → 14 秒 · 快放约 5×",
    "deploy": "四步真实运行 30 秒 → 播放 21 秒",
}
# 烧录关键词字幕(8–16 字; 人声旁白走音轨, 字幕只留关键词)
SUBS = {
    "00_open": "从证据到预筛 · 可审计研究演示",
    "c01": "01 问题",
    "s_problem": "试错烧预算 · 调参过拟合 · 故事代替证据",
    "c02": "02 方法",
    "s_method": "大模型只出候选 · 闸门全自研",
    "s_boundary": "外部 LLM 出候选 · 自研层判定留痕",
    "c03": "03 证据假设",
    "02_rag": "296 篇文档 · 174 份原件 · 链接可回查",
    "03_src": "真检索来源卡 → 七步可证伪假设",
    "c04": "04 真实运行",
    "04_chat_pre": "单轮一次预筛 · 本轮结果: 拒绝",
    "z_reason": "拒绝原因当场写明 · 详情可回查",
    "c_gate": "异常拦截与授权边界",
    "07_gate": "未命名被拦截 · 确认停在待执行",
    "c05": "05 验证与边界",
    "05_lab": "每步留证据: 检查 · 机制 · 样本外",
    "06_history": "台账 247 条 · 失败同样留痕",
    "s_evidence": "冻结结果 + 失败案例 + 不能宣称",
    "07_d2": "历史工件回放 · 已生成工件展示",
    "08_d3": "历史工件回放 · 已生成工件展示",
    "c06": "06 可操作性",
    "deploy": "四步部署 · self_check 通过 · demo=true",
    "99_end": "受约束的生成 · 可回查的证据",
}

# ── 每场景的视频切片: [(源, ss, 源秒, 出秒, 可选zoom区域)] ──
SRC03 = V4 / "clips" / "03_src"
webm03 = sorted(SRC03.glob("*.webm"), key=os.path.getmtime)[-1]
# 03_src 真检索: 段1 来源卡出现(112s 起) + 局部放大 + 段2 七步终稿(288s 起)
ZOOM_CARD1 = (0.20, 0.36, 0.62, 0.62)  # x,y,w,h(比例); w≈h 保持16:9裁切不变形
CUTS = {
    "00_open": [(str(V3 / "segments" / "00_open.mp4"), 0.0, 3.6, 3.6, None)],
    "02_rag": [(str(V3 / "segments" / "02_rag.mp4"), 4.0, 10.5, 10.5, None)],
    "03_src": [
        (str(webm03), 112.0, 8.0, 7.0, None),
        (str(webm03), 120.0, 3.0, 2.6, ZOOM_CARD1),
        (str(webm03), 123.0, 5.0, 4.4, None),
        (str(webm03), 288.0, 12.0, 12.0, None),
    ],
    "04_chat_pre": [
        (str(V3 / "segments" / "04_chat_pre.mp4"), 0.0, 39.0, 15.1, None),
        (str(V3 / "segments" / "04_chat_pre.mp4"), 39.0, 6.9, 6.9, None),
    ],
    "z_reason": [(str(V3 / "segments" / "06_history.mp4"), 9.5, 6.5, 6.5, None)],
    "c_gate": [(str(V3 / "segments" / "c_gate.mp4"), 0.0, 6.2, 6.2, None)],
    "07_gate": [  # 视觉核验: 拦截语14-20.5s / 生命周期卡23-29.5s / 完成38-43.5s
        (str(V3 / "segments" / "07_gate.mp4"), 14.0, 6.5, 5.0, None),
        (str(V3 / "segments" / "07_gate.mp4"), 23.0, 6.5, 4.5, None),
        (str(V3 / "segments" / "07_gate.mp4"), 38.0, 5.5, 4.5, None),
    ],
    "05_lab": [(str(V3 / "segments" / "05_lab.mp4"), 2.9, 9.5, 9.5, None)],  # 内容4s起完整
    "06_history": [(str(V3 / "segments" / "06_history.mp4"), 0.5, 9.0, 9.0, None)],
    "07_d2": [(str(V3 / "segments" / "07_d2.mp4"), 1.2, 2.2, 2.2, None)],
    "08_d3": [(str(V3 / "segments" / "08_d3.mp4"), 1.2, 2.2, 2.2, None)],
    "deploy": [  # take6: T0=17:32:01.0; step 偏移: inst 6.7-12.1, start 14.1-17.0,
        #  demo 22.0-25.0, stop 34.0-35.7, 完成~36.5 (跳过 ping 静止段)
        (str(DEPLOY_TAKE), 2.0, 2.5, 2.5, None),         # 等待录制就绪(干净无刷屏)
        (str(DEPLOY_TAKE), 6.5, 5.8, 5.8, None),         # 标题+install+依赖自检
        (str(DEPLOY_TAKE), 14.0, 3.3, 3.3, None),        # start_workspace
        (str(V4 / "clips" / "deploy" / "beat_home.webm"), 0.0, 3.32, 3.32, None),  # 浏览器打开首页
        (str(DEPLOY_TAKE), 21.9, 3.3, 3.3, None),        # run_demo jsonl(demo=true)
        (str(DEPLOY_TAKE), 33.9, 3.1, 3.1, None),        # stop + 完成横幅
    ],
}


def sh(args: list[str], cwd: Path | None = None) -> None:
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", cwd=str(cwd) if cwd else None)
    if r.returncode != 0:
        print("CMD FAIL:", " ".join(map(str, args[:10])), "\n", (r.stderr or "")[-1800:], flush=True)
        sys.exit(1)


def probe(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nw=1:nk=1", str(p)], capture_output=True, text=True)
    return float(r.stdout.strip())


def drawtext(textfile: Path, *, font_size: int, color: str, x: str, y: str,
             box: bool = False, boxcolor: str = "black@0.55", line_spacing: int = 8) -> str:
    tf = Path(textfile).resolve().relative_to(Path.cwd()) if Path(textfile).resolve().is_relative_to(Path.cwd()) else Path(textfile)
    tf = str(tf).replace("\\", "/")  # 相对路径: 无盘符冒号 → 过滤器可解析
    f = f"textfile={tf}:fontfile='C\\:/Windows/Fonts/msyh.ttc':fontsize={font_size}" \
        f":fontcolor={color}:x={x}:y={y}:line_spacing={line_spacing}"
    if box:
        f += f":box=1:boxcolor={boxcolor}:boxborderw=14"
    return f"drawtext={f}"


def write_txt(s: str) -> Path:
    """drawtext 文本落盘到 ROOT/dt_cache — 相对路径(无盘符冒号)才能通过过滤器解析。"""
    d = ROOT / "dt_cache"
    d.mkdir(exist_ok=True)
    p = d / f"dt_{abs(hash(s)) & 0xffffffff:08x}.txt"
    p.write_text(s, encoding="utf-8")
    return p


def card_png(name: str) -> Path:
    return CARDS / ("99_end_v2.png" if name == "99_end" else f"{name}.png")


def encode_scene(name: str) -> float:
    dur = DUR[name]
    dst = SEGS / f"{name}.mp4"
    vf_common = ("scale=1920:1080:force_original_aspect_ratio=decrease,"
                 "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps=25")
    filters: list[str] = []

    if name in CARDS_PNG:
        png = card_png(name)
        # 卡片: 1.06 倍微推裁切(静态构图; 本 ffmpeg crop 无 eval 动画选项)
        filters.append(
            f"scale=1920*1.06:-1,crop=1920:1080:(iw-1920)/2:(ih-1080)/2,"
            f"{vf_common}")
        sh(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-t", f"{dur:.3f}",
            "-i", str(png), "-vf", ",".join(filters),
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-r", "25", "-an", str(dst)])
        return probe(dst)

    # 多切片拼接(片内变速/放大)
    pieces = CUTS[name]
    piece_files: list[Path] = []
    for i, (src, ss, src_dur, out_dur, zoom) in enumerate(pieces):
        p = SEGS / f"{name}_p{i}.mp4"
        k = src_dur / out_dur  # >1 加快
        vf = []
        if zoom:
            zx, zy, zw, zh = zoom
            vf.append(f"crop=iw*{zw:.3f}:ih*{zh:.3f}:iw*{zx:.3f}:ih*{zy:.3f}")
        vf.append(f"setpts=PTS/{k:.5f}")
        vf.append(vf_common)
        # 覆盖层只加在"整场景时间轴"上 → 片内不加, 由场景级二次编码统一加
        sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{ss:.3f}", "-t", f"{src_dur:.3f}",
            "-i", src, "-vf", ",".join(vf), "-c:v", "libx264", "-preset", "medium",
            "-crf", "18", "-pix_fmt", "yuv420p", "-r", "25", "-an", str(p)])
        piece_files.append(p)
    if len(piece_files) == 1:
        os.replace(piece_files[0], dst)
    else:
        ctxt = SEGS / f"{name}_concat.txt"
        ctxt.write_text("".join(f"file '{p.name}'\n" for p in piece_files), encoding="utf-8")
        sh(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
            "-i", str(ctxt), "-c", "copy", str(dst)])
    return probe(dst)


def add_overlays(name: str, src: Path, out: Path, dur: float) -> None:
    """状态条 + 计时卡(整场景级一次加)。"""
    fl = []
    if name in STATUS:
        st = STATUS[name]
    elif _is_realop(name):
        st = STATUS["default"]
    else:
        st = None
    if st:
        tf = write_txt("\n".join(st))
        fl.append(drawtext(tf, font_size=26, color="0xE8F1FA", x="36", y="30",
                           box=True, boxcolor="0x0B1F3A@0.82", line_spacing=10))
    if name in PILL:
        tf = write_txt(PILL[name])
        fl.append(drawtext(tf, font_size=30, color="0xFFE58F",
                           x="w-text_w-40", y="34", box=True, boxcolor="0x0B1F3A@0.88"))
    if not fl:
        sh(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-c:v", "libx264",
            "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-an", str(out)])
        return
    sh(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", ",".join(fl),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-an", str(out)])


def _is_realop(name: str) -> bool:
    return name in {"04_chat_pre", "z_reason", "05_lab", "06_history", "07_gate"}


def build_audio(starts: dict[str, float]) -> Path:
    """旁白 mp3 → (超长则 atempo) → 按场景起点延迟 → 混音 → 响度归一。"""
    ad = V4 / "narration_ad"
    ad.mkdir(exist_ok=True)
    inputs: list[str] = []
    filters: list[str] = []
    idx = 0
    for name in ORDER:
        mp3 = NARR / f"{name}.mp3"
        if not mp3.exists():
            continue
        ndur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                     "-of", "default=nw=1:nk=1", str(mp3)],
                                    capture_output=True, text=True).stdout.strip())
        target = DUR[name] - 0.35
        adj = ad / f"{name}.mp3"
        if ndur > target:
            tempo = min(1.6, ndur / max(target, 0.5))
            sh(["ffmpeg", "-y", "-v", "error", "-i", str(mp3),
                "-filter:a", f"atempo={tempo:.4f}", str(adj)])
            print(f"[audio] {name}: atempo {tempo:.2f} ({ndur:.1f}s → {target:.1f}s)", flush=True)
        else:
            adj = mp3
        inputs += ["-i", str(adj)]
        delay_ms = int(round(starts[name] * 1000))
        filters.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms}[a{idx}]")
        idx += 1
    mix = "".join(f"[a{i}]" for i in range(idx))  # amix 输入标签相邻, 不用 '+'
    fc = ";".join(filters) + f";{mix}amix=inputs={idx}:normalize=0," \
        "loudnorm=I=-16:TP=-1.5:LRA=11,apad[aout]"
    wav = V4 / "narration_mix.wav"
    sh(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", fc,
        "-map", "[aout]", "-t", f"{probe(V4 / 'video_novo.mp4'):.3f}", str(wav)])
    return wav


def main() -> int:
    # ── 0. 素材存在性 ──
    missing = []
    for name in ORDER:
        if name in CARDS_PNG:
            if not card_png(name).exists():
                missing.append(f"card:{name}")
        else:
            if name not in CUTS:
                missing.append(f"cuts:{name}")
            else:
                for c in CUTS[name]:
                    if not Path(c[0]).exists():
                        missing.append(f"src:{name}:{c[0]}")
        if not (NARR / f"{name}.mp3").exists() and name not in ("07_d2", "08_d3"):
            missing.append(f"narr:{name}")
    if missing:
        print("[miss]", missing, flush=True)
        return 1

    # ── 1. 逐场景编码 ──
    seg_dur: dict[str, float] = {}
    for name in ORDER:
        if name in CARDS_PNG:
            d = encode_scene(name)
        else:
            d0 = encode_scene(name)          # 切片拼接
            tmp = SEGS / f"{name}_raw.mp4"
            os.replace(SEGS / f"{name}.mp4", tmp)
            add_overlays(name, tmp, SEGS / f"{name}.mp4", d0)
            tmp.unlink(missing_ok=True)
            d = probe(SEGS / f"{name}.mp4")
        seg_dur[name] = d
        print(f"[seg] {name}: target={DUR[name]} out={d:.2f}", flush=True)

    # ── 2. 拼接 ──
    ctxt = V4 / "concat4.txt"
    ctxt.write_text("".join(f"file 'segments4/{n}.mp4'\n" for n in ORDER), encoding="utf-8")
    nov = V4 / "video_novo.mp4"
    sh(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(ctxt),
        "-c", "copy", str(nov)])
    total = probe(nov)
    print(f"[concat] {total:.2f}s ({int(total//60)}分{total%60:.0f}秒)", flush=True)
    if not (210.0 <= total <= 270.0):
        print(f"[FAIL] 总长 {total:.1f}s 不在 210–270s 硬约束内!", flush=True)
        return 1

    # ── 3. 旁白混音 ──
    starts: dict[str, float] = {}
    t = 0.0
    for n in ORDER:
        starts[n] = t
        t += seg_dur[n]
    wav = build_audio(starts)

    # ── 4. 关键词字幕 ──
    def ts(x: float) -> str:
        h, rem = divmod(x, 3600)
        m, s = divmod(rem, 60)
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s-int(s))*1000)):03d}"
    lines, idx = [], 0
    for n in ORDER:
        idx += 1
        st, en = starts[n], starts[n] + seg_dur[n]
        lines += [str(idx), f"{ts(st)} --> {ts(en - 0.06)}", SUBS[n], ""]
    srt = V4 / "subs4.srt"
    srt.write_text("\n".join(lines), encoding="utf-8")

    # ── 5. 章节表 ──
    chap_lines = [";FFMETADATA1", "title=ai挖掘因子工作台 · 复赛运行视频(评审论证版)"]
    chap_bounds = []
    for i, (title, scene) in enumerate(CHAPTERS):
        chap_bounds.append((title, int(round(starts[scene] * 1000))))
    chap_bounds.append(("END", int(round(total * 1000))))
    for i in range(6):
        title, st = chap_bounds[i]
        en = chap_bounds[i + 1][1]
        chap_lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={st}", f"END={en}",
                       f"title={title}"]
    cmeta = V4 / "chapters4.txt"
    cmeta.write_text("\n".join(chap_lines) + "\n", encoding="utf-8")

    # ── 6. 合流: 字幕 + 音轨 + 8Mbps 两遍 + 章节 ──
    style = ("FontName=Microsoft YaHei,FontSize=10,Bold=1,PrimaryColour=&H00FFFFFF,"
             "OutlineColour=&HAA000000,BackColour=&H50000000,BorderStyle=1,Outline=1.1,"
             "Shadow=0.5,Alignment=2,MarginV=18")
    final = V4 / "复赛运行视频_v4.mp4"
    for passno in (1, 2):
        passlog = SCRATCH / "x264pass_v4.log"
        sh(["ffmpeg", "-y", "-v", "error", "-i", str(nov), "-i", str(wav),
            "-f", "ffmetadata", "-i", str(cmeta),
            "-filter_complex", f"[0:v]subtitles=subs4.srt:force_style='{style}'[v]",
            "-map", "[v]", "-map", "1:a", "-map_metadata", "2",
            "-c:v", "libx264", "-preset", "medium", "-b:v", "8M", "-maxrate", "9.6M",
            "-bufsize", "16M", "-pass", str(passno), "-passlogfile", str(passlog),
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(final)], cwd=V4)
    dur_f = probe(final)
    print(f"[final] {final} dur={dur_f:.1f}s", flush=True)

    # ── 7. 白帧扫描(每 0.5s) ──
    scan = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(final), "-vf", "fps=2,signalstats,metadata=print",
         "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    white = []
    tcur = 0.0
    for line in (scan.stderr or "").splitlines():
        if "YAVG" in line:
            try:
                y = float(line.split("YAVG=")[1].split()[0])
                if y > 250:
                    white.append(round(tcur, 1))
            except Exception:
                pass
        if "pts_time:" in line:
            try:
                tcur = float(line.split("pts_time:")[1].split()[0])
            except Exception:
                pass
    print(f"[scan] 近全白帧(>250): {white if white else '无'}", flush=True)

    log = {"per_scene": seg_dur, "total_s": round(dur_f, 1),
           "chapters": {t: s for t, s in chap_bounds if t != "END"},
           "bitrate_target_mbps": 8, "narration": "gTTS zh-CN + atempo 自适应",
           "d2d3_flash_s": round(seg_dur["07_d2"] + seg_dur["08_d3"], 1),
           "white_frames": white}
    (V4 / "speed_log_v4.json").write_text(json.dumps(log, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    print("[log] speed_log_v4.json 写入", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
