# -*- coding: utf-8 -*-
"""v4 旁白生成 — gTTS(zh-CN, 走代理) 按 narration_spec.json 出 mp3 + durations.json。

用法(必须带代理环境变量):
  HTTPS_PROXY=... HTTP_PROXY=... uv run --with gTTS python scripts/gen_v4_narration.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "submission_assets_v4" / "03_video" / "narration_spec.json"
OUT = ROOT / "submission_assets_v4" / "03_video" / "narration"


def mp3_duration(p: Path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(p)], capture_output=True, text=True)
    return float(r.stdout.strip())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    from gtts import gTTS  # uv run --with gTTS
    durs = {}
    over = []
    import time as _t
    for sc in spec["scenes"]:
        text = sc.get("narration") or ""
        name = sc["id"]
        if not text:
            continue
        p = OUT / f"{name}.mp3"
        if p.exists() and p.stat().st_size > 4000:
            durs[name] = round(mp3_duration(p), 2)
            print(f"[tts] {name}: 已存在, 跳过", flush=True)
            continue
        ok = False
        for i in range(8):
            try:
                gTTS(text, lang="zh-CN").save(str(p))
                ok = True
                break
            except Exception as e:
                print(f"[retry] {name} 第{i+1}次: {type(e).__name__}", flush=True)
                _t.sleep(20)
        if not ok:
            print(f"[FAIL] {name} 8 次均失败", flush=True)
            continue
        d = mp3_duration(p)
        durs[name] = round(d, 2)
        flag = ""
        if d > sc["dur"] - 0.4:
            flag = "  ← 超出场景时长!"
            over.append((name, d, sc["dur"]))
        print(f"[tts] {name}: {d:.2f}s / 场景 {sc['dur']}s{flag}", flush=True)
    (OUT / "durations.json").write_text(
        json.dumps(durs, ensure_ascii=False, indent=1), encoding="utf-8")
    if over:
        print("[warn] 旁白超长:", over, flush=True)
        return 1
    print(f"[done] {len(durs)} narrations", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
