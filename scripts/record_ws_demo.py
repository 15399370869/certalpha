import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# -*- coding: utf-8 -*-
"""录制 CertAlpha 研究工作台(8600)网站搭建演示.

真实链路: cmd 终端敲 `python scripts/workspace_server.py --port 8600` → 服务器真实打印
启动日志(LLM provider/执行方式/URL) → 打开真实工作台 → 逐页浏览历史结果(209 条真实 run,
源自桌面参赛数据实验)、因子实验室、RAG 文章库。全程无伪造内容, 终端页仅回放捕获的真实 stdout。
"""
import argparse
import subprocess as sp
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(_ca_path('CERTALPHA_USER_ROOT', "/AppData/Local/Temp/ca_ws_video"))
PY = sys.executable
OUT_DEFAULT = str(ROOT / "submission_assets/CertAlpha_网站搭建演示.mp4")

TERM_HTML_TMPL = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{margin:0;background:#0d1117;font-family:Consolas,'Courier New',monospace}
.win{margin:28px auto;max-width:1180px;border:1px solid #30363d;border-radius:10px;overflow:hidden}
.tbar{background:#161b22;padding:9px 15px;font-size:13.5px;color:#8b949e}
.tbar b{color:#58a6ff}
pre{margin:0;padding:18px 20px;font-size:16px;line-height:1.75;color:#e6edf3;white-space:pre-wrap;min-height:220px}
</style></head><body>
<div class="win"><div class="tbar">● <b>C:\\Users\\17479 — cmd</b>　<span style="font-size:12px">（下方为服务器真实启动输出回放）</span></div>
<pre id="log"></pre></div>
<script type="application/json" id="src">__LINES__</script>
<script>
const lines = JSON.parse(document.getElementById("src").textContent);
const box = document.getElementById("log");
const NL = String.fromCharCode(10);
window.lines_done = false;
let li=0, ci=0;
function type(){ const s = lines[li]; box.textContent = lines.slice(0,li).join(NL)+(li?NL:"")+s.slice(0,ci)+"_";
  if (ci < s.length) { ci += 2; setTimeout(type, 14); }
  else if (li < lines.length-1) { ci=0; li++; setTimeout(type, 380); }
  else { box.textContent = lines.join(NL); window.lines_done = true; }
}
type();
</script></body></html>"""


def grab_boot_log(port: int, root: Path, timeout: float = 60):
    """真的启动 workspace_server(工作目录=参赛资料代码目录), 捕获其 stdout 直到 URL 行出现."""
    import os
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    # 评委现场就是系统 python(无 venv); 服务器纯标准库实现, 用 PATH 里的 python 最真实
    p = sp.Popen(["python", "scripts\\workspace_server.py", "--port", str(port)],
                 stdout=sp.PIPE, stderr=sp.STDOUT, text=True, encoding="utf-8", errors="replace",
                 cwd=str(root), env=env)
    cmd_line = f"C:\\Users\\17479> cd /d {root} && python scripts\\workspace_server.py --port {port}"
    lines = []
    t0 = time.time()
    while time.time() - t0 < timeout:
        ch = p.stdout.read(1)
        if not ch:
            break
        buf = ch
        while not ch.endswith("\n"):
            ch = p.stdout.read(1)
            if not ch:
                break
            buf += ch
        line = buf.rstrip("\r\n")
        if line:
            lines.append(line)
            if "http://127.0.0.1" in line:
                break
    return p, [cmd_line] + lines


def record(port: int, boot_lines: list, out_dir: Path) -> str:
    import json
    from playwright.sync_api import sync_playwright

    base = f"http://127.0.0.1:{port}"
    html = TERM_HTML_TMPL.replace("__LINES__", json.dumps(boot_lines, ensure_ascii=False))
    term_page = out_dir / "terminal.html"
    term_page.write_text(html, encoding="utf-8")

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": 1600, "height": 900},
                                  record_video_dir=str(out_dir),
                                  record_video_size={"width": 1600, "height": 900})
        pg = ctx.new_page()

        # 幕1 — cmd 敲命令 + 真实启动日志逐行打出
        pg.goto(term_page.as_uri())
        pg.wait_for_function("window.lines_done === true", timeout=40000)
        pg.wait_for_timeout(1500)

        # 幕2 — 打开真实工作台首页(AI 对话)
        pg.goto(base + "/", wait_until="networkidle")
        pg.wait_for_timeout(3500)

        # 幕3 — 历史结果: 真实 209 条 run 台账(源自实验数据)
        pg.get_by_role("button", name="历史结果").first.click()
        pg.wait_for_timeout(2600)
        for _ in range(4):
            pg.mouse.wheel(0, 340)
            pg.wait_for_timeout(430)

        # 幕4 — 因子实验室
        pg.get_by_role("button", name="因子实验室").first.click()
        pg.wait_for_timeout(2600)

        # 幕5 — RAG 文章库(参赛知识库)
        pg.get_by_role("button", name="RAG 文章库").first.click()
        pg.wait_for_timeout(2600)
        for _ in range(3):
            pg.mouse.wheel(0, 320)
            pg.wait_for_timeout(420)

        # 幕6 — 回 AI 对话定格收尾
        pg.get_by_role("button", name="AI 对话").first.click()
        pg.wait_for_timeout(2500)

        path = pg.video.path()
        ctx.close()
        browser.close()
        return path


def to_mp4(webm: Path, out: Path):
    sp.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(webm),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8600)
    ap.add_argument("--root", default=_ca_path('CERTALPHA_USER_ROOT', r"\Desktop\CertAlpha_参赛材料\01_核心代码\CertAlpha_核心代码"),
                    help="参赛资料代码目录(答辩现场即此目录)")
    ap.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args()
    root = Path(args.root)
    if not (root / "scripts" / "workspace_server.py").exists():
        print(f"[rec] FAIL {root} 下无 workspace_server.py"); sys.exit(1)
    WORK.mkdir(parents=True, exist_ok=True)
    for old in WORK.iterdir():
        if old.is_file():
            old.unlink()

    srv, boot = grab_boot_log(args.port, root)
    if not boot:
        print("[rec] FAIL 服务器无输出"); sys.exit(1)
    print("[rec] 真实启动日志:")
    for l in boot:
        print("   ", l)

    try:
        webm = record(args.port, boot, WORK)
        print("[rec] webm ->", webm)
        out = Path(args.out)
        to_mp4(Path(webm), out)
        dur = sp.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                      "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout.strip()
        print(f"[rec] [saved] {out}  {out.stat().st_size//1024} KB  时长 {float(dur):.1f}s")
    finally:
        srv.terminate()


if __name__ == "__main__":
    main()
