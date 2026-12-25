# -*- coding: utf-8 -*-
"""CertAlpha 参赛数据站 — 一个文件搭出来的网站（零第三方依赖, Python 标准库）.

演示「在终端里用代码把数据变成网站」:
    python scripts/serve_data_site.py                # 默认扫描桌面参赛材料/图表原始数据
    python scripts/serve_data_site.py --data-dir D:/xxx/csv 目录 --port 8899

扫描指定目录的 *.csv / *.json, 自动生成:
  /            首页(项目三个主数字 + 数据集导航)
  /data/<名>   每个 CSV 一页(表格渲染 + 原始行下载)
  /raw/<名>    原始 CSV 文本(可 curl/Excel 复算)
  /api/index   JSON 索引(供程序化核对)

安全: 只绑定 127.0.0.1; 路径限定在 --data-dir 内(防目录穿越); 表头/数值全部逐字来自文件.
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
import csv
import io
import json
import os
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = Path(os.environ.get(
    "CERTALPHA_SITE_DATA",
    _ca_path('CERTALPHA_USER_ROOT', "/Desktop/CertAlpha_参赛材料/图表原始数据")))

INDEX: dict[str, dict] = {}          # 文件名 -> {rows, cols, note, bytes}
STARTED_AT = time.time()
DATA_DIR: Path = DEFAULT_DATA


def scan() -> int:
    INDEX.clear()
    for p in sorted(DATA_DIR.glob("*.csv")):
        try:
            text = p.read_text(encoding="utf-8-sig", errors="replace")
        except Exception:
            continue
        lines = [l for l in text.splitlines() if l.strip()]
        note = next((l[1:].strip() for l in text.splitlines()
                     if l.lstrip().startswith("#")), "")
        rows = list(csv.reader(io.StringIO("\n".join(lines))))
        cols = max((len(r) for r in rows), default=0)
        INDEX[p.name] = {"rows": max(len(rows) - 1, 0), "cols": cols,
                         "note": note[:200], "bytes": p.stat().st_size}
    return len(INDEX)


def esc(s: str) -> str:
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _human(n: int) -> str:
    for u in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} GB"


CSS = """
:root{color-scheme:light}
*{box-sizing:border-box}body{margin:0;font-family:'Segoe UI','Microsoft YaHei',sans-serif;background:#f6f8fb;color:#17365d}
header{background:#17365d;color:#fff;padding:14px 26px;display:flex;gap:14px;align-items:baseline}
header b{color:#00b0f0;font-size:18px}header span{color:#c7d5e4;font-size:13px}
nav a{color:#dbe7f2;text-decoration:none;font-size:12px;opacity:.85}nav a:hover{opacity:1}
main{max-width:1180px;margin:0 auto;padding:22px 26px 60px}
.hero{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:14px 0 22px}
.kpi{background:#fff;border:1px solid #dde6ef;border-top:3px solid #00b0f0;border-radius:10px;padding:14px 16px}
.kpi i{display:block;font-style:normal;font-size:30px;font-weight:700;color:#17365d}
.kpi.red{border-top-color:#c0504d}.kpi.red i{color:#c0504d}
.kpi p{margin:4px 0 0;font-size:12px;color:#5a6b7b}
table.cards{width:100%;border-collapse:collapse;background:#fff;border:1px solid #dde6ef;border-radius:10px;overflow:hidden}
table.cards th{background:#17365d;color:#fff;font-size:12px;text-align:left;padding:8px 10px}
table.cards td{border-bottom:1px solid #e8eef5;font-size:12.5px;padding:8px 10px}
table.cards tr:hover td{background:#f0f6fc}
a.dl{color:#0b6bbd;text-decoration:none}a.dl:hover{text-decoration:underline}
pre{background:#0d1117;color:#e6edf3;border-radius:8px;padding:12px;font-size:12px;overflow:auto}
.grid td,.grid th{font-size:11.5px;padding:4px 7px;border:1px solid #e3eaf1;white-space:nowrap}
.grid th{background:#d9eaf7;color:#17365d;position:sticky;top:0}
.grid{border-collapse:collapse;background:#fff}
.wrap{max-height:640px;overflow:auto;border:1px solid #dde6ef;border-radius:8px}
.note{font-size:12px;color:#5a6b7b;background:#eef4fa;border-left:3px solid #00b0f0;padding:8px 12px;border-radius:0 8px 8px 0;margin:10px 0 16px}
h2{font-size:16px;margin:18px 0 6px}
"""

PAGE = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>{title}</title><style>{css}</style></head><body>
<header><b>CertAlpha 参赛数据站</b><span>不比收益率，比可证明的防过拟合纪律</span>
<span style="margin-left:auto">{nav}</span></header><main>{body}</main></body></html>"""


def home_html() -> str:
    rows = "".join(
        f"<tr><td><a class='dl' href='/data/{esc(n)}'>{esc(n)}</a></td>"
        f"<td>{d['rows']:,}</td><td>{d['cols']}</td><td>{_human(d['bytes'])}</td>"
        f"<td>{esc(d['note'][:60]) + ('…' if len(d['note']) > 60 else '') or '—'}</td></tr>"
        for n, d in INDEX.items())
    kpis = [("5,570", "个候选进入验证流水线", ""),
            ("1", "个通过全部五层闸门（旧协议口径）", "red"),
            ("2.73 → 1.23", "独立验证器抓出主管线自身的错误", "")]
    hero = "".join(f"<div class='kpi {c}'><i>{v}</i><p>{t}</p></div>" for v, t, c in kpis)
    body = (f"<div class='hero'>{hero}</div>"
            f"<h2>数据集（{len(INDEX)} 个文件，逐行可回读自工程工件）</h2>"
            f"<table class='cards'><tr><th>文件</th><th>数据行</th><th>列</th><th>大小</th><th>来源注记</th></tr>{rows}</table>"
            f"<h2>终端启动记录（真实 stdout）</h2><pre>{esc(LAST_SCAN_LOG)}</pre>")
    return PAGE.format(title="CertAlpha 参赛数据站", css=CSS, nav="<a href='/terminal'>终端回放 ▸</a>", body=body)


def table_html(name: str) -> str:
    p = DATA_DIR / name
    if not p.exists() or not p.name.endswith(".csv"):
        return "not found"
    text = p.read_text(encoding="utf-8-sig", errors="replace")
    lines = [l for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    note = next((l[1:].strip() for l in text.splitlines()
                 if l.lstrip().startswith("#")), "")
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    shown = rows[:400]
    cap = "" if len(rows) <= 400 else f"<p class='note'>共 {len(rows)-1:,} 数据行，页面渲染前 399 行；全量请用 /raw/{esc(name)}。</p>"
    thead = "".join(f"<th>{esc(c)}</th>" for c in (shown[0] if shown else []))
    trs = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in shown[1:])
    body = (f"<h2>{esc(name)}</h2>"
            + (f"<p class='note'>来源工件：{esc(note)}</p>" if note else "")
            + cap
            + f"<p><a class='dl' href='/'>&larr; 返回目录</a> ｜ <a class='dl' href='/raw/{esc(name)}'>下载原始 CSV（Excel 可复算）</a></p>"
            + f"<div class='wrap'><table class='grid'><tr>{thead}</tr>{trs}</table></div>")
    return PAGE.format(title=name, css=CSS, nav="<a href='/'>首页</a>", body=body)


TERM_CSS = """
body{background:#0d1117;color:#e6edf3;font-family:Consolas,'Courier New',monospace}
.win{margin:24px auto;max-width:1100px;border:1px solid #30363d;border-radius:8px;overflow:hidden}
.tbar{background:#161b22;padding:8px 14px;font-size:13px;color:#8b949e}
.tbar b{color:#58a6ff}
pre{margin:0;padding:16px 18px;font-size:14.5px;line-height:1.65;white-space:pre-wrap}
.cur{color:#3fb950}
"""

TERM_PAGE = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>cmd — 数据站启动</title>
<style>{css}{term}</style></head><body>
<div class="win"><div class="tbar">● <b>cmd — 数据站搭建演示</b>（页面内容为服务器真实启动日志回放）</div>
<pre id="log"></pre></div>
<script type="application/json" id="src">{data}</script>
<script>
const lines = JSON.parse(document.getElementById("src").textContent);
const box = document.getElementById("log");
const NL = String.fromCharCode(10);
let i=0;
window.lines_done = false;
const cmd = lines[0] || "";
let j=0;
function typeCmd(){{ box.textContent = cmd.slice(0, j) + "_"; if (j < cmd.length) {{ j += 2; setTimeout(typeCmd, 24); }} else {{ setTimeout(lines2, 500); }} }}
function lines2(){{ box.textContent = cmd + NL; i = 1; nxt(); }}
function nxt(){{ if (i < lines.length) {{ box.textContent += lines[i] + NL; i++; setTimeout(nxt, 540); }} else {{ window.lines_done = true; }} }}
typeCmd();
</script>
</body></html>"""


def terminal_html() -> str:
    import json as _json
    lines = [l for l in LAST_SCAN_LOG.split("\n") if l.strip()]
    return TERM_PAGE.format(css=CSS, term=TERM_CSS, data=_json.dumps(lines, ensure_ascii=False))


LAST_SCAN_LOG = ""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # 静音
        pass

    def _send(self, code: int, ctype: str, data: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        path = unquote(self.path)
        # http.server 按 latin-1 解码请求行; 中文文件名(raw bytes 或 %-encoding)还原为 utf-8
        try:
            path = path.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
        if path == "/":
            self._send(200, "text/html", home_html().encode("utf-8"))
        elif path == "/terminal":
            self._send(200, "text/html", terminal_html().encode("utf-8"))
        elif path.startswith("/data/"):
            name = Path(path[6:]).name
            p = (DATA_DIR / name)
            if p.exists() and name.endswith(".csv"):
                self._send(200, "text/html", table_html(name).encode("utf-8"))
            else:
                self._send(404, "text/plain", b"404")
        elif path.startswith("/raw/"):
            name = Path(path[5:]).name          # 防目录穿越: 只取文件名
            p = (DATA_DIR / name).resolve()
            if p.parent == DATA_DIR.resolve() and p.exists():
                self._send(200, "text/plain", p.read_bytes())
            else:
                self._send(404, "text/plain", b"404")
        elif path == "/api/index":
            self._send(200, "application/json",
                       json.dumps({"data_dir": str(DATA_DIR), "files": INDEX},
                                  ensure_ascii=False).encode("utf-8"))
        else:
            self._send(404, "text/plain", b"404")


def main():
    global DATA_DIR, LAST_SCAN_LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--port", type=int, default=8899)
    args = ap.parse_args()
    DATA_DIR = Path(args.data_dir)
    t0 = time.perf_counter()
    n = scan()
    LAST_SCAN_LOG = (f"$ python scripts/serve_data_site.py --data-dir {DATA_DIR} --port {args.port}\n"
                     f"[scan] {DATA_DIR} -> {n} 个 CSV（逐文件解析表头/行数/来源注记）\n"
                     f"[build] 路由生成: / 首页 · /data/<名> 表格页 · /raw/<名> 原文 · /api/index\n"
                     f"[serve] http://127.0.0.1:{args.port}  ready in {time.perf_counter()-t0:.2f}s  (stdlib http.server, 零依赖)")
    print(LAST_SCAN_LOG, flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
