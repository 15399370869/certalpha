"""CertAlpha 演示控制台 — 本地网页面板, 按钮点击触发项目各演示步骤.

零第三方依赖(Python 标准库 http.server), 直接复用 certalpha 模块与 scripts。
用于演示视频录制 / 评审展示: 点按钮 → 跑真实命令 → 终端风格回显。

用法:
    python scripts/demo_webapp.py          # 默认端口 8765
    python scripts/demo_webapp.py --port 9000

打开 http://127.0.0.1:8765 即可操作。

安全: 仅绑定 127.0.0.1; 所有命令写死(不接受任意输入进 shell);
RAG 查询在进程内执行(无 shell), 无注入面。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CERT_DIR = ROOT / "certalpha_runs" / "d3_confirmation"
SEALS_DIR = ROOT / ".holdout_seals"
MANIFESTS_DIR = Path(os.environ.get("CERTALPHA_DATA", ROOT.parent / "data")) / "manifests"

# 按钮 -> (标签, 描述, 子进程命令)  —— 命令写死, 无注入面
ACTIONS = {
    "verify_cert": ("证书验证(第1层)", "scripts/verify_cert.py — 五层独立核验已入池证书 (~5s)",
                    [sys.executable, "scripts/verify_cert.py"]),
    "demo_live": ("双轨裁决演示(第2层)", "scripts/demo_live.py — 6假设→AST编译→五层闸门→证书 (~30s)",
                  [sys.executable, "scripts/demo_live.py"]),
    "run_test": ("全量回归", "tests/run_all.py — 829 条用例全绿验证 (~20min)",
                 [sys.executable, "tests/run_all.py"]),
}


def run_cmd(cmd: list[str]) -> dict:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           env=env, timeout=1800)
        return {"ok": r.returncode == 0, "exit": r.returncode,
                "stdout": r.stdout[-6000:], "stderr": r.stderr[-2000:],
                "elapsed_s": round(time.perf_counter() - t0, 1)}
    except subprocess.TimeoutExpired:
        return {"ok": False, "exit": -1, "stdout": "(超时 1800s)", "stderr": "",
                "elapsed_s": round(time.perf_counter() - t0, 1)}


def read_certificate() -> dict:
    """汇总证书 + seal + frozen + release manifest 证据链。"""
    out: dict = {"certificate": None, "seal": None, "frozen": None,
                 "release_manifest": None, "exists": False}
    sp = CERT_DIR / "summary.json"
    if sp.exists():
        out["certificate"] = json.loads(sp.read_text(encoding="utf-8"))
        out["exists"] = True
    seals = sorted(SEALS_DIR.glob("campaign_*.json"), key=lambda p: p.stat().st_mtime)
    if seals:
        out["seal"] = json.loads(seals[-1].read_text(encoding="utf-8"))
    frozens = sorted(SEALS_DIR.glob("frozen_*.json"), key=lambda p: p.stat().st_mtime)
    if frozens:
        d = json.loads(frozens[-1].read_text(encoding="utf-8"))
        out["frozen"] = {"file": frozens[-1].name, **d}
    rm = MANIFESTS_DIR / "release_manifest.json"
    if rm.exists():
        out["release_manifest"] = json.loads(rm.read_text(encoding="utf-8"))
    return out


def rag_search(query: str, top_k: int = 3) -> dict:
    """进程内 RAG 检索(无 shell), 返回命中+引用。"""
    try:
        from certalpha.kb_rag import TfidfIndex, load_corpus, build_kb_digest
        from certalpha._paths import NOTES_DIR
        idx = TfidfIndex(load_corpus(NOTES_DIR))
        digest, cited = build_kb_digest(query, index=idx, top_k=top_k)
        return {"ok": True, "query": query, "cited": cited, "digest": digest,
                "n_chunks": len(idx.chunks)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


PAGE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>CertAlpha 演示控制台</title>
<style>
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin:0; background:#0d1117; color:#e6edf3; font-family:"Segoe UI","Microsoft YaHei",sans-serif; }
header { padding:18px 28px; background:#161b22; border-bottom:1px solid #30363d; display:flex; align-items:baseline; gap:14px; }
header h1 { font-size:20px; margin:0; color:#58a6ff; }
header span { color:#8b949e; font-size:13px; }
main { max-width:1100px; margin:0 auto; padding:20px 28px 60px; }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin:16px 0; }
.card { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:14px; }
.card h3 { margin:0 0 4px; font-size:14px; color:#e6edf3; }
.card p { margin:0 0 10px; font-size:12px; color:#8b949e; min-height:32px; }
button { width:100%; padding:9px 0; border:1px solid #30363d; border-radius:7px;
         background:#21262d; color:#e6edf3; font-size:13px; cursor:pointer; }
button:hover { background:#30363d; border-color:#58a6ff; }
button:disabled { opacity:.5; cursor:wait; }
.row { display:flex; gap:10px; margin:14px 0 6px; align-items:center; }
input[type=text] { flex:1; padding:8px 10px; background:#0d1117; border:1px solid #30363d;
                   border-radius:7px; color:#e6edf3; font-size:13px; }
label { font-size:12px; color:#8b949e; }
pre { background:#010409; border:1px solid #30363d; border-radius:10px; padding:14px;
      font-size:12px; line-height:1.5; overflow:auto; max-height:420px; white-space:pre-wrap; }
.kv { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:14px; font-size:13px; }
.kv b { color:#58a6ff; }
.ok { color:#3fb950; } .bad { color:#f85149; }
table { width:100%; border-collapse:collapse; font-size:13px; }
td,th { padding:5px 8px; border-bottom:1px solid #30363d; text-align:left; }
.banner { background:#1f2d1f; border:1px solid #2ea043; color:#7ee787; border-radius:8px;
          padding:8px 12px; font-size:13px; margin:10px 0; }
</style>
</head>
<body>
<header>
  <h1>CertAlpha 演示控制台</h1>
  <span>不比收益率，比可证明的防过拟合纪律 — 本地一键演示</span>
</header>
<main>
  <div class="grid" id="actions"></div>

  <div class="row">
    <label>RAG 知识库检索（研报笔记 TF-IDF，离线）：</label>
    <input type="text" id="ragq" placeholder="例如：低波动异象 因子失效" value="低波动异象 因子失效">
    <button id="btn_rag" style="width:140px">检索</button>
  </div>

  <div class="row"><button id="btn_cert" style="width:180px">查看证据链（证书/封存/发布指纹）</button></div>

  <div class="banner" id="status" style="display:none"></div>
  <h2 style="font-size:15px;color:#8b949e">输出</h2>
  <pre id="out">等待操作…</pre>
</main>
<script>
const ACTIONS = [
  ["verify_cert", "证书验证(第1层)", "五层独立核验已入池证书<br>L1结构/L2指纹/L3闸门/L4序列/L5台账（约5s）"],
  ["demo_live",   "双轨裁决演示(第2层)", "6假设→受限AST编译→五层闸门→判定证书<br>1通过/5拦截, 独立沙箱台账（约30s）"],
  ["run_test",    "全量回归",       "tests/run_all.py<br>829 条用例全绿验证（约20min）"],
];
const box = document.getElementById('actions');
ACTIONS.forEach(([k,label,desc]) => {
  const d = document.createElement('div'); d.className='card';
  d.innerHTML = `<h3>${label}</h3><p>${desc}</p><button data-k="${k}">运行 ▸</button>`;
  box.appendChild(d);
});
const out = document.getElementById('out');
const status = document.getElementById('status');
function setStatus(s, ok){ status.style.display='block'; status.textContent=s;
  status.style.background = ok===false ? '#2d1f1f' : '#1f2d1f';
  status.style.borderColor = ok===false ? '#f85149' : '#2ea043';
  status.style.color = ok===false ? '#ff7b72' : '#7ee787'; }
function show(t){ out.textContent = t; }
async function run(k){
  const btn = document.querySelector(`button[data-k="${k}"]`);
  btn.disabled = true; setStatus('执行中…（长任务请耐心等待，完成后自动刷新）');
  show(`$ ${ACTIONS.find(a=>a[0]===k)[1]} — 运行中…`);
  try {
    const r = await fetch('/api/run', {method:'POST',
      headers:{'Content-Type':'application/json'}, body: JSON.stringify({action:k})});
    const d = await r.json();
    if (d.ok) setStatus(`完成（${d.elapsed_s}s，exit ${d.exit}）`, true);
    else setStatus(`失败（exit ${d.exit}）`, false);
    show(d.stdout || '(无输出)');
    if (d.stderr) show((d.stdout||'') + '\n--- stderr ---\n' + d.stderr);
  } catch(e){ setStatus('请求失败: '+e, false); }
  btn.disabled = false;
}
document.querySelectorAll('button[data-k]').forEach(b =>
  b.addEventListener('click', () => run(b.dataset.k)));
document.getElementById('btn_rag').addEventListener('click', async () => {
  const q = document.getElementById('ragq').value.trim() || '低波动异象';
  setStatus('检索中…');
  try {
    const r = await fetch('/api/rag', {method:'POST',
      headers:{'Content-Type':'application/json'}, body: JSON.stringify({query:q, top_k:3})});
    const d = await r.json();
    setStatus(d.ok ? `命中 ${d.cited.length} 篇笔记（语料 ${d.n_chunks} chunks）` : '无命中', d.ok);
    show(d.ok ? (d.digest + '\\n\\n--- 引用文档 ---\\n' + d.cited.join('\\n')) : d.error);
  } catch(e){ setStatus('请求失败: '+e, false); }
});
document.getElementById('btn_cert').addEventListener('click', async () => {
  setStatus('读取证据链…');
  const r = await fetch('/api/certificate'); const d = await r.json();
  let t = '=== 证书 summary ===\\n' + JSON.stringify(d.certificate, null, 1);
  t += '\\n\\n=== seal（切点+代码+数据+协议 四重锁定）===\\n' + JSON.stringify(d.seal, null, 1);
  t += '\\n\\n=== frozen_shortlist ===\\n' + JSON.stringify(d.frozen, null, 1);
  t += '\\n\\n=== release_manifest ===\\n' + JSON.stringify(d.release_manifest, null, 1);
  setStatus(d.exists ? '证据链就绪' : '尚无证书（先运行「严格 Campaign」）', d.exists);
  show(t);
});
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _json(self, obj, code: int = 200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _text(self, html: str):
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/index.html"):
            return self._text(PAGE)
        if self.path == "/api/certificate":
            return self._json(read_certificate())
        self._json({"ok": False, "error": f"未知路径 {self.path}"}, 404)

    def do_POST(self):  # noqa: N802
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except Exception:  # noqa: BLE001
            body = {}
        if self.path == "/api/run":
            action = body.get("action", "")
            if action not in ACTIONS:
                return self._json({"ok": False, "error": f"未知动作 {action}"}, 400)
            _, label, cmd = ACTIONS[action]
            res = run_cmd(cmd)
            res["label"] = label
            return self._json(res)
        if self.path == "/api/rag":
            q = str(body.get("query", ""))[:200]
            tk = max(1, min(int(body.get("top_k", 3)), 5))
            return self._json(rag_search(q, tk))
        self._json({"ok": False, "error": f"未知路径 {self.path}"}, 404)

    def log_message(self, fmt, *args):  # noqa: A003
        print(f"[webapp] {fmt % args}")


def main():
    ap = argparse.ArgumentParser(description="CertAlpha 演示控制台")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"== CertAlpha 演示控制台: http://127.0.0.1:{args.port} ==")
    print("   Ctrl+C 退出; 关闭窗口前请先停止服务")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
