"""CertAlpha 完整网页应用 — 五阶段工作流(数据检查 → 因子生成 → 回测验证 → 严格确认 → 报告查看).

零第三方依赖(标准库 http.server), 复用 certalpha 模块。支持两种因子生成模式:
  * 离线(默认): 内置 30 个研报启发假设, 无需 API Key 即可演示
  * 真实 LLM: 配置 base_url/api_key/model 后走 OpenAI 兼容接口(DeepSeek/OpenAI)

用法:
    python scripts/webapp.py --port 8765
打开 http://127.0.0.1:8765

安全: 仅绑定 127.0.0.1; 子进程命令写死(无 shell 注入); RAG/数据检查进程内执行。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from certalpha._paths import CACHE_DIR, NOTES_DIR, RUNS_DIR  # noqa: E402

CERT_DIR = ROOT / "certalpha_runs" / "d3_confirmation"
SEALS_DIR = ROOT / ".holdout_seals"
LLM_CONFIG_PATH = ROOT / ".llm_config.json"
MANIFESTS_DIR = Path(os.environ.get("CERTALPHA_DATA", ROOT.parent / "data")) / "manifests"

_bundle = None
_bundle_lock = threading.Lock()


def get_bundle():
    """缓存加载真实面板(297 股), 数据检查/回测共用。"""
    global _bundle
    with _bundle_lock:
        if _bundle is None:
            from certalpha.panel_loader import build_panel
            _bundle = build_panel(CACHE_DIR)
        return _bundle


# ---------------------------------------------------------------------------
# AI 模型配置(本地 .llm_config.json, 无 key 时离线降级)
# ---------------------------------------------------------------------------
DEFAULT_LLM_CONFIG = {
    "provider": "deepseek",
    "base_url": "https://api.deepseek.com",
    "api_key": "",
    "model": "deepseek-chat",
    "temperature": 0.7,
}


def read_llm_config() -> dict:
    cfg = dict(DEFAULT_LLM_CONFIG)
    if LLM_CONFIG_PATH.exists():
        try:
            cfg.update(json.loads(LLM_CONFIG_PATH.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001
            pass
    return cfg


def write_llm_config(cfg: dict) -> dict:
    merged = {**read_llm_config(), **{k: v for k, v in cfg.items() if k in DEFAULT_LLM_CONFIG}}
    LLM_CONFIG_PATH.write_text(json.dumps(merged, ensure_ascii=False, indent=1),
                               encoding="utf-8")
    return merged


def llm_configured() -> bool:
    return bool(read_llm_config().get("api_key", "").strip())


# ---------------------------------------------------------------------------
# 阶段 1: 数据检查
# ---------------------------------------------------------------------------
def data_check() -> dict:
    b = get_bundle()
    close = b.close[b.codes]
    ret = close.pct_change()
    jumps = int((ret.abs() > 0.21).sum().sum())
    panel = b.panel
    fields = sorted(set(panel.columns.get_level_values(0)))
    return {
        "files_loaded": b.meta.get("files_loaded"),
        "n_codes": int(close.shape[1]),
        "n_days": int(close.shape[0]),
        "date_range": [str(close.index.min().date()), str(close.index.max().date())],
        "coverage": round(float(close.notna().mean().mean()), 4),
        "jumps_over_21pct": jumps,
        "universe_type": b.universe_type,
        "fields": fields,
        "pit_n_snapshots": b.meta.get("universe_pit_n_snapshots"),
        "pit_first_snapshot": b.meta.get("universe_pit_first_snapshot"),
        "quality_excluded": len(b.excluded),
    }


# ---------------------------------------------------------------------------
# 阶段 2: 因子生成(离线假设库 / 真实 LLM)
# ---------------------------------------------------------------------------
def _offline_specs():
    import importlib.util
    spec = importlib.util.spec_from_file_location("br", str(ROOT / "scripts" / "benchmark_routes.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.LLM_SPECS


def generate_offline(n: int) -> list[dict]:
    items = _offline_specs()[: max(1, min(int(n), 30))]
    return [{"factor_id": f"off_{i:02d}", "hypothesis": name,
             "expression": expr, "family": (params or {}).get("family", ""),
             "rationale": rationale}
            for i, (name, expr, params, rationale) in enumerate(items)]


def generate_real(n: int, query: str) -> list[dict]:
    from certalpha.llm_adapter import HypothesisAgent, OpenAICompatClient
    cfg = read_llm_config()
    client = OpenAICompatClient(api_key=cfg["api_key"], base_url=cfg["base_url"],
                                model=cfg["model"], temperature=cfg["temperature"])
    agent = HypothesisAgent(client=client, notes_dir=str(NOTES_DIR), kb_top_k=3)
    out, prior = [], []
    for i in range(max(1, min(int(n), 30))):
        try:
            s = agent.propose([], seq=i + 1, query=query, prior_candidates=prior)
            prior.append({"expression": s.expression, "params": s.params})
            out.append({"factor_id": f"llm_{i:02d}", "hypothesis": s.hypothesis,
                        "expression": s.expression,
                        "family": s.params.get("family", ""),
                        "rationale": s.economic_rationale,
                        "kb_docs": s.source.kb_docs})
        except Exception as e:  # noqa: BLE001
            out.append({"factor_id": f"llm_{i:02d}", "error": f"{type(e).__name__}: {e}"[:160]})
    return out


# ---------------------------------------------------------------------------
# 阶段 3: 单因子回测验证(不开 holdout, 不写全局台账)
# ---------------------------------------------------------------------------
def backtest(expression: str, profile: str) -> dict:
    from certalpha.orchestrator import Orchestrator, config_from_profile
    from certalpha.panel_loader import build_fwd_returns
    from certalpha.spec import FactorSpec, LabelSpec, Source

    b = get_bundle()
    close = b.close[b.codes]
    panel = b.panel.loc[:, (slice(None), b.codes)]
    fwd = build_fwd_returns(close, 5, open_=b.open_[b.codes], timing="next_open")

    spec = FactorSpec(factor_id=f"ui_{int(time.time())}", hypothesis="UI 回测",
                      economic_rationale="网页回测验证", expression=expression.strip(),
                      params={"family": "ui"}, label=LabelSpec(horizon=5),
                      source=Source(kb_docs=["webapp"]))
    cfg = config_from_profile(profile,
                              workdir=tempfile.mkdtemp(prefix="webapp_"),
                              use_global_trial_ledger=False,  # 不污染全局台账
                              holdout_start="")               # 不开封存(严格确认阶段才开)
    orch = Orchestrator(cfg)
    # P0-2: universe_mask 仅在 point_in_time 时启用; snapshot_padded 下强制启用会
    # 删光首快照前全部历史(IC 无定义)。与 d3_confirmation 的 use_pit 判定一致。
    use_pit = b.universe_type == "point_in_time"
    t0 = time.perf_counter()
    r = orch.process(spec, panel, fwd,
                     universe_mask=b.universe_mask if use_pit else None)
    st = r.get("stages", {})
    fc = st.get("fullcheck", {})
    dsr = st.get("dsr_population", {})
    return {
        "factor_id": spec.factor_id,
        "status": r.get("status"),
        "expression": expression.strip(),
        "profile": profile,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "prescreen": {k: st["prescreen"].get(k) if isinstance(st.get("prescreen"), dict) else None
                      for k in ("mean_rankic", "icir", "coverage", "turnover")
                      } if isinstance(st.get("prescreen"), dict) else None,
        "lookahead_ok": "lookahead" in st,
        "walk_forward": {k: fc.get("walk_forward", {}).get(k)
                         for k in ("wf_icir", "worst_seg_z")} if fc else None,
        "dsr": {"probability": fc.get("dsr", {}).get("probability"),
                "sample_size": dsr.get("dsr_sample_size")} if fc else None,
        "pbo": fc.get("pbo", {}).get("pbo") if fc else None,
        "failures": r.get("failures") or st.get("rejection_reasons") or [],
        "stages": list(st.keys()),
    }


# ---------------------------------------------------------------------------
# 阶段 4: 严格确认(子进程, ~45s)
# ---------------------------------------------------------------------------
def confirm() -> dict:
    return {
        "ok": False,
        "error": "CONFIRM_PREREG_REQUIRED",
        "detail": ("旧网页无权读取 holdout；请在主工作台用冻结合同和一次性授权"
                   "提交，任务由独立 confirmation worker 执行。"),
    }


# ---------------------------------------------------------------------------
# 阶段 5: 报告查看
# ---------------------------------------------------------------------------
def report() -> dict:
    from certalpha import trial_ledger as tl
    out = {"certificate": None, "seal": None, "frozen": None,
           "release_manifest": None, "ledger": {}, "rejection": []}
    sp = CERT_DIR / "summary.json"
    if sp.exists():
        out["certificate"] = json.loads(sp.read_text(encoding="utf-8"))
    seals = sorted(SEALS_DIR.glob("campaign_*.json"), key=lambda p: p.stat().st_mtime)
    if seals:
        out["seal"] = json.loads(seals[-1].read_text(encoding="utf-8"))
    fr = sorted(SEALS_DIR.glob("frozen_*.json"), key=lambda p: p.stat().st_mtime)
    if fr:
        out["frozen"] = json.loads(fr[-1].read_text(encoding="utf-8"))
    rm = MANIFESTS_DIR / "release_manifest.json"
    if rm.exists():
        out["release_manifest"] = json.loads(rm.read_text(encoding="utf-8"))
    # 台账统计(研究预算)
    try:
        events = tl.read_events()
        kinds: dict = {}
        for e in events:
            k = e.get("trial_kind") or e.get("event_type") or "?"
            kinds[k] = kinds.get(k, 0) + 1
        out["ledger"] = {"n_events": len(events), "n_trials": tl.read_count(),
                         "by_kind": kinds}
    except Exception:  # noqa: BLE001
        pass
    return out


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------
UI = (Path(__file__).parent / "webapp_ui.html").read_text(encoding="utf-8")


class Handler(BaseHTTPRequestHandler):
    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _html(self):
        body = UI.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/index.html"):
            return self._html()
        if self.path == "/api/llm_config":
            cfg = read_llm_config()
            cfg["api_key"] = ("****" + cfg["api_key"][-4:]) if cfg.get("api_key") else ""
            cfg["configured"] = llm_configured()
            return self._json(cfg)
        if self.path == "/api/report":
            return self._json(report())
        self._json({"ok": False, "error": f"未知路径 {self.path}"}, 404)

    def do_POST(self):  # noqa: N802
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except Exception:  # noqa: BLE001
            body = {}
        p = self.path
        try:
            if p == "/api/llm_config":
                return self._json(write_llm_config(body))
            if p == "/api/llm_test":
                return self._json(llm_test())
            if p == "/api/data_check":
                return self._json({"ok": True, **data_check()})
            if p == "/api/generate":
                n = int(body.get("n", 8))
                real = bool(body.get("real")) and llm_configured()
                query = str(body.get("query", "A股截面因子挖掘 因子构建 异象"))[:200]
                if real:
                    items = generate_real(n, query)
                else:
                    items = generate_offline(n)
                return self._json({"ok": True, "mode": "real" if real else "offline",
                                   "items": items})
            if p == "/api/backtest":
                expr = str(body.get("expression", "")).strip()
                if not expr:
                    return self._json({"ok": False, "error": "expression 为空"}, 400)
                profile = str(body.get("profile", "confirmation_snapshot_padded"))
                return self._json({"ok": True, **backtest(expr, profile)})
            if p == "/api/confirm":
                return self._json(confirm())
        except Exception as e:  # noqa: BLE001
            return self._json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)
        self._json({"ok": False, "error": f"未知路径 {p}"}, 404)

    def log_message(self, fmt, *args):  # noqa: A003
        print(f"[webapp] {fmt % args}")


def llm_test() -> dict:
    from certalpha.llm_adapter import OpenAICompatClient
    cfg = read_llm_config()
    if not cfg.get("api_key"):
        return {"ok": False, "error": "未配置 API Key"}
    t0 = time.perf_counter()
    try:
        client = OpenAICompatClient(api_key=cfg["api_key"], base_url=cfg["base_url"],
                                    model=cfg["model"], temperature=cfg["temperature"])
        client.timeout_s = 20
        reply = client.chat("你是连通性测试。", "请回复 OK")
        return {"ok": True, "reply": reply[:120], "model": cfg["model"],
                "elapsed_s": round(time.perf_counter() - t0, 1)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200],
                "elapsed_s": round(time.perf_counter() - t0, 1)}


def main():
    # R14-安全 P1-11 (post-audit): 旧入口停用闸 — 明文落盘 API key + 无 Origin
    # 校验 + llm_test 可把既有 key 发往任意改过的 base_url (CSRF→外泄链)。
    # 默认拒绝启动; 显式 CERTALPHA_ALLOW_LEGACY_WEBAPP=1 才放行 (兼容旧演示),
    # 生产请走 scripts/workspace_server.py (key 仅内存/随机 token/Origin 严核)。
    import os as _os
    if _os.environ.get("CERTALPHA_ALLOW_LEGACY_WEBAPP") != "1":
        raise SystemExit(
            "[R14 安全停用] scripts/webapp.py 存在 CSRF→API-key 外泄链"
            " (审计 P1-11)。使用 workspace_server.py;"
            " 确需旧入口: CERTALPHA_ALLOW_LEGACY_WEBAPP=1 再启。")
    ap = argparse.ArgumentParser(description="CertAlpha 完整网页应用")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"== CertAlpha 网页应用: http://127.0.0.1:{args.port} ==")
    print(f"   LLM 配置: {'已配置(真实调用)' if llm_configured() else '未配置 → 离线假设库演示'}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
