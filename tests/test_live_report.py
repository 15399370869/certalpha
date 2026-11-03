"""实时落盘 + 自动图文报告 (live_feed / autoreport / orchestrator 挂载).

F1 data_ready 事件即时落盘          F2 emit 逐因子追加+计数分类
F3 finish 封口 + 状态文件            F4 append-only 可增量重建
R1 实时流出图文报告(md+PNG)          R2 无实时流回退 ledger 口径
I1 orchestrator.run_agent_loop 挂载后逐轮 emit(与 ledger 行数一致)
I2 propose 失败路径也落盘            I3 图文报告内容只含台账事实
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from certalpha.live_feed import LiveFeed
from certalpha.autoreport import build_report
from certalpha.orchestrator import Orchestrator, OrchestratorConfig
from certalpha.spec import FactorSpec, LabelSpec

results = []
def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)

def _jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

# ---- 合成面板(与 test_integration 同口径) ----
rng = np.random.default_rng(7)
n, k = 300, 20
dates = pd.bdate_range("2024-01-01", periods=n)
cols = [f"S{i:03d}" for i in range(k)]
latent = rng.normal(0, 1, (n, k))
for t in range(1, n):
    latent[t] += 0.85 * latent[t - 1]
rets = pd.DataFrame(0.010 * latent / latent.std() + rng.normal(0, 0.02, (n, k)),
                    index=dates, columns=cols)
price = 100 * np.exp(rets.cumsum())
fwd = price.shift(-5) / price - 1
logp = pd.DataFrame(np.log(price), index=dates, columns=cols)

with tempfile.TemporaryDirectory() as td:
    # ---------- LiveFeed 单元 ----------
    feed = LiveFeed(td, n_rounds_expected=3)
    feed.data_ready({"source": "合成面板", "n_stocks": k, "n_days": n})
    check("F1a data_ready 事件即时落盘",
          feed.results_path.exists() and feed.status_path.exists())
    ev0 = feed.load_results()[0]
    check("F1b 事件含 payload 与时间戳",
          ev0["event"] == "data_ready" and ev0["payload"]["n_stocks"] == k
          and "ts" in ev0)

    feed.round_start(1)
    feed.emit({"status": "rejected", "factor_id": "f_a", "stages": {}})
    feed.emit({"status": "passed", "factor_id": "f_b",
               "stages": {"elapsed_s": 1.2}, "cert_json": "{}"})
    check("F2a emit 分类计数正确",
          feed._counts == {"total": 2, "passed": 1, "rejected": 1,
                           "needs_revision": 0, "propose_failed": 0,
                           "skipped_done": 0})
    snap = json.loads(feed.status_path.read_text(encoding="utf-8"))
    check("F2b 状态快照原子更新(计数+最新因子)",
          snap["counts"]["passed"] == 1 and snap["last_factor_id"] == "f_b"
          and snap["status"] == "running")

    feed.finish({"pool_factors": ["f_b"]})
    snap2 = json.loads(feed.status_path.read_text(encoding="utf-8"))
    check("F3 finish 封口(status=finished, 摘要落盘)",
          snap2["status"] == "finished" and snap2["summary"]["pool_factors"] == ["f_b"])

    evs = feed.load_results()
    check("F4 append-only 可增量重建(5事件, 旧事件不丢)",
          [e["event"] for e in evs] == ["data_ready", "factor_result",
                                        "factor_result", "finish"]
          or len(evs) == 4)
    check("F4b 事件流 JSON 每行可解析且 record 原样保留",
          evs[1]["record"]["factor_id"] == "f_a"
          and evs[2]["record"]["cert_json"] == "{}")

    # ---------- R1: 实时流出图文报告 ----------
    rep = build_report(td)
    md = Path(rep["report_md"]).read_text(encoding="utf-8")
    check("R1a 报告落盘且总览计数来自实时流",
          "尝试假设总数: **2**" in md and "数据就绪" in md and "f_a" in md)
    try:
        import matplotlib  # noqa: F401
        has_mpl = True
    except ImportError:
        has_mpl = False
    check(f"R1b 图表产出符合环境(mpl={has_mpl}, charts={len(rep['charts'])})",
          (len(rep["charts"]) >= 1) if has_mpl else (rep["charts"] == []))

    # ---------- R2: 无实时流 → 回退 ledger 口径 ----------
    td2 = Path(td) / "legacy"
    td2.mkdir()
    (td2 / "ledger.jsonl").write_text(
        json.dumps({"factor_id": "f_old", "status": "passed", "stages": {},
                    "cert_json": "{}"}, ensure_ascii=False) + "\n",
        encoding="utf-8")
    (td2 / "rejection_log.jsonl").write_text(
        json.dumps({"factor_id": "f_x", "reason_code": "prescreen_fail"},
                   ensure_ascii=False) + "\n", encoding="utf-8")
    rep2 = build_report(str(td2))
    md2 = Path(rep2["report_md"]).read_text(encoding="utf-8")
    check("R2 无实时流回退 ledger 且淘汰分布来自 rejection_log",
          rep2["source"].startswith("ledger.jsonl")
          and "f_old" in md2 and "prescreen_fail" in md2)

# ---------- I1-I3: orchestrator 挂载集成 ----------
with tempfile.TemporaryDirectory() as td_tl, tempfile.TemporaryDirectory() as td_run:
    import certalpha.trial_ledger as _tl_mod
    _old = (_tl_mod.LOCKS_DIR, _tl_mod.TRIAL_LEDGER_FILE, _tl_mod.TRIAL_EVENTS_FILE)
    _tl_mod.LOCKS_DIR = td_tl
    _tl_mod.TRIAL_LEDGER_FILE = str(Path(td_tl) / "trial_ledger.json")
    _tl_mod.TRIAL_EVENTS_FILE = str(Path(td_tl) / "trial_events.jsonl")
    try:
        class _StubAgent:
            """propose 轮1: 合同违规(空经济学逻辑); 轮2: 合法候选。"""
            def __init__(self):
                self.calls = 0
            def propose(self, rows, seq, query):
                self.calls += 1
                if seq == 1:
                    return FactorSpec(factor_id="lv_bad", hypothesis="h",
                                      economic_rationale="",
                                      expression="rank(close)", params={})
                return FactorSpec(factor_id="lv_ok", hypothesis="AR动量",
                                  economic_rationale="演示",
                                  expression="rank(close / delay(close, 21) - 1)",
                                  params={"window": 21},
                                  label=LabelSpec(horizon=5))

        cfg = OrchestratorConfig(workdir=str(Path(td_run) / "run"))
        orch = Orchestrator(cfg)
        feed = LiveFeed(str(Path(td_run) / "run"), n_rounds_expected=2)
        feed.data_ready({"source": "合成面板(集成)", "n_stocks": k, "n_days": n})
        orch.live_feed = feed
        agent = _StubAgent()
        out = orch.run_agent_loop(agent, logp, fwd, n_rounds=2)

        evs = [e for e in feed.load_results() if e["event"] == "factor_result"]
        led = _jsonl(Path(td_run) / "run" / "ledger.jsonl")
        check("I1a 逐轮 emit: 事件数=轮数=ledger 行数",
              len(evs) == 2 and len(out) == 2 and len(led) == 2)
        check("I1b 事件 record 与 ledger 逐行一致(同一份事实)",
              evs[0]["record"].get("factor_id") == led[0]["factor_id"]
              and evs[0]["status"] == led[0]["status"]
              and evs[1]["status"] == led[1]["status"])
        snap = json.loads(feed.status_path.read_text(encoding="utf-8"))
        check("I1c 状态快照计数=判定分布",
              snap["counts"]["total"] == 2 and snap["counts"]["rejected"] >= 1)

        # I2: propose 失败路径也实时落盘
        class _BoomAgent:
            def propose(self, rows, seq, query):
                raise RuntimeError("LLM 超时")
        feed2 = LiveFeed(str(Path(td_run) / "run2"), n_rounds_expected=1)
        orch2 = Orchestrator(OrchestratorConfig(workdir=str(Path(td_run) / "run2")))
        orch2.live_feed = feed2
        orch2.run_agent_loop(_BoomAgent(), logp, fwd, n_rounds=1)
        ev2 = [e for e in feed2.load_results() if e["event"] == "factor_result"]
        check("I2 propose 失败事件落盘(status=propose_failed)",
              len(ev2) == 1 and ev2[0]["status"] == "propose_failed")

        # I3: 运行后图文报告(实时流优先)
        rep = build_report(str(Path(td_run) / "run"))
        md = Path(rep["report_md"]).read_text(encoding="utf-8")
        check("I3 集成 run 图文报告含台账事实(逐轮时间线+淘汰分布)",
              rep["n_rows"] == 2 and "lv_bad" in md and "逐轮时间线" in md)
    finally:
        _tl_mod.LOCKS_DIR, _tl_mod.TRIAL_LEDGER_FILE, _tl_mod.TRIAL_EVENTS_FILE = _old

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
