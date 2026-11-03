"""CertAlpha 研究工作台服务器 — 静态前端 + /api/workspace/* 后端(标准库实现).

架构(对应工作台规范第十二节):
    ResearchRunner
    ├── PythonScriptRunner   真实脚本执行(venv python + data/exp_data 快照)
    └── OfflineDemoRunner    离线内置演示回退(合成面板, 明确标注"演示数据")

启动:
    .venv/Scripts/python scripts/workspace_server.py [--port 8600]
    # 若 webapp-ui/dist 存在则同时托管前端; 否则仅 API(开发模式用 vite 代理)

安全:
    - API Key 只存进程内存, 不落盘/不回显/不进历史与报告
    - 运行记录与报告快照绑定 runId + 指纹 + stdout/stderr
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT))

from certalpha._paths import CACHE_DIR, RUNS_DIR  # noqa: E402

WORKDIR = Path(RUNS_DIR) / "workspace"
# 测试钩子: CERTALPHA_HISTORY 可指向临时台账(链预算/幂等测试用), 默认不变
HISTORY_FILE = Path(os.environ.get("CERTALPHA_HISTORY") or (WORKDIR / "history.jsonl"))
PENDING_FILE = WORKDIR / "pending_confirm.jsonl"   # 预筛通过 → 待确认队列(ast_hash 去重)
DIST_DIR = PKG_ROOT / "webapp-ui" / "dist"
PORT_DEFAULT = 8600


def _decode_stream(data: bytes | None) -> str:
    """子进程输出解码 —— 回测乱码根因修复(2026-10-06)。

    旧实现 subprocess.run(..., text=True, encoding="utf-8") 直接按 utf-8 解码, 而中文
    Windows 上子进程未设 PYTHONUTF8 时 stdout 默认 cp936 写出, 中文全变 mojibake
    (report_snapshot 的 note 显示为 "Top-10 ��ͷ���, ���߳ɱ0.155%/...")。
    先按 utf-8 严格解; 失败说明是本地码页字节, 转按 GBK 兜底, 保证可读。
    """
    if not data:
        return ""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("gbk", errors="replace")

# 多 provider 注册表：配置可落盘，API key 只存当前进程内存。
PROVIDERS_FILE = WORKDIR / "providers.json"
FAVORITES_FILE = WORKDIR / "favorites.json"   # 用户收藏(策略名/历史 runId 两类)
CHAT_SESSIONS_FILE = WORKDIR / "chat_sessions.json"  # 会话历史(不含 API Key/线程对象)
# 与前端附件额度配套的服务端消息上限。即使绕过网页直接调用 API，
# 也不能把任意大文本灌入会话并挤爆模型上下文或会话历史文件。
MAX_CHAT_MESSAGE_CHARS = 120_000
_PROVIDER_KEYS: dict[str, str] = {}

_HERE = Path(__file__).resolve().parent
VENV_PYTHON = PKG_ROOT / ".venv" / "Scripts" / "python.exe"
PYTHON = str(VENV_PYTHON if VENV_PYTHON.exists() else sys.executable)

# 离线演示候选(公式仅用工程白名单算子; 引用状态由真实 RAG 检索判定)
DEMO_FACTORS = [
    {
        "id": "ws_reversal_21", "name": "21日反转因子", "family": "reversal",
        "expression": "rank(-ts_delta(close, 21))",
        "economic_rationale": "行为偏差: 短期过度反应后的修正——过去21日累计涨幅"
                              "过高的股票后续倾向回落(机制: 行为偏差/过度反应)",
        "mechanism": "行为偏差", "rag_query": "反转 乖离回归 过度反应",
        "math": "ts_delta(close, 21) 度量21日价格变动的一阶差分, 外层 rank 把横截面"
                "映射到 [0,1] 均匀分布——保证不同价位股票可比(无量纲化), 且对极端值稳健。",
        "econ": "行为金融: 投资者对短期大涨存在追涨与过度反应(博彩偏好/锚定调整不足), "
                "信息过载下价格先超调后回归, 形成可预测的负向修正。",
        "finance": "组合方向: 表达式取负后做多过去21日超跌、做空超涨; 超额收益来源是"
                   "过度反应修正的定价偏差, 代价是反转崩溃期的高换手与动量冲击风险。",
    },
    {
        "id": "ws_lowvol_20", "name": "低波动因子", "family": "lowvol",
        "expression": "rank(-ts_std(close / delay(close, 1) - 1, 20))",
        "economic_rationale": "风险溢价: 低波动股票承担更少风险却历史获得更高"
                              "风险调整收益(机制: 风险溢价/彩票偏好)",
        "mechanism": "风险溢价", "rag_query": "低波动 波动率溢价 低波异象",
        "math": "close/delay(close,1)-1 为日收益率, ts_std(·,20) 是20日滚动波动率——"
                "二阶矩的时序估计; rank(-·) 使低波动股票取高排名, 横截面可比且稳健。",
        "econ": "行为机制: 投资者偏好彩票型资产(高波动), 系统性推高其价格压低未来收益; "
                "机构受委托约束回避高波动资产, 低波动股票被持续低配。",
        "finance": "组合方向: 做多低波动、做空高波动; 收益来源为 lottery-demand 压价的"
                   "风险溢价反转, 需关注牛市末段的动量撞车与 Beta 暴露。",
    },
    {
        "id": "ws_momentum_22", "name": "22日动量因子", "family": "momentum",
        "expression": "rank(close / delay(close, 22) - 1)",
        "economic_rationale": "信息扩散: 信息缓慢扩散形成趋势延续, 过去22日"
                              "强者恒强(机制: 信息扩散/动量)",
        "mechanism": "信息扩散", "rag_query": "动量 趋势延续 均线",
        "math": "close/delay(close,22)-1 为22日对数收益率的离散近似(比值构造保证无量纲), "
                "rank 后形成截面排序; 时序窗口捕捉月度尺度的趋势分量。",
        "econ": "信息扩散: 分析师覆盖不足与投资者注意力有限, 使新信息在数周内缓慢"
                "定价, 价格对公开信息的反应不足(underreaction)产生漂移。",
        "finance": "组合方向: 做多过去22日强势股; A 股月度动量历史上较弱(易反转), "
                   "收益来源与持续性须以 DSR/PBO/holdout 验证为准。",
    },
]


# ---------------------------------------------------------------------------
# ResearchRunner 双轨
# ---------------------------------------------------------------------------

def _detect_execution_mode() -> str:
    cache = Path(CACHE_DIR)
    if cache.is_dir():
        n_csv = len(list(cache.glob("*.csv")))
        if n_csv >= 50:
            return "python_script"
    # Wind 世界就位(data_wind parquet 主表)同样开启真实回测模式
    try:
        from certalpha.wind_loader import wind_available
        if wind_available():
            return "python_script"
    except Exception:  # noqa: BLE001
        pass
    return "offline_demo"


# ---------------------------------------------------------------------------
# 拒绝卡修订闭环 (用户裁定 2026-10-12; 台账 docs/裁定台账_拒绝卡修订闭环_20261012.md)
# 预注册验收: ①修订链100%带parent指针 ②每链K≤3 ③修订后仍拒原样保留
#   ④无人工授权不执行 ⑤既有台账回读不破 ⑥阈值冻结 ⑦不碰sealed holdout
REVISE_MAX_CHAIN = 3


def _history_rows() -> list[dict]:
    """全量读取运行台账(内存内), 供修订链预算与去重查询。"""
    if not HISTORY_FILE.exists():
        return []
    out: list[dict] = []
    for line in HISTORY_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001 — 坏行跳过, 不阻塞
            continue
    return out


_REVISE_SYSTEM = """你是量化因子修订助手。对一个**已被预筛拒绝**的因子候选给出**一个**修订候选。
只输出一个 JSON 对象, 字段:
{"expression": "...", "family": "...", "hypothesis": "...", "mechanism": "...",
 "mechanism_changed": false, "change_summary": "...", "rationale": "..."}

算子白名单: rank/delay/ts_mean/ts_std/ts_delta/corr/slp/ts_sum/ts_max/ts_min/
ts_quantile/ts_count/ema/wma/ts_rank/idx_max/idx_min/resi/rsquare/sign/clip,
四则运算与 abs 可用; 窗口用数字字面量(1..250), 嵌套深度<=5, 算子调用<=12。

硬规则(违反即废):
1. 只允许修改一处(单一变量原则, 便于归因): 窗口档位(3/5/10/20/21/40/60/120)、
   聚合方向(加减号/rank/ts_rank)、等价表达改写、或加中性化(rank/demean)。
2. 严禁擦阈值式调参: 不得为刚好通过 |RankIC|/ICIR 阈值而微调参数;
   不得询问、引用或写入任何阈值数字; 不得在表达式中嵌入条件/筛选/循环。
3. 必须保留原候选的经济机制; 若确需更换机制, 置 mechanism_changed=true 并在
   rationale 中明确声明: 更换了什么机制、为什么原机制下该表达式不成立。
4. 截面可比: 需含 rank/ts_rank/rsquare/sign/idx_*/ts_count、比值或
   ts_std/ts_delta/corr/slp 等成分; 禁止裸价格水平量(如 close-5)。
5. 不得引入未来信息/前视, 只用 t 及以前的数据; 字段只能来自允许字段列表。
6. 研究纪律: 禁止只把窗口从 N 改成 N±1 的同质微调; 若结构完全无法改进,
   可原样返回并把 change_summary 写成 无实质改进空间。
7. 这是研究层修订建议: 不预测通过, 不声称会提高收益。
8. 只输出 JSON, 无任何前后缀文字。"""


class ResearchRunner:
    """后台执行器: prescreen/confirm 走子进程; ai_generate 进程内线程(真 LLM API)。"""


    def __init__(self):
        self.runs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.mode = _detect_execution_mode()

    # ------------------------------------------------------------------
    def start(self, kind: str, factor: dict, llm: dict | None = None,
              lineage: dict | None = None) -> dict:
        run_id = f"ws_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        run_dir = WORKDIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        # 单点假设检测: 与上一轮对比改动维度, 实验便签记录当前轮假设
        _exp_warnings: list[str] = []
        try:
            from certalpha.experiment_protocol import (load_state, detect_variable_changes)
            from certalpha._paths import RUNS_DIR
            _exp_state = load_state(RUNS_DIR)
            _exp_warnings = detect_variable_changes(
                _exp_state.get("last"), factor).get("warnings", [])
        except Exception:
            pass
        rec = {
            "runId": run_id, "kind": kind,
            "status": "queued",
            # 方案(用户贴文 P0-8, 2026-10-06): 生成期的数据源/股票池/目标族
            # 必须随 run 记录保留, 否则点击预筛会静默回落 static(语义漂移)。
            "factor": {**{k: factor.get(k, "") for k in
                          ("id", "name", "expression", "family",
                           "hypothesis", "mechanism")},
                       "data_source": factor.get("data_source") or "static",
                       "universe": factor.get("universe") or "",
                       "target_family": factor.get("target_family") or "",
                       "subfamily": factor.get("subfamily") or "",
                       "generation_query": factor.get("generation_query") or ""},
            "dateRange": {"start": factor.get("start_date") or "",
                          "end": factor.get("end_date") or ""},
            "startedAt": _now(), "finishedAt": None,
            "stdout": "", "stderr": "", "exitCode": None,
            "executionMode": ("既有 Python 脚本" if self.mode == "python_script"
                              else "离线内置演示回退"),
            "demo": self.mode != "python_script",
            "result": None,
            "experiment": {
                "operation": factor.get("experiment_operation") or "自动",
                "hypothesis": factor.get("experiment_hypothesis") or "",
                "changes": factor.get("experiment_changes") or [],
                "expected": factor.get("experiment_expected") or "",
                "warnings": _exp_warnings,
            },
        }
        # 拒绝卡修订闭环(用户裁定 2026-10-12): 血缘随 rec 走, 落盘见 _append_history
        if lineage:
            rec["lineage"] = lineage
        with self.lock:
            self.runs[run_id] = rec
        if kind == "ai_generate":
            threading.Thread(target=self._run_ai, args=(rec, llm or {}),
                             daemon=True).start()
            return rec
        cmd = [PYTHON, str(_HERE / "_ws_run_factor.py"),
               "--mode", "prescreen" if kind == "prescreen" else "confirm",
               "--factor-id", rec["factor"]["id"] or run_id,
               "--name", rec["factor"]["name"],
               "--expression", rec["factor"]["expression"],
               "--family", rec["factor"]["family"] or "price_volume",
               "--hypothesis", rec["factor"]["hypothesis"],
               "--mechanism", rec["factor"]["mechanism"],
               "--workdir", str(run_dir)]
        if factor.get("start_date"):
            cmd += ["--start-date", str(factor["start_date"])]
        if factor.get("end_date"):
            cmd += ["--end-date", str(factor["end_date"])]
        # 数据源透传: wind = 学校平台 Wind 日线世界 (用户裁定 2026-09-13, 禁 akshare)
        ds = factor.get("data_source") or "static"
        if ds not in ("static", "wind"):
            ds = "static"
        if ds == "wind":
            cmd += ["--data-source", "wind",
                    "--universe", str(factor.get("universe") or "zz1000")]
        if self.mode != "python_script":
            cmd.append("--demo")
        threading.Thread(target=self._run, args=(rec, cmd, run_dir),
                         daemon=True).start()
        return rec

    # ------------------------------------------------------------------
    def _run_ai(self, rec: dict, llm: dict):
        """AI 生成候选(真 LLM API): HypothesisAgent + 原理闸门, 进程内线程。"""
        from certalpha.hermes_bridge import HermesBridge
        rec["status"] = "running"
        rec["executionMode"] = f"真实 LLM API（{llm.get('provider', 'bai')} · {llm.get('model') or 'deepseek-v4-flash'}）"
        try:
            from certalpha.llm_adapter import HypothesisAgent, OpenAICompatClient
            from certalpha._paths import NOTES_DIR
            client = OpenAICompatClient(
                api_key=llm["api_key"],
                base_url=(llm.get("endpoint") or "https://api.b.ai/v1").rstrip("/"),
                model=llm.get("model") or "deepseek-v4-flash",
                temperature=float(llm.get("temperature") if llm.get("temperature") is not None else 0.7),
            )
            agent = HypothesisAgent(client=client, notes_dir=str(NOTES_DIR), kb_top_k=3,
                                  bridge=HermesBridge().load())
            # A3 治理开关: 侧栏"严格模式·证据不足即停止" → 双源无证据/KB不可用时阻断
            agent.rag_strict = bool(llm.get("rag_strict"))
            # 数据源/目标族随生成全程透传 (用户贴文 P0-4/P0-8, 2026-10-06):
            # 提示词按能力合同组装, 生成结果回写同一数据源, 防止预筛静默回落。
            _src = rec.get("factor") or {}
            _ds = str(_src.get("data_source") or "static")
            _target = _src.get("target_family") or None
            from certalpha.factor_contract import (
                capability_hash, contract_violations)
            spec = agent.propose([], seq=1, data_source=_ds, target_family=_target)
            # 两步预检 (贴文): ①能力合同(无需面板) ②编译期 AST/语法/白名单
            compile_error = ""
            try:
                _viol = [v for v in contract_violations(spec.expression, _ds)
                         if v != "__unparsable__"]
                if _viol:
                    raise ValueError(
                        f"字段不在 {_ds} 能力合同内: {', '.join(_viol)} "
                        f"(该数据源可生成字段见提示词第5条)")
                import pandas as _pd
                from certalpha.orchestrator import compile_expression
                compile_expression(spec, _pd.DataFrame())   # 仅编译期校验, 不求值
            except Exception as e:  # noqa: BLE001
                compile_error = f"{type(e).__name__}: {str(e)[:200]}"
            principle = spec.params.get("principle", {})
            from certalpha.principles import explain_principles
            explain = explain_principles(spec, client)
            rec["factor"] = {
                "id": spec.factor_id, "name": f"AI候选 · {spec.params.get('family', '?')}",
                "expression": spec.expression, "family": str(spec.params.get("family", "")),
                "hypothesis": spec.hypothesis, "mechanism": str(spec.params.get("mechanism", "")),
                "economic_rationale": spec.economic_rationale,
                "kb_docs": list(spec.source.kb_docs),
                "principle": principle, "explain": explain,
                "model": f"{getattr(agent, 'last_provider', '?')}/{getattr(agent, 'last_model', '?')}",
                "prompt_hash": getattr(agent, "last_prompt_hash", ""),
                # 透传(贴文 P0-8): 后续预筛/回测必须复用同一数据源与股票池
                "data_source": _ds, "universe": _src.get("universe") or "",
                "target_family": _target or "", "subfamily": _src.get("subfamily") or "",
                "allowed_fields_hash": capability_hash(_ds),
            }
            # 90 天过期门禁: 生成页显示"证据已过期"状态 (用户方案 2026-10-06)
            try:
                from certalpha.evidence_ttl import gate as _ev_gate
                _eg = _ev_gate()
                rec["evidenceGate"] = _eg
                rec["factor"]["evidence_status"] = _eg["status"]
            except Exception as _be:  # noqa: BLE001
                rec["factor"]["evidence_status"] = f"gate_error: {str(_be)[:80]}"
            rec["stdout"] = (
                f"[AI 生成] model={getattr(agent, 'last_model', '?')} "
                f"prompt_hash={getattr(agent, 'last_prompt_hash', '')}\n"
                f"[RAG 引用] {', '.join(spec.source.kb_docs) or '(无)'}\n"
                f"[原理闸门] critic_used={principle.get('critic_used')} "
                f"mechanism={principle.get('mechanism')} "
                f"alignment={principle.get('alignment')} math_sanity={principle.get('math_sanity')}\n"
                f"[表达式]\n{spec.expression}"
            )
            if compile_error:
                rec["status"] = "rejected"
                rec["stderr"] = compile_error
                rec["result"] = {"reason": f"AI 候选表达式编译失败: {compile_error[:160]}",
                                 "compile_error": compile_error}
            else:
                rec["status"] = "success"
                rec["result"] = {"reason": "AI 候选生成成功(未经回测, 须运行预筛/严格确认)"}
        except Exception as e:  # noqa: BLE001 — 失败显式呈现, 不静默回退
            rec["status"] = "failed"
            rec["stderr"] = f"{type(e).__name__}: {e}"
            rec["result"] = {"reason": f"AI 生成失败: {str(e)[:200]}"}
        # 故障知识库: AI 生成失败 → 自动写 incident_*.md
        try:
            if rec["status"] == "failed":
                from certalpha.incident import log_incident
                _res = rec.get("result") or {}
                log_incident(
                    rec.get("runId", ""), rec.get("kind", ""), rec["status"],
                    reason=str(_res.get("reason", "") or ""),
                    stderr=str(rec.get("stderr", "") or ""),
                    factor_expr=str((rec.get("factor") or {}).get("expression", "")),
                    family=str((rec.get("factor") or {}).get("family", "")),
                )
        except Exception:
            pass  # 故障记录失败不阻塞运行
        rec["exitCode"] = 0 if rec["status"] == "success" else 1
        rec["finishedAt"] = _now()
        run_dir = WORKDIR / rec["runId"]
        self._snapshot_report(rec, run_dir)
        self._append_history(rec)
        try:
            _log_learning(rec["runId"])
        except Exception:
            pass  # 学习沉淀失败不阻塞运行
        try:
            _save_knowledge_card(rec["runId"])
        except Exception:
            pass  # 知识卡片生成失败不阻塞运行
        try:
            from certalpha.kb_indexer import update_and_render
            update_and_render()
        except Exception:
            pass  # 知识摘要索引更新失败不阻塞运行

    def _run(self, rec: dict, cmd: list, run_dir: Path):
        rec["status"] = "running"
        try:
            # 乱码根因修复(2026-10-06): ①给子进程显式 UTF-8 环境(计划任务/服务启动时
            # 继承不到 PYTHONUTF8), ②解码先 utf-8 严格、失败再按本地码页兜底。
            child_env = {**os.environ, "PYTHONUTF8": "1",
                         "PYTHONIOENCODING": "utf-8"}
            proc = subprocess.run(cmd, capture_output=True,
                                  timeout=1200, cwd=str(PKG_ROOT),
                                  env=child_env)
            out = _decode_stream(proc.stdout)
            err = _decode_stream(proc.stderr)
            rec["stdout"] = _strip_ws_result(out)[-8000:]
            rec["stderr"] = err[-4000:]
            rec["exitCode"] = proc.returncode
            result = None
            for line in reversed(out.splitlines()):
                if line.startswith("##WS_RESULT## "):
                    result = json.loads(line[len("##WS_RESULT## "):])
                    break
            if result is None:
                rec["status"] = "failed"
                rec["result"] = {"reason": "未取得运行结果(见 stderr)"}
            else:
                rec["result"] = result
                rec["status"] = result.get("status", "failed")
        except subprocess.TimeoutExpired:
            rec["status"] = "failed"
            rec["stderr"] = "运行超时(1200s)"
            rec["exitCode"] = -1
        except Exception as e:  # noqa: BLE001
            rec["status"] = "failed"
            rec["stderr"] = f"{type(e).__name__}: {e}"
            rec["exitCode"] = -1
        # 故障知识库: 失败/异常 → 自动写 incident_*.md
        try:
            if rec["status"] == "failed" or rec["exitCode"] not in (0, None):
                from certalpha.incident import log_incident
                _res = rec.get("result") or {}
                log_incident(
                    rec.get("runId", ""), rec.get("kind", ""), rec["status"],
                    reason=str(_res.get("reason", "") or ""),
                    stderr=str(rec.get("stderr", "") or ""),
                    factor_expr=str((rec.get("factor") or {}).get("expression", "")),
                    family=str((rec.get("factor") or {}).get("family", "")),
                )
        except Exception:
            pass  # 故障记录失败不阻塞运行
        rec["finishedAt"] = _now()
        self._snapshot_report(rec, run_dir)
        self._append_history(rec)
        try:
            _log_learning(rec["runId"])
        except Exception:
            pass  # 学习沉淀失败不阻塞运行
        try:
            _save_knowledge_card(rec["runId"])
        except Exception:
            pass  # 知识卡片生成失败不阻塞运行
        try:
            from certalpha.kb_indexer import update_and_render as _upd
            _upd()
        except Exception:
            pass  # 知识摘要索引更新失败不阻塞运行

    # ------------------------------------------------------------------
    def _snapshot_report(self, rec: dict, run_dir: Path):
        """报告快照: 与 runId/参数/指纹/stdout 绑定, 落盘可追溯。"""
        r = rec.get("result") or {}
        fp = r.get("fingerprints", {})
        snap = {
            "runId": rec["runId"], "kind": rec["kind"], "status": rec["status"],
            "factor": rec["factor"], "metrics": r.get("metrics", {}),
            "series": r.get("series", {}), "chart": r.get("chart", {}),
            "reason": r.get("reason", ""), "fingerprints": fp,
            "n_trials": r.get("n_trials"), "elapsed_s": r.get("elapsed_s"),
            "data": r.get("data", {}), "fwd_timing": r.get("fwd_timing"),
            "universe_warning": r.get("universe_warning", ""),
            "executionMode": rec["executionMode"],
            "stdout": _strip_ws_result(rec["stdout"])[-2500:], "stderr": rec["stderr"][-1200:],
            "exitCode": rec["exitCode"],
            "startedAt": rec["startedAt"], "finishedAt": rec["finishedAt"],
        }
        if rec.get("lineage"):
            snap["lineage"] = rec["lineage"]
        if r.get("proposal"):
            snap["proposal"] = r["proposal"]
        (run_dir / "report_snapshot.json").write_text(
            json.dumps(snap, ensure_ascii=False, indent=1), encoding="utf-8")
        md = ["# CertAlpha 报告快照"]
        md += ["", f"> runId `{snap['runId']}` ｜ 状态 **{snap['status']}** ｜ "
               f"执行方式 {snap['executionMode']} ｜ 耗时 {snap['elapsed_s']}s",
               "", f"- 判定说明: {snap['reason']}",
               f"- 代码指纹: `{(fp.get('code') or '')[:16]}…`",
               f"- 数据指纹: `{(fp.get('data') or '')[:16]}…`",
               f"- 协议指纹: `{(fp.get('protocol') or '')[:16]}…`"
               f"（{fp.get('protocol_name')} · {fp.get('protocol_version')}）",
               f"- trial ledger: 全局累计 {snap['n_trials']} 次假设尝试",
               "", "| 指标 | 数值 |", "|---|---|"]
        for k, v in (snap["metrics"] or {}).items():
            md.append(f"| {k} | {v} |")
        md += ["", "## stdout（运行尾部）", "", "```", snap["stdout"][-1500:] or "(空)",
               "```", "", "## 声明", "",
               "历史回测不代表未来收益，CertAlpha 不构成投资建议，也不会自动下单。"]
        (run_dir / "report_snapshot.md").write_text("\n".join(md),
                                                    encoding="utf-8")

    def _append_history(self, rec: dict):
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        entry = {k: rec.get(k) for k in
                 ("runId", "kind", "status", "startedAt", "finishedAt",
                  "executionMode", "demo", "factor")}
        entry["reason"] = (rec.get("result") or {}).get("reason", "")
        # 修订链血缘: parent 指针 + 链序号(预注册验收①: 修订链100%有parent指针)
        if rec.get("lineage"):
            entry["lineage"] = rec["lineage"]
        # O3: 池名实不符警告随行落盘(历史页可见, 报告可审计)
        _uw = (rec.get("result") or {}).get("universe_warning")
        if _uw:
            entry["universe_warning"] = _uw
        _data = (rec.get("result") or {}).get("data") or {}
        entry["data_universe"] = _data.get("universe") or ""
        entry["data_stocks"] = _data.get("stocks")
        # 排序/筛选支持: 关键指标随行落盘(历史页可按 RankIC/ICIR/DSR 等排序)
        _res = rec.get("result") or {}
        _m = _res.get("metrics") or {}
        _ch = (_res.get("chart") or {})
        entry["metrics"] = {k: _m.get(k) for k in
                            ("rankic", "icir", "coverage", "dsr", "pbo", "turnover",
                             # 读数升级 #4/#5/#7/#8: 新读数随行落盘(历史页可排序/展示)
                             "monotonicity_pvalue", "signal_halflife_days",
                             "trial_budget_ratio", "frozen_out_of_set_share",
                             # O2+O5: 平台口径复刻读数随行落盘
                             "plat_total_ret", "plat_ann_ret", "plat_sharpe",
                             "plat_max_dd", "plat_win_rate")}
        entry["metrics"]["sharpe"] = _ch.get("sharpe", _m.get("sharpe"))
        entry["metrics"]["max_dd"] = _ch.get("max_dd", _m.get("max_dd"))
        # O1: 协议指纹落盘 —— 历史行必须可回溯到产生它的研究协议
        # (预筛阈值/标签/统计参数变更 ⇒ protocol_hash 变 ⇒ 跨协议比较可审计)。
        res = rec.get("result") or {}
        fp = res.get("fingerprints") or {}
        entry["protocol_hash"] = res.get("protocol_hash") or fp.get("protocol", "")
        entry["protocol_name"] = fp.get("protocol_name", "") or ""
        entry["protocol_version"] = fp.get("protocol_version", "") or ""
        # O2: 失败原因可诊断 —— stderr 尾部随行落盘, 不再「见 stderr」却无 stderr
        entry["stderr_tail"] = (rec.get("stderr") or "")[-500:]
        # O3: 实验协议 —— 便签记录 + 最优版本更新 (结构化失败实验)
        try:
            from certalpha.experiment_protocol import (load_state, save_state,
                                                       record_note, update_best,
                                                       needs_rollback)
            from certalpha._paths import RUNS_DIR
            _exp_state = load_state(RUNS_DIR)
            record_note(rec.get("runId", ""), rec.get("factor") or {},
                        rec.get("experiment"), rec.get("result"),
                        _exp_state)
            entry["protocol_check"] = {
                "best_updated": update_best(rec, _exp_state),
                "needs_rollback": needs_rollback(rec, _exp_state),
            }
            save_state(_exp_state, RUNS_DIR)
        except Exception:
            pass  # 实验协议记录失败不阻塞运行
        with open(HISTORY_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _now_ms() -> str:
    """毫秒级时间戳(排序用): 2026-08-29 19:23:51.123 — 消息/事件精确排序,
    避免秒级并列时工具事件错排到用户消息之前。"""
    t = time.time()
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) +         f".{int((t % 1) * 1000):03d}"


# ---------------------------------------------------------------------------
# 数据装配(overview / factors)
# ---------------------------------------------------------------------------

def _overview() -> dict:
    from certalpha import manifests as mf
    n_modules = len(list((PKG_ROOT / "certalpha").glob("*.py")))
    data_range = {"stocks": 0, "start": "", "end": "", "source": "未检测到本地快照"}
    cache = Path(CACHE_DIR)
    if cache.is_dir():
        csvs = sorted(cache.glob("*.csv"))
        data_range["stocks"] = max(len(csvs) - 2, 0)   # 去掉 codes/fetch_status
        probe = next((c for c in csvs if _is_quote_csv(c)), None)
        if probe:
            lines = probe.read_text(encoding="utf-8", errors="replace").splitlines()
            if len(lines) > 2:
                data_range.update(start=lines[1].split(",")[0][:10],
                                  end=lines[-1].split(",")[0][:10])
                data_range["source"] = "本地HS300后复权快照(演示读数)"
    tests = {"passed": None, "total": None}
    tc = Path(__file__).resolve().parents[2] / "data" / "manifests" / "test_count.json"
    # C1: 隔离清单优先 (共享 legacy 为退役兜底显示)。
    try:
        from certalpha.test_manifest import manifest_path as _mp
        _iso = _mp(create=False)
        if _iso.is_file():
            tc = _iso
    except Exception:  # noqa: BLE001
        pass
    if tc.exists():
        try:
            t = json.loads(tc.read_text(encoding="utf-8"))
            tests = {"passed": t.get("passed"), "total": t.get("total")}
        except json.JSONDecodeError:
            pass
    mode = _detect_execution_mode()
    return {
        "codeVersion": (mf.code_manifest_hash() or "")[:12] + "…",
        "modules": n_modules,
        "dataRange": data_range,
        "tests": tests,
        "timing": {"fwd": "next_open", "universe": "snapshot_padded",
                   "note": "snapshot_padded 为单期成分快照覆盖, 非完整历史 PIT"},
        "executionMode": "既有 Python 脚本" if mode == "python_script"
                         else "离线内置演示回退",
        "protocol": {"name": "confirmation_cn_equity", "version": "v2.4",
                     "fwd": "next_open", "cost": "已启用",
                     "universe": "snapshot_padded"},
    }


def _is_quote_csv(p: Path) -> bool:
    try:
        with p.open(encoding="utf-8", errors="replace") as f:
            head = f.readline()
        return head[:4].lower().startswith("date") or head[:4] in (
            "2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026")
    except OSError:
        return False


_FACTORS_CACHE: dict = {}


def _factors(regen: bool = False) -> dict:
    """离线候选 + 真实 RAG 引用判定(不自动补填引用; 无证据→needs_revision)。"""
    if _FACTORS_CACHE.get("rows") and not regen:
        return _FACTORS_CACHE
    try:
        from certalpha.kb_rag import TfidfIndex, build_kb_digest, load_corpus
        idx = TfidfIndex(load_corpus())
    except Exception as e:  # noqa: BLE001
        idx = None
        rag_err = str(e)[:120]
    rows = []
    for f in DEMO_FACTORS:
        docs: list[str] = []
        if idx is not None:
            try:
                _, docs = build_kb_digest(f["rag_query"], index=idx, top_k=3)
            except Exception:  # noqa: BLE001
                docs = []
        if docs:
            cite_status = f"引用状态：已提供显式引用（{'; '.join(docs[:2])}）"
            state = "待验证"
        else:
            cite_status = "证据不足：RAG 未找到有效研究证据"
            state = "needs_revision / 证据不足"
        rows.append({**{k: f[k] for k in
                        ("id", "name", "family", "expression",
                         "economic_rationale", "mechanism",
                         "math", "econ", "finance")},
                     "citationStatus": cite_status, "state": state,
                     "kbDocs": docs})
    _FACTORS_CACHE.clear()
    _FACTORS_CACHE["rows"] = rows
    _FACTORS_CACHE["generatedAt"] = _now()
    return _FACTORS_CACHE


def _trial_summary() -> dict:
    try:
        from certalpha import trial_ledger as tl
        return {"nTrials": int(tl.read_count()), "file": ".locks/trial_ledger.json"}
    except Exception:  # noqa: BLE001
        return {"nTrials": None, "file": None}


def _factor_lifecycle(expression: str) -> dict:
    """Return a read-only, evidence-first lifecycle for one factor expression.

    The endpoint never upgrades a prescreen result into a confirmation or a
    portfolio admission.  It only derives state from the existing workspace
    ledger and report snapshots, so the UI cannot imply an unrecorded run.
    """
    expr = str(expression or "").strip()[:2000]
    if not expr:
        return {"expression": "", "canonical": "", "ast_hash": "",
                "stages": [], "similar": [], "error": "expression 必填"}
    try:
        from certalpha.factor_search.canonicalize import canonical_hash, canonicalize
        canonical = canonicalize(expr)
        ast_hash = canonical_hash(expr)
    except Exception as exc:  # a lifecycle can still show the raw expression
        canonical = ""
        ast_hash = ""
        parse_error = f"规范化失败: {type(exc).__name__}: {str(exc)[:120]}"
    else:
        parse_error = ""

    rows: list[dict] = []
    if HISTORY_FILE.exists():
        for line in HISTORY_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                rows.append(item)

    def row_canonical(row: dict) -> str:
        candidate = str((row.get("factor") or {}).get("expression") or "")
        try:
            from certalpha.factor_search.canonicalize import canonicalize
            return canonicalize(candidate)
        except Exception:  # malformed legacy expression is not a match
            return ""

    matches = [row for row in rows if canonical and row_canonical(row) == canonical]
    matches.sort(key=lambda row: str(row.get("finishedAt") or row.get("startedAt") or ""), reverse=True)

    def latest(kind: str) -> dict | None:
        return next((row for row in matches if row.get("kind") == kind), None)

    pre, confirm = latest("prescreen"), latest("confirm")
    confirm_snap = _read_report_snapshot(str(confirm.get("runId"))) if confirm else None
    cm = (confirm_snap or {}).get("metrics") or {}
    holdout_done = bool(confirm and ("holdout_passed" in cm or "holdout_mean_ic" in cm))

    def stage(label: str, state: str, detail: str, run: dict | None = None) -> dict:
        return {"label": label, "state": state, "detail": detail,
                "runId": (run or {}).get("runId", ""),
                "status": (run or {}).get("status", "")}

    stages = [
        stage("假设", "ready", "已提供表达式；经济机制与来源须在对话中逐条核验。"),
        stage("公式规范化", "ready" if canonical else "blocked",
              f"canonical: {canonical}" if canonical else parse_error),
        stage("静态检查", "complete" if pre else "pending",
              "已进入预筛执行器（编译、字段与前视检查由执行器留痕）。" if pre
              else "尚未执行；不因网页展示而自动运行。", pre),
        stage("预筛", "complete" if pre else "pending",
              (f"{pre.get('status', 'unknown')}：{str(pre.get('reason', ''))[:160]}" if pre
               else "待用户明确命名并授权预筛。"), pre),
        stage("严格确认", "complete" if confirm else "pending",
              (f"{confirm.get('status', 'unknown')}：{str(confirm.get('reason', ''))[:160]}" if confirm
               else "需用户在新一轮明确授权；预筛通过不会自动进入此步。"), confirm),
        stage("外样本", "complete" if holdout_done else "pending",
              ("严格确认报告已记录 holdout 读数。" if holdout_done
               else "尚无已记录的外样本结论。"), confirm),
        stage("组合", "blocked", "未自动接入组合；需要独立的组合评估与人工审批。"),
    ]

    target_ops = set(re.findall(r"([A-Za-z_]\w*)\s*\(", expr))
    similar: list[dict] = []
    for row in rows:
        other_expr = str((row.get("factor") or {}).get("expression") or "")
        if not other_expr or row in matches:
            continue
        other_ops = set(re.findall(r"([A-Za-z_]\w*)\s*\(", other_expr))
        union = target_ops | other_ops
        score = len(target_ops & other_ops) / len(union) if union else 0.0
        if score >= 0.35:
            similar.append({"runId": row.get("runId", ""),
                            "name": (row.get("factor") or {}).get("name", ""),
                            "expression": other_expr, "status": row.get("status", ""),
                            "similarity": round(score, 3)})
    similar.sort(key=lambda row: (-float(row["similarity"]), row["runId"]))
    return {"expression": expr, "canonical": canonical, "ast_hash": ast_hash,
            "matches": [{"runId": row.get("runId", ""), "kind": row.get("kind", ""),
                         "status": row.get("status", ""), "reason": row.get("reason", ""),
                         "finishedAt": row.get("finishedAt", "")} for row in matches[:12]],
            "stages": stages, "similar": similar[:5], "error": parse_error}


def _read_pending() -> list[dict]:
    """读待确认队列(最新在前)。损坏行跳过。"""
    if not PENDING_FILE.exists():
        return []
    rows = []
    for line in PENDING_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows[::-1]


def _confirm_pending(runner: "ResearchRunner") -> list[dict]:
    """把待确认队列全部提交严格确认(ast_hash 去重), 返回已提交的运行记录。

    提交成功后把已提交的候选从队列移除(队列="待确认"实时反映, 确认结果见历史结果页)。
    """
    recs = []
    seen: set[str] = set()
    submitted_hashes: set[str] = set()
    for entry in _read_pending():
        ast = entry.get("ast_hash") or ""
        if ast and ast in seen:
            continue
        if ast:
            seen.add(ast)
        factor = {
            "id": entry.get("factor_id", ""),
            "name": entry.get("name", ""),
            "expression": entry.get("expression", ""),
            "family": entry.get("family", ""),
            "hypothesis": entry.get("hypothesis", ""),
            "mechanism": entry.get("mechanism", ""),
        }
        if not factor["expression"]:
            continue
        recs.append(runner.start("confirm", factor))
        if ast:
            submitted_hashes.add(ast)
    # 从待确认队列移除已提交候选(原子重写)
    if submitted_hashes and PENDING_FILE.exists():
        try:
            keep = [l for l in PENDING_FILE.read_text(encoding="utf-8").splitlines()
                    if l.strip()
                    and json.loads(l).get("ast_hash", "") not in submitted_hashes]
            PENDING_FILE.write_text("\n".join(keep) + ("\n" if keep else ""),
                                    encoding="utf-8")
        except (OSError, json.JSONDecodeError):
            pass   # 队列清理失败不阻塞提交
    return recs


# ---------------------------------------------------------------------------
# AI 对话(Hermes 风格): 会话管理 + 事件流(展示层)与消息历史(持久层)分离
# ---------------------------------------------------------------------------

class ChatManager:
    """每会话: messages(历史, 含 user/assistant) + events(当前轮展示事件流)。

    事件词汇(仿 Hermes gateway/stream_events, 只做展示不入历史):
        {"type": "tool", "action", "ok", "dur_ms", "preview"}
        {"type": "switch", "text"}          # 模型自动切换通知
        {"type": "notice", "text"}          # 系统提示
    轮询消费; 事件信封与 Hermes 对齐, 后续可平移到 WS/SSE。
    """

    def __init__(self):
        self.sessions: dict[str, dict] = {}
        self.lock = threading.Lock()
        self._load_sessions()

    # ------------------------------------------------------------------
    # 会话历史持久化: 只保存可重建的消息/元数据, 不保存运行时对象。
    # 写入采用 .tmp + replace, 服务被杀或断电时不会把正式文件写成半截 JSON。
    def _persistable(self, sess: dict) -> dict:
        messages = []
        for m in sess.get("messages", []):
            if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
                continue
            row = {"role": m.get("role", ""), "text": str(m.get("text", "")),
                   "ts": m.get("ts", "")}
            if m.get("model"):
                row["model"] = str(m["model"])
            messages.append(row)
        return {
            "id": str(sess.get("id", "")),
            "status": str(sess.get("status", "idle")),
            "created": str(sess.get("created", "")),
            "model": str(sess.get("model", "")),
            "model_override": str(sess.get("model_override", "")),
            "messages": messages,
        }

    def _persist_locked(self) -> None:
        """在 self.lock 已持有时调用; 失败只记日志, 不阻塞当前对话。"""
        try:
            CHAT_SESSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema_version": 1,
                "saved_at": _now(),
                "sessions": [self._persistable(s) for s in self.sessions.values()],
            }
            tmp = CHAT_SESSIONS_FILE.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(CHAT_SESSIONS_FILE)
        except (OSError, TypeError, ValueError) as exc:
            print(f"[CHAT] 会话历史写入失败(本轮仍保留在内存): {type(exc).__name__}: {exc}")

    def _load_sessions(self) -> None:
        """启动恢复; 正在运行的旧轮次改为 stopped, 防止重启后伪装成运行中。"""
        try:
            raw = json.loads(CHAT_SESSIONS_FILE.read_text(encoding="utf-8"))
            rows = raw.get("sessions", []) if isinstance(raw, dict) else []
            if not isinstance(rows, list):
                return
            for row in rows:
                if not isinstance(row, dict) or not row.get("id"):
                    continue
                messages = []
                for m in row.get("messages", []):
                    if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
                        continue
                    item = {"role": m.get("role", ""), "text": str(m.get("text", "")),
                            "ts": m.get("ts", "")}
                    if m.get("model"):
                        item["model"] = str(m["model"])
                    messages.append(item)
                status = str(row.get("status", "idle"))
                if status == "running":
                    status = "stopped"
                self.sessions[str(row["id"])] = {
                    "id": str(row["id"]), "status": status,
                    "created": str(row.get("created", _now())),
                    "messages": messages, "events": [],
                    "chat_session": None, "model": str(row.get("model", "")),
                    "model_override": str(row.get("model_override", "")),
                    "cancel": None, "tid": None,
                }
        except FileNotFoundError:
            return
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            # 不删除损坏文件, 以空会话启动, 方便人工审计和恢复。
            print(f"[CHAT] 会话历史读取失败, 将以空会话启动: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    def _session(self, sid: str) -> dict:
        with self.lock:
            if sid not in self.sessions:
                self.sessions[sid] = {
                    "id": sid, "status": "idle", "created": _now(),
                    "messages": [], "events": [],
                    "chat_session": None, "model": "",
                    "cancel": None, "tid": None,   # 中断闸 + 工作线程 id(2026-10-06)
                }
                self._persist_locked()
            return self.sessions[sid]

    def _append_event(self, sess: dict, ev: dict):
        ev = {"ts": _now_ms(), **ev}
        with self.lock:
            sess["events"].append(ev)
            if len(sess["events"]) > 200:
                del sess["events"][:100]

    # ------------------------------------------------------------------
    def start_turn(self, message: str, llm: dict,
                   sid: str = "") -> tuple[str, dict | None]:
        """返回 (sid, error_response)。传已有 sid 则续用会话(多轮共享记忆)。"""
        import uuid
        sid = sid if sid in self.sessions else \
            f"chat_{time.strftime('%Y%m%d')}_{uuid.uuid4().hex[:6]}"
        sess = self._session(sid)
        with self.lock:
            if sess["status"] == "running":
                return sid, {"error": "上一轮对话仍在进行中, 请稍候"}
            sess["messages"].append({"role": "user", "text": message, "ts": _now_ms()})
            sess["status"] = "running"
            sess["events"] = []
            cancel = threading.Event()   # 每轮一个新中断闸
            sess["cancel"] = cancel
            self._persist_locked()
        if not llm.get("api_key"):
            self._append_event(sess, {"type": "notice",
                                      "text": "当前为离线模式，未配置 API Key —— "
                                              "请在「审计与风险」页配置后重试"})
            with self.lock:
                sess["messages"].append({
                    "role": "assistant", "text": "当前为离线模式，未配置 API Key，"
                    "无法调用大模型。请到「AI 对话」页右上 ⚙ 配置 Provider/Endpoint/模型"
                    "/API Key 后重试（因子生成与回测的离线功能不受影响）。",
                    "ts": _now_ms(), "model": "(离线)"})
                sess["status"] = "done"
                self._persist_locked()
            return sid, None
        threading.Thread(target=self._run_turn, args=(sess, message, llm, cancel),
                         daemon=True).start()
        return sid, None

    # ------------------------------------------------------------------
    def set_model(self, sid: str, model: str) -> dict | None:
        """手动切换模型(Hermes model-picker): 覆盖优先于链, 失败仍可回退链。"""
        with self.lock:
            sess = self.sessions.get(sid)
            if sess is None:
                return None
            if sess["status"] == "running":
                sess["events"].append({"ts": _now_ms(), "type": "notice",
                                       "text": "上一轮仍在进行中, 切换将在下一轮生效"})
            sess["model_override"] = model
            sess["events"].append({"ts": _now_ms(), "type": "switch",
                                   "text": f"手动切换模型 → {model}"})
            self._persist_locked()
            return self.snapshot_locked(sess)

    def cancel(self, sid: str) -> dict | None:
        """用户请求中断当前轮: 置闸 + 掐断在途连接。返回快照; 会话不存在→None。

        中断只停"本轮", 不清历史 —— 中断前的 messages/events 原样留在面板上。
        无在途轮次时幂等返回, 重复点停止不报错。
        """
        from certalpha.llm_adapter import request_cancel

        tid = None
        with self.lock:
            sess = self.sessions.get(sid)
            if sess is None:
                return None
            if sess["status"] == "running":
                cancel = sess.get("cancel")
                if cancel is not None:
                    cancel.set()
                tid = sess.get("tid")
                sess["events"].append({"ts": _now_ms(), "type": "notice",
                                       "text": "已请求中断：停止模型调用，"
                                               "中断前的对话内容保留"})
            snap = self.snapshot_locked(sess)
        if tid is not None:
            request_cancel(int(tid))   # 掐断该线程正阻塞读取的 HTTP 响应
        return snap

    def snapshot_locked(self, sess: dict) -> dict:
        return {"id": sess["id"], "status": sess["status"],
                "created": sess["created"], "model": sess.get("model", ""),
                "override": sess.get("model_override", ""),
                "messages": [dict(m) for m in sess["messages"]],
                "events": [dict(e) for e in sess["events"]]}

    def list_sessions(self) -> list[dict]:
        with self.lock:
            out = []
            for s in self.sessions.values():
                first_user = next((m["text"] for m in s["messages"]
                                   if m["role"] == "user"), "(空会话)")
                out.append({"id": s["id"], "created": s["created"],
                            "status": s["status"], "model": s.get("model", ""),
                            "override": s.get("model_override", ""),
                            "n_msgs": len(s["messages"]),
                            "preview": first_user[:40]})
            return sorted(out, key=lambda x: x["created"], reverse=True)

    # ------------------------------------------------------------------
    def _run_turn(self, sess: dict, message: str, llm: dict,
                  cancel: "threading.Event | None" = None):
        from certalpha.hermes_bridge import HermesBridge
        from certalpha.llm_adapter import LLMCancelled, clear_cancel
        from certalpha.research_chat import ChatSession

        # 登记工作线程 id → 中断请求才能掐断该线程的在途 HTTP 连接;
        # 先清一次历史标记(线程 id 可能被 OS 复用, 不能带着上一轮的残留)。
        with self.lock:
            sess["tid"] = threading.get_ident()
        clear_cancel(sess["tid"])

        def on_switch(note: str):
            self._append_event(sess, {"type": "switch", "text": note})

        def stopped() -> bool:
            return cancel is not None and cancel.is_set()

        try:
            chain = list(llm.get("models") or ["deepseek-chat"])
            override = sess.get("model_override", "")
            if override:   # 手动切换: 覆盖优先, 链内其余作故障回退
                models = [override] + [m for m in chain if m != override]
            else:
                models = chain
            client = AutoModelClientFactory()({**llm, "models": models}, on_switch)
            cs = sess.get("chat_session")
            if cs is None:
                cs = ChatSession(client, bridge=HermesBridge().load(),
                                 notes_dir=str(_notes_dir()), verbose=False,
                                 on_event=lambda ev: self._append_event(sess, ev))
                with self.lock:
                    sess["chat_session"] = cs
            else:
                cs.client = client   # 每轮重建(带最新模型链)
            cs.cancel_check = stopped   # 每轮刷新中断闸(2026-10-06)
            reply = cs.send(message)
            with self.lock:
                sess["messages"].append({
                    "role": "assistant", "text": reply, "ts": _now_ms(),
                    "model": getattr(client, "current_model", "") or "unknown"})
                sess["status"] = "stopped" if stopped() else "done"
                sess["model"] = getattr(client, "current_model", "")
                self._persist_locked()
        except LLMCancelled:
            # 用户主动中断: 不是错误 —— 中断前的 messages/events 全部原样保留,
            # 只补一条说明让面板知道这轮是被停掉的。
            with self.lock:
                sess["messages"].append({
                    "role": "assistant",
                    "text": "(已中断——本轮回复被手动停止，中断前的对话内容已保留)",
                    "ts": _now_ms(), "model": "interrupted"})
                sess["status"] = "stopped"
                self._persist_locked()
        except Exception as e:  # noqa: BLE001 — 失败显式呈现 + 可行动提示
            msg = f"{type(e).__name__}: {str(e)[:300]}"
            if "鉴权失败" in msg or "401" in msg or "403" in msg:
                msg += ("\n\n当前 API Key 无效或已过期 —— 请到「审计与风险」页重新"
                        "填入真实 Key 并保存(立即生效, 无需重启); 模型链与离线功能不受影响。")
            with self.lock:
                sess["messages"].append({
                    "role": "assistant", "text": f"本轮调用失败: {msg}",
                    "ts": _now(), "model": "error"})
                sess["status"] = "error"
                self._persist_locked()

    # ------------------------------------------------------------------
    def snapshot(self, sid: str) -> dict | None:
        with self.lock:
            sess = self.sessions.get(sid)
            if sess is None:
                return None
            return {"id": sid, "status": sess["status"], "created": sess["created"],
                    "model": sess.get("model", ""),
                    "override": sess.get("model_override", ""),
                    "messages": [dict(m) for m in sess["messages"]],
                    "events": [dict(e) for e in sess["events"]]}


def AutoModelClientFactory():
    """构造 AutoModelClient(从工作台 llm 配置); 独立函数便于测试替换。"""
    def _build(llm: dict, on_switch) -> "AutoModelClient":
        from certalpha.llm_adapter import AutoModelClient
        return AutoModelClient(
            api_key=llm["api_key"],
            models=llm.get("models") or ["deepseek-chat"],
            base_url=(llm.get("endpoint") or "https://api.deepseek.com"),
            temperature=float(llm.get("temperature") or 0.7), timeout_s=180,
            on_switch=on_switch)
    return _build


def _notes_dir() -> str:
    from certalpha._paths import NOTES_DIR
    return str(NOTES_DIR)


# ---------------------------------------------------------------------------
# HTTP 服务
# ---------------------------------------------------------------------------

def _is_same_local_origin(url: str, host_header: str) -> bool:
    """仅允许与当前 Host 完全相同的 loopback HTTP(S) origin。"""
    from urllib.parse import urlsplit
    try:
        parsed = urlsplit(url)
        host = str(host_header or "").strip().lower()
        netloc = parsed.netloc.lower()
        hostname = (parsed.hostname or "").rstrip(".").lower()
    except (TypeError, ValueError):
        return False
    return (parsed.scheme in {"http", "https"}
            and hostname in {"localhost", "127.0.0.1", "::1"}
            and bool(host) and netloc == host)


def _resolve_static_target(request_path: str, root: Path) -> Path | None:
    """解析静态文件路径，使用 relative_to 而非易绕过的字符串前缀。"""
    from urllib.parse import unquote
    root_resolved = Path(root).resolve()
    raw = unquote(str(request_path)).split("?", 1)[0].split("#", 1)[0]
    rel = raw.lstrip("/") or "index.html"
    target = (root_resolved / rel).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError:
        return None
    return target

class _BodyTooLarge(Exception):
    """R14-P2-12: _body() 超 4MiB 已发 413, 用异常中断处理; handle_error 静默。"""


class Handler(BaseHTTPRequestHandler):
    server_version = "CertAlphaWorkspace/1.0"
    runner: ResearchRunner = None      # type: ignore[assignment]
    chats = ChatManager()              # AI 对话会话管理器
    llm_settings: dict = {"provider": "bai", "endpoint": "https://api.b.ai/v1", "model": "deepseek-v4-flash",
                          "temperature": None, "has_key": False, "models": [],
                          "rag_strict": False}   # A3 治理: 证据不足即阻断(接侧栏严格模式)
    llm_key: str = ""                  # 仅进程内存, 永不序列化/回显
    ALLOWED_CHAT_MODELS = frozenset(["mimo-v2.6-flash", "qwen3.8-flash"])

    # -- 基础 --
    def log_message(self, fmt, *args):  # noqa: A003 — 静默默认访问日志
        pass

    def handle_error(self, req, client):
        import sys as _sys
        exc = _sys.exc_info()[1]
        if isinstance(exc, _BodyTooLarge):   # 响应已发 (413), 无需再报
            return
        super().handle_error(req, client)

    def _csrf_check(self) -> bool:
        """CSRF 防护: Origin/Referer 必须存在且为当前本机同源。
        R14-P2-12 (post-audit): 旧版双缺失时放行=依赖'只有可信本地进程'假设;
        浏览器跨站 POST 若被归为 no-cors 简单请求恰好不带自定义头但也必带
        Origin — 缺失即拒对真实浏览器无感, 对 curl 本机调试可显式带 Header。"""
        origin = self.headers.get("Origin", "")
        referer = self.headers.get("Referer", "")
        host = self.headers.get("Host", "")
        if not origin and not referer:
            return False    # R14: 双缺失不再默认放行
        for h in (origin, referer):
            if not h:
                continue
            if not _is_same_local_origin(h, host):
                return False
        return True

    def _json(self, obj, code: int = 200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        if n > 4 * 1024 * 1024:   # R14-P2-12: 4MiB 封顶防内存耗尽
            self._json({"error": "请求体超过 4MiB 上限"}, code=413)
            raise _BodyTooLarge()
        raw = self.rfile.read(n)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            # Windows 终端 curl 可能以 GBK 发送; 浏览器始终 UTF-8
            text = raw.decode("gbk", errors="replace")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {}

    # -- 路由 --
    def do_GET(self):  # noqa: N802
        # 修复: self.path 是 percent-encoded, 中文策略名(如 /strategies/随机测试策略)
        # 不解码会匹配不到文件 → 404。先 unquote 再切 query。
        from urllib.parse import unquote
        raw = unquote(self.path)
        path = raw.split("?")[0]
        qs = raw.split("?")[1] if "?" in raw else ""
        if path.startswith("/api/"):
            try:
                self._api_get(path, qs)
            except Exception as e:  # noqa: BLE001
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            return
        self._static(path)

    def do_OPTIONS(self):  # noqa: N802 — CORS 预检: 明确拒绝跨域, 本机同源放行
        self.send_response(204)
        self.send_header("Allow", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Origin", "")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):  # noqa: N802
        # CSRF 防护: 非本机 Origin/Referer 一律拒绝(状态变更端点)
        if not self._csrf_check():
            self._json({"error": "CSRF: 拒绝跨域请求"}, 403)
            return
        path = self.path.split("?")[0]
        if path == "/api/workspace/runs":
            body = self._body()
            kind = body.get("kind", "")
            factor = body.get("factor") or {}
            if kind == "ai_generate":
                s = self.llm_settings
                if not (s.get("has_key") and getattr(self, "llm_key", "")):
                    self._json({"error": "当前为离线模式，未配置 API Key — "
                                         "请在「审计与风险」页配置后重试(离线生成仍可用)"}, 400)
                    return
                rec = self.runner.start("ai_generate", factor, llm={
                    "api_key": self.llm_key, "provider": s.get("provider"),
                    "endpoint": s.get("endpoint"),
                    "model": str(factor.get("model") or s.get("model") or "").strip(),
                    "temperature": s.get("temperature"),
                    # A3 开关随 llm 字典下传: ResearchRunner 上没有 llm_settings
                    # (它在 handler 上), 线程里直接 self.llm_settings 会 AttributeError
                    # -> ai_generate 必失败(2026-10-06 修)。
                    "rag_strict": bool(s.get("rag_strict"))})
                self._json(rec, 200)
                return
            expr = str(factor.get("expression", "")).strip()
            if kind not in ("prescreen", "confirm") or not expr:
                self._json({"error": "kind 须为 prescreen|confirm|ai_generate 且 expression 必填"}, 400)
                return
            # 90 天证据过期门禁 (第二阶段第1项, 用户方案 2026-10-06):
            #   confirm = 正式候选池入口 → 过期证据 fail-closed 拒绝启动;
            #   prescreen 不受阻, 但响应回传 evidenceGate 警示(结果 provisional);
            #   门禁自身故障时 confirm 同样 fail-closed(不放行)。
            try:
                from certalpha.evidence_ttl import confirm_gate, gate as _ev_gate
                _eg = _ev_gate()
            except Exception as _be:  # noqa: BLE001
                _eg = {"n_expired": -1, "status": "gate_error",
                       "error": str(_be)[:160]}
            if kind == "confirm":
                _cg = confirm_gate(_eg if _eg.get("n_expired", 0) >= 0
                                   else {"n_expired": 1, "expired": [],
                                         "reason": "门禁不可用"})
                if not _cg["allowed"]:
                    self._json({"error": _cg["reason"],
                                "evidenceGate": {**_eg, "confirm_blocked": True}},
                               409)
                    return
            rec = self.runner.start(kind, factor)
            rec["evidenceGate"] = _eg
            self._json(rec, 200)
        elif path == "/api/workspace/revise/propose":
            # 拒绝卡闭环(用户裁定 2026-10-12): 只生成修订建议, 绝不自动回测。
            # 链预算 K<=3; 阈值不碰; 与 ai_generate 同源静态检查 + canonical/AST 去重。
            body = self._body()
            parent_id = str(body.get("parentRunId") or "").strip()
            rows = _history_rows()
            parent = next((x for x in rows if x.get("runId") == parent_id), None)
            if parent is None:
                self._json({"error": "未找到父运行记录"}, 404)
                return
            if parent.get("kind") != "prescreen" or parent.get("status") != "rejected":
                self._json({"error": "仅『预筛拒绝』的候选可生成修订建议"
                                     f"(当前 kind={parent.get('kind')} "
                                     f"status={parent.get('status')})"}, 409)
                return
            used = int((parent.get("lineage") or {}).get("revise_seq") or 0)
            if used >= REVISE_MAX_CHAIN:
                self._json({"error": f"链预算已用尽: 每链最多修订 {REVISE_MAX_CHAIN} 次"
                                     f"(已用 {used})。拒绝原因按预注册纪律保留, 不再重提。"},
                           409)
                return
            new_seq = used + 1
            s = self.llm_settings
            if not (s.get("has_key") and getattr(self, "llm_key", "")):
                self._json({"error": "离线模式, 未配置 API Key — 无法生成修订建议"}, 400)
                return
            pf = parent.get("factor") or {}
            ds = str(pf.get("data_source") or "static")
            try:
                from certalpha.factor_contract import capability_text
                fields_txt = capability_text(ds)
            except Exception:  # noqa: BLE001
                fields_txt = "close/volume/high/low/open/amount"
            model = str(s.get("model") or "").strip() or "qwen3.8-flash"
            _m = parent.get("metrics") or {}
            user_prompt = (
                f"【原候选】\nexpression: {pf.get('expression', '')}\n"
                f"family: {pf.get('family', '')}  mechanism: {pf.get('mechanism', '')}\n"
                f"hypothesis: {pf.get('hypothesis', '')}\n\n"
                f"【结构化拒绝原因】父运行 {parent_id}:\n"
                f"{str(parent.get('reason') or '')[:600]}\n"
                f"关键读数: rankic={_m.get('rankic')} icir={_m.get('icir')} "
                f"coverage={_m.get('coverage')} turnover={_m.get('turnover')}\n\n"
                f"【允许字段】({ds}): {fields_txt}\n\n"
                f"【链位置】这是本链第 {new_seq}/{REVISE_MAX_CHAIN} 次修订。"
            )
            rid = f"ws_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            lineage = {"parent_run_id": parent_id, "revise_seq": new_seq,
                       "chain_root": (parent.get("lineage") or {}).get("chain_root")
                       or parent_id,
                       "stage": "propose"}
            proposal = None
            err = ""
            try:
                from certalpha.llm_adapter import OpenAICompatClient
                # 配置里的 model 可能是失效旧ID(如 qwen-3.8-flash 返404):
                # 依次尝试 配置ID -> qwen3.8-flash -> glm-5.3-flash, 实际成功者如实入档
                _cands = [m for m in (model, "qwen3.8-flash", "glm-5.3-flash") if m]
                _tried: list[str] = []
                raw = ""
                _last_err: Exception | None = None
                for _mname in _cands:
                    if _mname in _tried:
                        continue
                    _tried.append(_mname)
                    try:
                        _cli = OpenAICompatClient(
                            api_key=self.llm_key,
                            base_url=(s.get("endpoint") or "https://api.b.ai/v1").rstrip("/"),
                            model=_mname, temperature=0.3)
                        raw = _cli.chat(_REVISE_SYSTEM, user_prompt)
                        model = _mname  # 实际成功模型(如实记录)
                        break
                    except Exception as _le:  # noqa: BLE001
                        _last_err = _le
                if not raw:
                    raise RuntimeError(f"LLM 调用失败(尝试 {_tried}): {_last_err}")
                txt = (raw or "").strip()
                if "```" in txt:
                    _mf = re.search(r"```(?:json)?\s*(.*?)```", txt, re.S)
                    if _mf:
                        txt = _mf.group(1).strip()
                obj = json.loads(txt)
                expr = str(obj.get("expression") or "").strip()
                if not expr:
                    raise ValueError("模型未返回 expression")
                # 静态检查: 与 ai_generate 同源两步(能力合同 + AST白名单/复杂度)
                from certalpha.factor_contract import contract_violations
                viol = contract_violations(expr, ds)
                if viol:
                    raise ValueError("静态检查未过: " + ", ".join(str(v) for v in viol))
                from certalpha.orchestrator import _validate_expression_ast, canonical_ast_hash
                _validate_expression_ast(expr)
                new_h = canonical_ast_hash(expr)
                try:
                    old_h = canonical_ast_hash(str(pf.get("expression") or ""))
                except Exception:  # noqa: BLE001
                    old_h = ""
                if old_h and new_h == old_h:
                    raise ValueError("修订未改变表达式(与原候选 ast_hash 相同)")
                dup = None
                for x in rows:
                    e0 = str((x.get("factor") or {}).get("expression") or "")
                    if not e0:
                        continue
                    try:
                        if canonical_ast_hash(e0) == new_h:
                            dup = x.get("runId")
                            break
                    except Exception:  # noqa: BLE001 — 台账里不可解析表达式跳过
                        continue
                if dup:
                    raise ValueError(f"与台账既有候选重复(ast_hash 命中 {dup}), 去重后不生成")
                proposal = {
                    "expression": expr,
                    "family": str(obj.get("family") or pf.get("family") or ""),
                    "hypothesis": str(obj.get("hypothesis") or pf.get("hypothesis") or ""),
                    "mechanism": str(obj.get("mechanism") or pf.get("mechanism") or ""),
                    "mechanism_changed": bool(obj.get("mechanism_changed")),
                    "change_summary": str(obj.get("change_summary") or "")[:400],
                    "rationale": str(obj.get("rationale") or "")[:600],
                    "old_expression": str(pf.get("expression") or ""),
                    "ast_hash": new_h, "parent_ast_hash": old_h,
                    "model": model, "thresholds_touched": False,
                }
            except Exception as e:  # noqa: BLE001 — 失败显式呈现, 不静默
                err = f"{type(e).__name__}: {str(e)[:300]}"
            rec = {
                "runId": rid, "kind": "revise",
                "status": "proposed" if proposal else "failed",
                "factor": {
                    "id": str(pf.get("id") or rid),
                    "name": f"{str(pf.get('name') or '候选')}·修订{new_seq}",
                    "expression": (proposal or {}).get("expression", ""),
                    "family": (proposal or {}).get("family", str(pf.get("family") or "")),
                    "hypothesis": (proposal or {}).get("hypothesis",
                                                        str(pf.get("hypothesis") or "")),
                    "mechanism": (proposal or {}).get("mechanism",
                                                      str(pf.get("mechanism") or "")),
                    "data_source": ds, "universe": pf.get("universe") or "",
                    "target_family": pf.get("target_family") or "",
                    "subfamily": pf.get("subfamily") or "",
                    "generation_query": pf.get("generation_query") or "",
                },
                "dateRange": {"start": "", "end": ""},
                "startedAt": _now(), "finishedAt": _now(),
                "stdout": "", "stderr": err, "exitCode": 0 if proposal else 1,
                "executionMode": (f"修订建议 LLM({model}), 未经回测 — "
                                  "须人工授权后重提"),
                "demo": False,
                "result": ({"reason": "修订建议#%d(待人工确认): %s"
                                      % (new_seq, proposal["change_summary"]
                                         or proposal["expression"]),
                            "proposal": proposal} if proposal else
                           {"reason": f"修订建议生成失败: {err}", "compile_error": err}),
                "lineage": lineage,
            }
            run_dir = WORKDIR / rid
            run_dir.mkdir(parents=True, exist_ok=True)
            self.runner._snapshot_report(rec, run_dir)
            self.runner._append_history(rec)
            if not proposal:
                self._json({"error": f"修订建议生成失败: {err}", "runId": rid,
                            "lineage": lineage}, 422)
                return
            self._json({"runId": rid, "revise_seq": new_seq,
                        "budget": {"used": new_seq, "max": REVISE_MAX_CHAIN},
                        "proposal": proposal, "lineage": lineage}, 200)
        elif path == "/api/workspace/revise/execute":
            # 人工授权闸门: 只有本端点会真正启动预筛(预注册验收④无人工授权不执行)
            body = self._body()
            rid = str(body.get("reviseRunId") or "").strip()
            rows = _history_rows()
            prop = next((x for x in rows if x.get("runId") == rid), None)
            if prop is None or prop.get("kind") != "revise":
                self._json({"error": "未找到修订建议"}, 404)
                return
            if prop.get("status") != "proposed":
                self._json({"error": f"该建议状态为 {prop.get('status')}, 不可执行"}, 409)
                return
            done = next((x for x in rows
                         if (x.get("lineage") or {}).get("parent_run_id") == rid), None)
            if done:
                self._json({"error": f"该建议已执行过: {done.get('runId')} "
                                     f"({done.get('startedAt')})"}, 409)
                return
            lin = prop.get("lineage") or {}
            parent = next((x for x in rows
                           if x.get("runId") == lin.get("parent_run_id")), None)
            used = (int((parent.get("lineage") or {}).get("revise_seq") or 0)
                    if parent else REVISE_MAX_CHAIN)
            if used >= REVISE_MAX_CHAIN:
                self._json({"error": "链预算复核未过(K<=3), 拒绝执行"}, 409)
                return
            factor = dict(prop.get("factor") or {})
            if not str(factor.get("expression") or "").strip():
                self._json({"error": "修订建议无表达式, 不可执行"}, 409)
                return
            rec = self.runner.start("prescreen", factor, lineage={
                "parent_run_id": rid,
                "revise_seq": int(lin.get("revise_seq") or (used + 1)),
                "chain_root": lin.get("chain_root") or lin.get("parent_run_id"),
                "stage": "re_prescreen"})
            self._json(rec, 200)
        elif path == "/api/workspace/evidence_renew":
            # 证据重新核验 (第二阶段第1项): 侧车 verified_at=now + 台账 JSONL
            body = self._body()
            from certalpha.evidence_ttl import renew as _ev_renew
            try:
                out = _ev_renew(
                    str(body.get("path", "")).strip(),
                    verifier=str(body.get("verifier", "") or "operator")[:80],
                    reason=str(body.get("reason", "") or "到期复核")[:400])
                self._json(out, 200)
            except FileNotFoundError as e:
                self._json({"error": str(e)}, 404)
            except (OSError, ValueError, json.JSONDecodeError) as e:
                self._json({"error": f"renew 失败: {e}"}, 500)
        elif path == "/api/workspace/providers/upsert":
            # 新增/更新命名 provider(Hermes 风格注册表)。key 缺省保留旧值(编辑场景)。
            body = self._body()
            try:
                _upsert_provider(body)
            except ValueError as e:
                self._json({"error": str(e)}, 400)
                return
            if body.get("activate"):
                _activate_provider(str(body["name"]).strip())
            self._json({"ok": True, "providers": _all_providers_public()}, 200)
        elif path == "/api/workspace/providers/activate":
            body = self._body()
            name = str(body.get("name", "")).strip()
            pv = _activate_provider(name)
            if pv is None:
                self._json({"error": f"provider 不存在: {name}"}, 404)
                return
            self._json({"ok": True, "provider": pv, "providers": _all_providers_public()}, 200)
        elif path == "/api/workspace/providers/delete":
            body = self._body()
            name = str(body.get("name", "")).strip()
            reg = _load_providers()
            if name not in reg:
                self._json({"error": f"provider 不存在: {name}"}, 404)
                return
            del reg[name]
            _PROVIDER_KEYS.pop(name, None)
            _save_providers(reg)
            if Handler.llm_settings.get("provider") == name:
                Handler.llm_settings.update(provider="", has_key=False)
                Handler.llm_key = ""
            self._json({"ok": True, "providers": _all_providers_public()}, 200)
        elif path == "/api/workspace/llm-settings":
            body = self._body()
            s = self.llm_settings
            wl = Handler.ALLOWED_CHAT_MODELS
            for k in ("provider", "endpoint", "model"):
                if k in body:
                    if k == "model" and str(body[k])[:200] not in wl:
                        self._json({"error": f"不支持的模型: {str(body[k])[:200]}; "
                                     f"仅允许: {', '.join(sorted(wl))}"}, 400)
                        return
                    s[k] = str(body[k])[:200]
            if "temperature" in body:
                try:
                    s["temperature"] = max(0.0, min(float(body["temperature"]), 2.0))
                except (TypeError, ValueError):
                    pass
            if "models" in body:            # 模型自动切换链(顺序即优先级)
                raw = body["models"]
                if isinstance(raw, str):
                    raw = [x.strip() for x in raw.split(",")]
                models = [str(x)[:80] for x in (raw or []) if str(x).strip()][:6]
                bad = [m for m in models if m not in wl]
                if bad:
                    self._json({"error": f"不支持的模型: {bad}; "
                                 f"仅允许: {', '.join(sorted(wl))}"}, 400)
                    return
                s["models"] = models
            if "rag_strict" in body:        # A3 治理开关(严格模式: 证据不足即阻断)
                s["rag_strict"] = bool(body["rag_strict"])
            key = body.get("apiKey")
            if key:                          # 只存进程内存标志与密钥本体, 永不回显/落盘
                s["has_key"] = True
                Handler.llm_key = str(key)
            self._json({"ok": True, "provider": s["provider"],
                        "endpoint": s["endpoint"], "model": s["model"],
                        "temperature": s["temperature"],
                        "models": s.get("models", []),
                        "rag_strict": s.get("rag_strict", False),
                        "has_key": s["has_key"]})
        elif path == "/api/workspace/confirm-pending":
            recs = _confirm_pending(self.runner)
            self._json({"submitted": len(recs), "runs": recs}, 200)
        elif path == "/api/workspace/chat":
            body = self._body()
            message = str(body.get("message", "")).strip()
            if not message:
                self._json({"error": "message 必填"}, 400)
                return
            if len(message) > MAX_CHAT_MESSAGE_CHARS:
                self._json({
                    "error": f"消息与附件内容超过 {MAX_CHAT_MESSAGE_CHARS:,} 字符上限"
                }, 413)
                return
            s = self.llm_settings
            wl_c = Handler.ALLOWED_CHAT_MODELS
            models = s.get("models") or ([s["model"]] if s.get("model") else [])
            if body.get("model"):
                m = str(body["model"])
                if m not in wl_c:
                    self._json({"error": f"不支持的模型: {m}; "
                                 f"仅允许: {', '.join(sorted(wl_c))}"}, 400)
                    return
                models = [m] + [x for x in models if x != m]
            sid, err = self.chats.start_turn(message, llm={
                "api_key": getattr(self, "llm_key", ""),
                "models": models,
                "endpoint": s.get("endpoint"),
                "temperature": s.get("temperature"),
            }, sid=str(body.get("sessionId", "")))
            if err:
                self._json(err, 400)
                return
            self._json(self.chats.snapshot(sid), 200)
        elif path == "/api/workspace/chat/model":
            body = self._body()
            sid = str(body.get("sessionId", ""))
            model = str(body.get("model", "")).strip()
            if not sid or not model:
                self._json({"error": "sessionId 与 model 必填"}, 400)
                return
            wl_c = Handler.ALLOWED_CHAT_MODELS
            if model not in wl_c:
                self._json({"error": f"不支持的模型: {model}; "
                             f"仅允许: {', '.join(sorted(wl_c))}"}, 400)
                return
            snap = self.chats.set_model(sid, model)
            if snap is None:
                self._json({"error": "会话不存在"}, 404)
            else:
                self._json(snap)
        elif path == "/api/workspace/chat/cancel":
            # 中断对话(2026-10-06): 只停本轮, 中断前的对话内容不丢
            body = self._body()
            sid = str(body.get("sessionId", "")).strip()
            if not sid:
                self._json({"error": "sessionId 必填"}, 400)
                return
            snap = self.chats.cancel(sid)
            if snap is None:
                self._json({"error": "会话不存在"}, 404)
            else:
                self._json(snap)
        elif path == "/api/workspace/llm-test":
            # 测试连接(Hermes ModelsPage 风格): 用当前配置探活 provider /models
            s = self.llm_settings
            if not s.get("has_key"):
                self._json({"ok": False, "error": "未配置 API Key"}, 200)
                return
            t0 = time.time()
            try:
                import urllib.request
                base = (s.get("endpoint") or "https://api.deepseek.com").rstrip("/")
                req = urllib.request.Request(
                    f"{base}/models",
                    headers={"Authorization": f"Bearer {getattr(self, 'llm_key', '')}"})
                with urllib.request.urlopen(req, timeout=10) as r:
                    data = json.loads(r.read().decode("utf-8"))
                ids = sorted({str(m.get("id")) for m in data.get("data", [])
                              if m.get("id")})
                Handler._models_cache.update(
                    at=time.time(), models=ids[:500] or None,          # 上限 50→500(2026-10-06)
                    source="provider /models 发现")
                self._json({"ok": True, "latency_ms": int((time.time() - t0) * 1000),
                            "models_count": len(ids), "models": ids[:12]})
            except Exception as e:  # noqa: BLE001 — 测试失败显式呈现
                self._json({"ok": False,
                            "latency_ms": int((time.time() - t0) * 1000),
                            "error": f"{type(e).__name__}: {str(e)[:200]}"})
        elif path == "/api/workspace/export-jq":
            # 从 pool.jsonl 幸存因子生成完整聚宽策略代码(评审建议#6 落地)
            try:
                from certalpha.export_jq import export_strategy
                pool_candidates = [
                    Path(RUNS_DIR) / "d3_real" / "pool.jsonl",
                    Path(RUNS_DIR) / "d3_confirmation" / "pool.jsonl",
                    Path(RUNS_DIR) / "d3_holdout" / "pool.jsonl",
                ]
                pool_path = next((p for p in pool_candidates if p.exists()), None)
                if pool_path is None:
                    self._json({"ok": False, "error": "未找到幸存因子池 pool.jsonl"}, 404)
                    return
                out_py = str(Path(RUNS_DIR) / "exported_strategy.py")
                export_strategy(str(pool_path), out_py, top_n=20)
                code = Path(out_py).read_text(encoding="utf-8")
                self._json({"ok": True, "code": code, "path": out_py,
                            "pool": str(pool_path)}, 200)
            except Exception as e:  # noqa: BLE001
                self._json({"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}, 500)
        elif path == "/api/workspace/strategies/save":
            # 保存编辑后的策略代码到本地策略库(修改/保存按钮闭环)
            body = self._body()
            name = str(body.get("name", "")).strip() or "未命名策略"
            code = str(body.get("code", "")).strip()
            if not code:
                self._json({"error": "策略代码为空"}, 400)
                return
            strategies_dir = WORKDIR / "strategies"
            strategies_dir.mkdir(parents=True, exist_ok=True)
            safe = "".join(c for c in name if c.isalnum() or c in "_- ") or "strategy"
            out = strategies_dir / f"{safe}.py"
            out.write_text(f"# CertAlpha 保存策略: {name} ({_now()})\n{code}\n",
                           encoding="utf-8")
            self._json({"ok": True, "path": str(out), "name": name}, 200)
        elif path == "/api/workspace/gen-code":
            # 对话生成完整回测代码: 表达式 → 可粘贴聚宽策略 + 存入策略库(用户命名)
            body = self._body()
            expr = str(body.get("expression", "")).strip()
            name = str(body.get("name", "")).strip()
            if not expr or not name:
                self._json({"error": "expression 与 name(用户命名) 必填"}, 400)
                return
            try:
                from certalpha.export_jq import export_strategy_from_expression
                code = export_strategy_from_expression(
                    expr, name=name[:40],
                    hypothesis=str(body.get("hypothesis", ""))[:200])
            except Exception as e:  # noqa: BLE001 — 校验失败清晰回传
                self._json({"ok": False,
                            "error": f"{type(e).__name__}: {str(e)[:200]}"}, 200)
                return
            # 自动存入策略库(文件名=用户命名)
            sdir = WORKDIR / "strategies"
            sdir.mkdir(parents=True, exist_ok=True)
            safe = "".join(c for c in name if c.isalnum() or c in "_- ") or "chat_factor"
            (sdir / f"{safe}.py").write_text(code, encoding="utf-8")
            self._json({"ok": True, "name": safe, "code": code,
                        "lines": len(code.splitlines()),
                        "path": str(sdir / f"{safe}.py")}, 200)
        elif path == "/api/workspace/strategies/rename":
            body = self._body()
            old_name = str(body.get("name", "")).strip()
            new_name = str(body.get("newName", "")).strip()
            if not old_name or not new_name:
                self._json({"error": "name 与 newName 必填"}, 400)
                return
            sdir = WORKDIR / "strategies"
            safe_old = "".join(c for c in old_name if c.isalnum() or c in "_- ") or "strategy"
            safe_new = "".join(c for c in new_name if c.isalnum() or c in "_- ") or "strategy"
            src_p, dst_p = sdir / f"{safe_old}.py", sdir / f"{safe_new}.py"
            if not src_p.exists():
                self._json({"error": f"策略不存在: {old_name}"}, 404)
                return
            if dst_p.exists() and src_p != dst_p:
                self._json({"error": f"名称已存在: {new_name}"}, 409)
                return
            src_p.rename(dst_p)
            self._json({"ok": True, "name": new_name,
                        "strategies": _list_strategies()}, 200)
        elif path == "/api/workspace/strategies/delete":
            body = self._body()
            name = str(body.get("name", "")).strip()
            safe = "".join(c for c in name if c.isalnum() or c in "_- ") or "strategy"
            p = WORKDIR / "strategies" / f"{safe}.py"
            if not p.exists():
                self._json({"error": f"策略不存在: {name}"}, 404)
                return
            p.unlink()
            self._json({"ok": True, "strategies": _list_strategies()}, 200)
        elif path == "/api/workspace/favorites/toggle":
            # 收藏/取消收藏: kind=strategy|run|article, key=策略名|runId|文章doc名
            body = self._body()
            kind = str(body.get("kind", "")).strip()
            key = str(body.get("key", "")).strip()
            if kind not in ("strategy", "run", "article") or not key:
                self._json({"error": "kind 须为 strategy|run|article 且 key 必填"}, 400)
                return
            self._json(_toggle_favorite(kind, key), 200)
        elif path == "/api/workspace/rag/crawl":
            body = self._body()
            source = str(body.get("source", "arxiv")).strip()
            if source not in ("arxiv", "local"):
                self._json({"error": "source 须为 arxiv|local"}, 400)
                return
            r = _rag_crawl_start(source, str(body.get("query", "")),
                                 str(body.get("path", "")),
                                 int(body.get("max_results", 5) or 5))
            self._json(r, 200 if r.get("ok") else 409)
            # 新增文章后刷新知识摘要索引
            if r.get("ok"):
                try:
                    from certalpha.kb_indexer import update_and_render as _upd
                    _upd()
                except Exception:
                    pass
        elif path == "/api/workspace/rag/summarize":
            body = self._body()
            doc = str(body.get("doc", "")).strip()
            r = _rag_summarize(doc)
            self._json(r, 200 if r.get("ok") else 400)
            # 摘要生成后刷新知识摘要索引(摘要内容已变)
            if r.get("ok"):
                try:
                    from certalpha.kb_indexer import update_and_render as _upd
                    _upd()
                except Exception:
                    pass
        elif path == "/api/workspace/rag/group/create":
            body = self._body()
            r = _group_create(str(body.get("name", "")))
            self._json(r, 200 if r.get("ok") else 400)
        elif path == "/api/workspace/rag/group/rename":
            body = self._body()
            r = _group_rename(str(body.get("name", "")), str(body.get("new_name", "")))
            self._json(r, 200 if r.get("ok") else 400)
        elif path == "/api/workspace/rag/group/delete":
            body = self._body()
            r = _group_delete(str(body.get("name", "")))
            self._json(r, 200 if r.get("ok") else 400)
        elif path == "/api/workspace/rag/group/assign":
            body = self._body()
            r = _group_assign(str(body.get("doc", "")), str(body.get("group", "")))
            self._json(r, 200 if r.get("ok") else 400)
        elif path == "/api/workspace/rag/group/auto":
            r = _group_auto()
            self._json(r, 200 if r.get("ok") else 400)
        elif m := re.match(r"^/api/workspace/runs/([^/]+)/learn$", path):
            r = _log_learning(m.group(1))
            self._json(r, 200 if r.get("ok") else 400)
        else:
            self._json({"error": "unknown endpoint"}, 404)

    def _api_get(self, path: str, qs: str):
        if path == "/api/workspace/overview":
            self._json(_overview())
        elif path == "/api/workspace/factors":
            self._json(_factors(regen="regen=1" in qs))
        elif path == "/api/workspace/factor-lifecycle":
            from urllib.parse import parse_qs
            self._json(_factor_lifecycle(parse_qs(qs).get("expression", [""])[0]))
        elif path == "/api/workspace/history":
            rows = []
            if HISTORY_FILE.exists():
                with open(HISTORY_FILE, encoding="utf-8") as f:
                    rows = [json.loads(l) for l in f if l.strip()]
            # 补充报告快照指标: 部分行(编译失败/重启后) metrics 为空, 从 report_snapshot.json 补全
            for row in rows:
                m = row.get("metrics") or {}
                # 如果核心指标缺失, 尝试从快照补
                if m.get("rankic") is None and m.get("icir") is None:
                    snap = _read_report_snapshot(row.get("runId", ""))
                    if snap:
                        sm = snap.get("metrics") or {}
                        row["metrics"] = {k: sm.get(k, m.get(k)) for k in
                                          ("rankic", "icir", "coverage", "dsr", "pbo", "turnover",
                                           "sharpe", "max_dd")}
            # 修复: 此前硬截 [:60] 把较早的严格确认(confirm)行挤出窗口,
            # 导致「历史结果」页看不到严格验证记录。改为全量返回, 前端筛选。
            self._json({"rows": rows[::-1]})
        elif path == "/api/workspace/favorites":
            self._json({"favorites": _load_favorites()})
        elif path == "/api/workspace/llm-settings":
            s = self.llm_settings
            mode = "离线模式，未配置 API Key" if not s["has_key"] \
                else "已配置 API Key（仅本次服务器进程内存持有，不落盘）"
            self._json({**{k: s[k] for k in
                           ("provider", "endpoint", "model", "temperature",
                            "has_key", "rag_strict")}, "models": s.get("models", []),
                        "mode": mode})
        elif path == "/api/workspace/providers":
            self._json({"providers": _all_providers_public()})
        elif path == "/api/workspace/strategies":
            self._json({"strategies": _list_strategies()})
        elif path == "/api/workspace/skills":
            self._json({"skills": _list_skills()})
        elif m := re.match(r"^/api/workspace/skills/([^/]+)$", path):
            self._json(_skill_detail(m.group(1)))
        elif m := re.match(r"^/api/workspace/strategies/([^/]+)$", path):
            # 完整代码读取(点击策略 → 编辑器完整显示); 文件名安全过滤
            name = m.group(1)
            safe = "".join(c for c in name if c.isalnum() or c in "_- ") or "strategy"
            p = WORKDIR / "strategies" / f"{safe}.py"
            if not p.exists():
                self._json({"error": f"策略不存在: {name}"}, 404)
                return
            self._json({"name": safe, "code": p.read_text(encoding="utf-8"),
                        "lines": len(p.read_text(encoding="utf-8").splitlines())})
        elif m := re.match(r"^/api/workspace/chat/([\w.-]+)$", path):
            snap = self.chats.snapshot(m.group(1))
            if snap is None:
                self._json({"error": "会话不存在"}, 404)
            else:
                self._json(snap)
        elif m := re.match(r"^/api/workspace/factor_capability/([A-Za-z0-9_]+)$", path):
            # 数据源能力合同 (用户贴文方案 P0-7, 2026-10-06):
            # 前端"AI 生成"页据此展示当前数据源真正可生成的字段/家族,
            # 与提示词、编译预检同源(factor_contract 单一事实源)。
            from certalpha.factor_contract import (
                capability_hash, capability_text, fields_for_source,
                generatable_fields, FAMILIES, FAMILY_LABELS,
                FUNDAMENTAL_SUBFAMILIES)
            import certalpha as _ca
            ds = m.group(1)
            try:
                gen = sorted(generatable_fields(ds))
                wind_dir = Path(_ca.__file__).resolve().parent.parent / "data_wind"
                self._json({
                    "data_source": ds, "generatable": gen,
                    "mounted": sorted(fields_for_source(ds)),
                    "n_generatable": len(gen),
                    "families": list(FAMILIES),
                    "family_labels": dict(FAMILY_LABELS),
                    "subfamilies": [s for s in FUNDAMENTAL_SUBFAMILIES if s != "auto"],
                    "text": capability_text(ds),
                    "hash": capability_hash(ds),
                    "wind_installed": bool(wind_dir.is_dir()),
                })
            except Exception as e:  # noqa: BLE001
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)
        elif path == "/api/workspace/evidence_gate":
            # 90 天过期门禁总览 (第二阶段第1项, 用户方案 2026-10-06)
            from certalpha.evidence_ttl import confirm_gate, gate
            g = gate()
            self._json({**g, "confirm": confirm_gate(g)})
        elif path == "/api/workspace/chat-models":
            self._json(self._selectable_models())
        elif path == "/api/workspace/chat-sessions":
            self._json({"sessions": self.chats.list_sessions()})
        elif path == "/api/workspace/trial-summary":
            self._json(_trial_summary())
        elif path == "/api/workspace/pending":
            self._json({"rows": _read_pending()})
        elif path == "/api/workspace/rag/articles":
            self._json({"articles": _rag_articles(),
                        "crawl": _load_crawl_state(),
                        "groups": _load_groups()})
        elif m := re.match(r"^/api/workspace/rag/pdf/([^/]+)$", path):
            # PDF 原件服务(浏览器原生渲染, 不破坏原结构)
            from urllib.parse import unquote as _uq
            fname = _uq(m.group(1))
            if "/" in fname or "\\" in fname or ".." in fname or not fname.endswith(".pdf"):
                self._json({"error": "文件名非法"}, 400)
                return
            from certalpha._paths import NOTES_DIR
            ppath = Path(NOTES_DIR) / "rag_pdfs" / fname
            if not ppath.is_file():
                self._json({"error": "PDF 不存在"}, 404)
                return
            data = ppath.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Content-Disposition", "inline")
            self.end_headers()
            self.wfile.write(data)
        elif m := re.match(r"^/api/workspace/rag/article/([^/]+)$", path):
            from urllib.parse import unquote as _uq
            detail = _rag_article_detail(_uq(m.group(1)))
            if detail is None:
                self._json({"error": "文章不存在"}, 404)
            else:
                self._json(detail)
        elif m := re.match(r"^/api/workspace/runs/([^/]+)/advice$", path):
            self._json(_advice_for(m.group(1)))
        elif m := re.match(r"^/api/workspace/runs/([^/]+)/knowledge-card$", path):
            card = _knowledge_card_for(m.group(1))
            if card is None:
                self._json({"error": "知识卡片不可用(无表达式或生成失败)"}, 404)
            else:
                self._json(card)
        elif m := re.match(r"^/api/workspace/runs/([^/]+)/report$", path):
            # 修复: 历史行(服务器重启后不在内存)也直接读磁盘快照, 不再 404
            run_id = m.group(1)
            p = WORKDIR / run_id / "report_snapshot.json"
            if p.exists():
                snap = json.loads(p.read_text(encoding="utf-8"))
                snap["stdout"] = _strip_ws_result(snap.get("stdout", ""))
                self._json(snap)
                return
            rec = self.runner.runs.get(run_id)
            if rec is not None:
                self._json({"runId": run_id, "status": rec["status"],
                            "note": "报告快照在运行结束后生成"})
                return
            # 历史行: 无快照但记录存在 → 返回记录摘要, 前端可展示原因
            if HISTORY_FILE.exists():
                try:
                    for line in HISTORY_FILE.read_text(encoding="utf-8").splitlines():
                        h = json.loads(line)
                        if h.get("runId") == run_id:
                            self._json({"runId": run_id, "status": h.get("status"),
                                        "reason": h.get("reason", ""),
                                        "note": "历史运行(服务器重启后内存已清), 报告快照未生成"})
                            return
                except json.JSONDecodeError:
                    pass
            self._json({"error": "runId 不存在"}, 404)
        elif path == "/api/workspace/incidents":
            # 故障知识库: 按标签归类统计 incident_*.md (month=YYYY-MM 可选)
            try:
                import urllib.parse as _up
                qs = _up.parse_qs(self.path.split("?", 1)[1]) if "?" in self.path else {}
                month = (qs.get("month") or [""])[0] or None
                from certalpha.incident import monthly_stats, render_monthly_report
                st = monthly_stats(month)
                self._json({"stats": st, "report": render_monthly_report(month)})
            except Exception as e:  # noqa: BLE001
                self._json({"error": str(e)}, 500)
        elif path == "/api/workspace/experiment/state":
            try:
                from certalpha.experiment_protocol import (load_state, make_rollback_config)
                from certalpha._paths import RUNS_DIR
                st = load_state(RUNS_DIR)
                self._json({
                    "best": make_rollback_config(st),
                    "last": st.get("last"),
                    "notes": (st.get("notes") or [])[:20],
                    "n_notes": len(st.get("notes") or []),
                })
            except Exception as e:  # noqa: BLE001
                self._json({"error": str(e)}, 500)
        elif path == "/api/workspace/experiment/rollback":
            # 一键回滚: 返回最优配置供前端恢复编辑器
            try:
                from certalpha.experiment_protocol import (load_state, make_rollback_config)
                from certalpha._paths import RUNS_DIR
                st = load_state(RUNS_DIR)
                cfg = make_rollback_config(st)
                if not cfg:
                    self._json({"error": "尚无最优版本可回滚"}, 404)
                else:
                    self._json({"ok": True, "config": cfg})
            except Exception as e:  # noqa: BLE001
                self._json({"error": str(e)}, 500)
        elif m := re.match(r"^/api/workspace/runs/([^/]+)$", path):
            rec = self.runner.runs.get(m.group(1))
            if rec is None:
                self._json({"error": "runId 不存在"}, 404)
            else:
                out = dict(rec)
                out["live"] = self._read_live(m.group(1))
                self._json(out)
        else:
            self._json({"error": "unknown endpoint"}, 404)

    _models_cache: dict = {"at": 0.0, "models": None, "source": ""}

    @classmethod
    def _selectable_models(cls) -> dict:
        """可选模型列表: 优先 provider /models 发现(缓存10min), 回退配置链+常用默认。"""
        s = cls.llm_settings
        fallback = list(dict.fromkeys(
            (s.get("models") or []) + [s.get("model") or "deepseek-chat",
                                       "deepseek-chat", "deepseek-reasoner"]))
        if not s.get("has_key"):
            return {"models": fallback, "current": s.get("model", ""),
                    "source": "未配置 API Key — 显示配置链与默认模型"}
        if time.time() - cls._models_cache["at"] < 600 \
                and cls._models_cache["models"]:
            return {"models": cls._models_cache["models"],
                    "current": s.get("model", ""), "source": cls._models_cache["source"]}
        try:
            import urllib.request
            base = (s.get("endpoint") or "https://api.deepseek.com").rstrip("/")
            req = urllib.request.Request(
                f"{base}/models",
                headers={"Authorization": f"Bearer {getattr(cls, 'llm_key', '')}"})
            with urllib.request.urlopen(req, timeout=10) as r:
                data = json.loads(r.read().decode("utf-8"))
            ids = [str(m.get("id")) for m in data.get("data", []) if m.get("id")]
            ids = sorted(set(ids))[:500] or fallback   # 上限 50→500(2026-10-06)
            wl = Handler.ALLOWED_CHAT_MODELS
            ids = [m for m in ids if m in wl] or sorted(wl)
            cls._models_cache.update(at=time.time(), models=ids,
                                     source="provider /models 发现")
            return {"models": ids, "current": s.get("model", ""),
                    "source": "provider /models 发现"}
        except Exception as e:  # noqa: BLE001 — 发现失败回退配置链
            note = f"provider 发现失败({type(e).__name__}), 回退配置链"
            wl = Handler.ALLOWED_CHAT_MODELS
            fallback = [m for m in fallback if m in wl] or sorted(wl)
            cls._models_cache.update(at=time.time(), models=fallback, source=note)
            return {"models": fallback, "current": s.get("model", ""),
                    "source": note}

    @staticmethod
    def _read_live(run_id: str) -> dict | None:
        """运行器分块写的实时进度/部分图表序列(原子读)。"""
        p = WORKDIR / run_id / "live.json"
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    # -- 静态文件(SPA) --
    def _static(self, path: str):
        if not DIST_DIR.is_dir():
            self._json({"error": "前端未构建: 请先在 webapp-ui 下 npm run build, "
                                 "或开发模式用 npm run dev(vite 代理 /api)"},
                       404)
            return
        target = _resolve_static_target(path, DIST_DIR)
        if target is None:
            self.send_error(403)
            return
        if not target.is_file():
            target = DIST_DIR / "index.html"       # SPA fallback
        ctype = {"html": "text/html; charset=utf-8", "js": "text/javascript",
                 "css": "text/css", "svg": "image/svg+xml",
                 "png": "image/png", "json": "application/json"}.get(
                     target.suffix.lstrip("."), "application/octet-stream")
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _load_bai_key_from_hermes_env() -> str:
    """从 Hermes 的 .env 读取 BAI_API_KEY(仅进程内存, 不落盘不回显)。

    路径优先级: 环境变量 HERMES_ENV_FILE > 默认 ~/AppData/Local/hermes/.env。
    找不到返回空串(保持离线模式, 用户仍可在「审计与风险」页手动配置)。
    """
    import os as _os
    candidates = []
    env_file = _os.environ.get("HERMES_ENV_FILE", "")
    if env_file:
        candidates.append(env_file)
    candidates.append(_os.path.expanduser(r"~/AppData/Local/hermes/.env"))
    for p in candidates:
        try:
            if not _os.path.isfile(p):
                continue
            for line in open(p, encoding="utf-8"):
                line = line.strip()
                if line.startswith("BAI_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"\'')
        except OSError:
            continue
    return ""


# ---------------------------------------------------------------------------
# 多 provider 注册表 (Hermes 风格: 可命名接入任意 OpenAI 兼容端点)
# ---------------------------------------------------------------------------
PROVIDER_SCHEMA = ("name", "base_url", "api_key", "model", "temperature", "models")

def _list_strategies() -> list[dict]:
    """策略库列表: workspace/strategies/*.py → [{name, size, lines, updated}]。

    存储格式约定: 文件名即策略名(UTF-8, 允许字母数字/中文/下划线/连字符/空格),
    文件内容为完整可粘贴的聚宽策略代码(自带 docstring 头)。
    """
    sdir = WORKDIR / "strategies"
    if not sdir.is_dir():
        return []
    out = []
    for p in sorted(sdir.glob("*.py")):
        try:
            text = p.read_text(encoding="utf-8")
            st = p.stat()
            out.append({"name": p.stem, "size": st.st_size,
                        "lines": len(text.splitlines()),
                        "updated": time.strftime("%Y-%m-%d %H:%M:%S",
                                                 time.localtime(st.st_mtime))})
        except OSError:
            continue
    out.sort(key=lambda x: x["updated"], reverse=True)
    return out


# ---------------------------------------------------------------------------
# 收藏: 用户可收藏「策略库条目」与「历史运行」, 便于快速找回
# favorites.json = {"strategies": [name...], "runs": [runId...]}
# ---------------------------------------------------------------------------

def _load_favorites() -> dict:
    if not FAVORITES_FILE.exists():
        return {"strategies": [], "runs": [], "articles": []}
    try:
        d = json.loads(FAVORITES_FILE.read_text(encoding="utf-8"))
        if isinstance(d, dict):
            return {"strategies": list(d.get("strategies") or []),
                    "runs": list(d.get("runs") or []),
                    "articles": list(d.get("articles") or [])}
    except (json.JSONDecodeError, OSError):
        pass
    return {"strategies": [], "runs": [], "articles": []}


def _save_favorites(fav: dict) -> None:
    FAVORITES_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FAVORITES_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(fav, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(FAVORITES_FILE)


def _toggle_favorite(kind: str, key: str) -> dict:
    """收藏/取消收藏。kind ∈ {strategy, run, article}; key = 策略名/runId/文章doc。"""
    fav = _load_favorites()
    bucket = {"strategy": "strategies", "article": "articles"}.get(kind, "runs")
    items = fav.setdefault(bucket, [])
    if key in items:
        items.remove(key)
        action = "removed"
    else:
        items.append(key)
        action = "added"
    _save_favorites(fav)
    return {"ok": True, "action": action, "favorites": fav}


# ---------------------------------------------------------------------------
# RAG 文章库 — AI 对话/爬取摄入的量化文章索引 + 摘要缓存 + 收藏
# 数据源: NOTES_DIR 下 papermine_*.md(爬取摄入) + reading_notes_*.md(精读笔记)
# 摘要缓存: WORKDIR/rag_summaries.json {doc: {summary, outline, ts}}
# 收藏: favorites.json 的 articles 桶
# ---------------------------------------------------------------------------

RAG_SUMMARIES_FILE = WORKDIR / "rag_summaries.json"
RAG_CRAWL_STATE_FILE = WORKDIR / "rag_crawl_state.json"
_rag_lock = threading.Lock()


def _load_rag_summaries() -> dict:
    if not RAG_SUMMARIES_FILE.exists():
        return {}
    try:
        d = json.loads(RAG_SUMMARIES_FILE.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _save_rag_summaries(d: dict) -> None:
    RAG_SUMMARIES_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = RAG_SUMMARIES_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(RAG_SUMMARIES_FILE)


def _rag_kind_of(fname: str) -> str:
    if fname.startswith("papermine_"):
        return "crawled"          # 爬取摄入
    if fname.startswith("reading_notes_"):
        return "deep_read"        # 精读笔记
    if fname.startswith("learning_"):
        return "kb_note"          # 自动沉淀的运行经验
    return "kb_note"              # 其他知识库笔记


def _rag_articles() -> list[dict]:
    """扫描 NOTES_DIR 文章 → 索引列表(标题/来源/日期/标签/摘要状态)。"""
    import re as _re
    from certalpha._paths import NOTES_DIR
    summaries = _load_rag_summaries()
    out = []
    try:
        files = sorted(os.listdir(NOTES_DIR))
    except OSError:
        return out
    for fn in files:
        if not fn.endswith(".md"):
            continue
        if not (fn.startswith("papermine_") or fn.startswith("reading_notes_")
                or fn.startswith("learning_") or fn.startswith("kb_skill_anchors")):
            continue
        path = os.path.join(NOTES_DIR, fn)
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        # 标题 = 首个 # 行; 兜底文件名
        m = _re.search(r"^#\s+(.+)$", text, _re.M)
        title = m.group(1).strip() if m else fn
        # 来源/日期/作者(papermine 卡片字段)
        src = ""
        m2 = _re.search(r"\*\*来源\*\*[:：]\s*(\S+)", text)
        if m2:
            src = m2.group(1)
        date = ""
        m3 = _re.search(r"papermine_(\d{4}-\d{2}-\d{2})", fn)
        if m3:
            date = m3.group(1)
        else:
            m4 = _re.search(r"(\d{4})(\d{2})(\d{2})", fn)
            if m4:
                date = f"{m4.group(1)}-{m4.group(2)}-{m4.group(3)}"
        authors = ""
        m5 = _re.search(r"\*\*作者\*\*[:：]\s*(.+)", text)
        if m5:
            authors = m5.group(1).strip()
        url = ""
        m6 = _re.search(r"(https?://\S+)", text)
        if m6:
            url = m6.group(1).rstrip(")）,，")
        # PDF 原件关联(笔记卡片 **PDF**: 字段)
        pdf_name = ""
        m7 = _re.search(r"\*\*PDF\*\*[:：]\s*(\S+)", text)
        if m7:
            pdf_name = m7.group(1).strip()
        # 分组(用户可改; rag_groups.json 覆盖默认推断)
        # 标签: 从标题/摘要粗提关键词(量化领域高频词表)
        _TAGS = ("因子", "动量", "CTA", "择时", "轮动", "深度学习", "强化学习",
                 "Transformer", "GAN", "风险平价", "国债", "可转债", "微观结构",
                 "拥挤", "情绪", "基本面", "量价", "组合优化", "过拟合")
        head = text[:3000]
        tags = [t for t in _TAGS if t in head]
        out.append({
            "doc": fn, "title": title, "kind": _rag_kind_of(fn),
            "source": src, "date": date, "authors": authors, "url": url,
            "pdf": pdf_name, "tags": tags[:6], "chars": len(text),
            "hasSummary": fn in summaries,
            "preview": _re.sub(r"\s+", " ", text[:200]).strip(),
        })
    # 应用分组归属(rag_groups.json)
    groups = _load_groups()
    assign = groups.get("assign", {})
    for a in out:
        a["group"] = assign.get(a["doc"], "")
    out.sort(key=lambda a: (a["date"] or "", a["doc"]), reverse=True)
    return out


def _rag_article_detail(doc: str) -> dict | None:
    """文章详情: 原文全文 + AI 摘要(若有)。doc 为文件名(已安全过滤)。"""
    from certalpha._paths import NOTES_DIR
    if "/" in doc or "\\" in doc or ".." in doc:
        return None
    path = os.path.join(NOTES_DIR, doc)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    summaries = _load_rag_summaries()
    s = summaries.get(doc) or {}
    arts = {a["doc"]: a for a in _rag_articles()}
    meta = arts.get(doc, {})
    return {"meta": meta, "text": text,
            "summary": s.get("summary", ""), "outline": s.get("outline", []),
            "generatedAt": s.get("ts", "")}


_SUMMARY_PROMPT = """你是量化研究员。请阅读以下文章, 输出 JSON(不要 markdown 代码块):
{"summary": "300字以内中文摘要, 覆盖核心方法与关键实证数字(数字必须来自原文, 禁止编造)", "outline": ["分节要点, 每条一句, 4-8条"]}"""


def _rag_summarize(doc: str) -> dict:
    """对文章生成 AI 摘要(调配置的 LLM), 缓存到 rag_summaries.json。"""
    from certalpha._paths import NOTES_DIR
    detail = _rag_article_detail(doc)
    if detail is None:
        return {"error": f"文章不存在: {doc}"}
    key = Handler.llm_key
    if not key:
        return {"error": "未配置 API Key, 无法生成 AI 摘要"}
    try:
        from certalpha.llm_adapter import OpenAICompatClient
        client = OpenAICompatClient(
            api_key=key, base_url=Handler.llm_settings["endpoint"],
            model=Handler.llm_settings["model"], temperature=0.3,
            max_retries=2, timeout_s=180)
        raw = client.chat(_SUMMARY_PROMPT, detail["text"][:14000])
        import re as _re
        m = _re.search(r"\{.*\}", raw, _re.DOTALL)
        if not m:
            return {"error": "LLM 输出无法解析为 JSON"}
        d = json.loads(m.group())
        entry = {"summary": str(d.get("summary", ""))[:2000],
                 "outline": [str(x)[:200] for x in (d.get("outline") or [])][:10],
                 "ts": time.strftime("%Y-%m-%d %H:%M")}
        summaries = _load_rag_summaries()
        summaries[doc] = entry
        _save_rag_summaries(summaries)
        return {"ok": True, "doc": doc, **entry}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {str(e)[:200]}"}


def _rag_crawl_start(source: str, query: str, path: str, max_results: int) -> dict:
    """后台线程跑 paper_miner 爬取摄入; 状态写 rag_crawl_state.json。"""
    with _rag_lock:
        st = _load_crawl_state()
        if st.get("running"):
            return {"error": "已有爬取任务在运行"}
    state = {"running": True, "source": source, "query": query, "path": path,
             "started": time.strftime("%Y-%m-%d %H:%M:%S"), "result": None,
             "error": None}
    RAG_CRAWL_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    RAG_CRAWL_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False),
                                    encoding="utf-8")

    def _worker():
        try:
            from certalpha.paper_miner import run_pipeline
            # 注入服务器当前激活 provider 的 LLM 客户端(爬取提取用同一模型)
            _lc = None
            if Handler.llm_key:
                try:
                    from certalpha.llm_adapter import OpenAICompatClient
                    _lc = OpenAICompatClient(
                        api_key=Handler.llm_key,
                        base_url=Handler.llm_settings["endpoint"],
                        model=Handler.llm_settings["model"],
                        temperature=0.3, max_retries=2, timeout_s=180)
                except Exception:  # noqa: BLE001
                    _lc = None
            written = run_pipeline(source=source, query=query, path=path,
                                   max_results=max_results,
                                   use_llm=bool(Handler.llm_key),
                                   llm_client=_lc)
            state["result"] = {"written": written, "count": len(written)}
        except Exception as e:  # noqa: BLE001
            state["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            state["running"] = False
            state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
            try:
                RAG_CRAWL_STATE_FILE.write_text(
                    json.dumps(state, ensure_ascii=False), encoding="utf-8")
            except OSError:
                pass

    threading.Thread(target=_worker, daemon=True).start()
    return {"ok": True, "state": state}


def _load_crawl_state() -> dict:
    if not RAG_CRAWL_STATE_FILE.exists():
        return {}
    try:
        return json.loads(RAG_CRAWL_STATE_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


# ---------------------------------------------------------------------------
# RAG 分组管理 — rag_groups.json = {groups: [名字...], assign: {doc: 组名}}
# 增/删/重命名/移动文章; 删除组时组内文章回到未分组(不删文章)
# ---------------------------------------------------------------------------

RAG_GROUPS_FILE = WORKDIR / "rag_groups.json"


def _load_groups() -> dict:
    if not RAG_GROUPS_FILE.exists():
        return {"groups": [], "assign": {}}
    try:
        d = json.loads(RAG_GROUPS_FILE.read_text(encoding="utf-8"))
        if isinstance(d, dict):
            return {"groups": list(d.get("groups") or []),
                    "assign": dict(d.get("assign") or {})}
    except (json.JSONDecodeError, OSError):
        pass
    return {"groups": [], "assign": {}}


def _save_groups(d: dict) -> None:
    RAG_GROUPS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = RAG_GROUPS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(RAG_GROUPS_FILE)


def _group_create(name: str) -> dict:
    name = name.strip()
    if not name or len(name) > 30:
        return {"error": "组名必填且 ≤30 字"}
    g = _load_groups()
    if name in g["groups"]:
        return {"error": f"组已存在: {name}"}
    g["groups"].append(name)
    _save_groups(g)
    return {"ok": True, **g}


def _group_rename(old: str, new: str) -> dict:
    old, new = old.strip(), new.strip()
    if not new or len(new) > 30:
        return {"error": "新组名必填且 ≤30 字"}
    g = _load_groups()
    if old not in g["groups"]:
        return {"error": f"组不存在: {old}"}
    if new in g["groups"]:
        return {"error": f"组已存在: {new}"}
    g["groups"][g["groups"].index(old)] = new
    for doc, grp in g["assign"].items():
        if grp == old:
            g["assign"][doc] = new
    _save_groups(g)
    return {"ok": True, **g}


def _group_delete(name: str) -> dict:
    name = name.strip()
    g = _load_groups()
    if name not in g["groups"]:
        return {"error": f"组不存在: {name}"}
    g["groups"].remove(name)
    for doc in [d for d, grp in g["assign"].items() if grp == name]:
        del g["assign"][doc]
    _save_groups(g)
    return {"ok": True, **g}


def _group_assign(doc: str, group: str) -> dict:
    """把文章移入某组; group="" 表示移出分组(未分组)。"""
    doc = doc.strip()
    group = group.strip()
    if not doc or ("/" in doc or "\\" in doc or ".." in doc):
        return {"error": "doc 非法"}
    g = _load_groups()
    if group and group not in g["groups"]:
        return {"error": f"组不存在: {group}"}
    if group:
        g["assign"][doc] = group
    else:
        g["assign"].pop(doc, None)
    _save_groups(g)
    return {"ok": True, **g}


# 自动分组: 按文章标题/标签/来源关键词映射到预设主题组(幂等, 只补未分组)
_GROUP_RULES = [
    ("CTA/期货策略", ("CTA", "期货", "商品", "国债", "趋势跟踪", "横截面动量")),
    ("组合优化", ("组合优化", "风险平价", "风险预算", "权重", "Black-Litterman")),
    ("AI/深度学习", ("深度学习", "Transformer", "GAN", "强化学习", "神经网络", "LSTM",
                     "时序", "BERT", "大模型")),
    ("因子研究", ("因子", "动量", "反转", "价值", "质量", "规模", "低波", "量价",
                 "收益预测", "alpha", "IC", "换手")),
    ("择时/轮动", ("择时", "轮动", "市场状态", "景气", "行业配置")),
    ("交易/微观结构", ("微观结构", "订单流", "高频", "执行", "冲击成本", "流动性")),
    ("风险/统计", ("过拟合", "多重检验", "PBO", "DSR", "统计检验", "稳健性",
                  "参数敏感性", "回测")),
    ("情感/行为", ("情绪", "拥挤", "行为", "投资者情绪", "羊群")),
]


def _group_auto() -> dict:
    """按规则自动为未分组文章归类; 已分组/用户手动分配的保持不变(幂等)。"""
    g = _load_groups()
    assign = g["assign"]
    changed = 0
    for a in _rag_articles():
        doc = a["doc"]
        if assign.get(doc):           # 已有归属, 不动
            continue
        # 命中主题组: 标题+标签+来源并集做关键词匹配
        hay = " ".join([a["title"], " ".join(a["tags"]), a.get("source", "")])
        for grp, kws in _GROUP_RULES:
            if any(k in hay for k in kws):
                if grp not in g["groups"]:
                    g["groups"].append(grp)
                assign[doc] = grp
                changed += 1
                break
    if changed:
        g["assign"] = assign
        _save_groups(g)
    return {"ok": True, "groups": g["groups"], "assign": assign, "changed": changed}


# ---------------------------------------------------------------------------
# 技能库加载 — 扫描知识库 skills/ 目录 (D:\Quantity Finance\skills), 解析 SKILL.md
# 前端浏览: GET /api/workspace/skills → 列表; /api/workspace/skills/<name> → 详情
# ---------------------------------------------------------------------------
_ROOT_HERE = os.path.dirname(os.path.dirname(__file__))   # 包根(workspace_server 上级)
_SKILLS_DIR_CANDIDATES = [
    os.path.join(_ROOT_HERE, "skills"),                                      # 参赛包内 skills/(评委解压即有)
    os.path.join(_ROOT_HERE, "..", "..", "skills"),                          # 开发机 D:\Quantity Finance\skills
    os.path.join(_ROOT_HERE, "..", "skills"),
]


def _skills_root() -> str | None:
    for cand in _SKILLS_DIR_CANDIDATES:
        p = os.path.abspath(cand)
        if os.path.isdir(p):
            return p
    return None


def _list_skills() -> list[dict]:
    """扫描 skills 目录, 返回 [{name, title, description, kind}]; 只收有 SKILL.md 的。"""
    import re as _re
    root = _skills_root()
    if not root:
        return []
    out = []
    try:
        entries = sorted(os.listdir(root))
    except OSError:
        return []
    for name in entries:
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        smd = os.path.join(d, "SKILL.md")
        if not os.path.exists(smd):
            continue
        try:
            text = open(smd, encoding="utf-8").read(4000)
        except OSError:
            continue
        m = _re.search(r"^---\s*\n(.*?)\n---", text, _re.S | _re.M)
        title, desc = name, ""
        if m:
            fm = m.group(1)
            mt = _re.search(r"^name\s*:\s*(.+)$", fm, _re.M)
            md = _re.search(r"^description\s*:\s*(.+)$", fm, _re.M)
            if mt:
                title = mt.group(1).strip().strip('"\'')
            if md:
                desc = md.group(1).strip().strip('"\'')
        out.append({"name": name, "title": title, "description": desc,
                    "kind": _skill_kind(name)})
    return out


def _skill_kind(name: str) -> str:
    if name.startswith("quant-"):
        return "quant"
    if name in ("joinquant-deployment", "joinquant-order-api-compat"):
        return "quant"
    return "misc"


def _skill_detail(name: str) -> dict:
    """返回指定技能 SKILL.md 全文 (供前端浏览/加载)。"""
    import re as _re
    name = os.path.basename(name.strip())
    if not name or name in (".", ".."):
        return {"error": "技能名非法"}
    root = _skills_root()
    if not root:
        return {"error": "技能库不可用"}
    p = os.path.join(root, name, "SKILL.md")
    if not os.path.exists(p):
        return {"error": f"技能不存在: {name}"}
    text = open(p, encoding="utf-8").read()
    return {"name": name, "content": text,
            "chars": len(text), "lines": text.count("\n") + 1}


# ---------------------------------------------------------------------------
# 历史结果 → 测试摘要 + 优化意见 (确定性规则, 不依赖 LLM; 每条意见可点击触发新一轮回测)
# GET /api/workspace/runs/<id>/advice → {summary, advices: [{id, text, hint, factor: {...}}]}
# ---------------------------------------------------------------------------
def _strip_ws_result(s: str) -> str:
    """剥离机器协议行 ##WS_RESULT## ...（含完整序列数据, 不给用户看）"""
    if not s:
        return s
    idx = s.find("##WS_RESULT##")
    if idx >= 0:
        return s[:idx]
    # 旧快照: WS_RESULT 标记可能已被截断窗口切掉, 只剩 nav/ic 序列残留
    # (特征: {"d": "20xx-xx-xx", "v": ...) — 用户可见文本里绝不会出现这种原始 JSON
    import re as _re
    m = _re.search(r'\{"d": "20\d\d-\d\d', s)
    if m:
        return s[:m.start()]
    return s


def _read_report_snapshot(run_id: str) -> dict | None:
    p = WORKDIR / run_id / "report_snapshot.json"
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            d["stdout"] = _strip_ws_result(d.get("stdout", ""))
            return d
        except (json.JSONDecodeError, OSError):
            return None
    return None


def _run_history_row(run_id: str) -> dict | None:
    if not HISTORY_FILE.exists():
        return None
    try:
        for line in HISTORY_FILE.read_text(encoding="utf-8").splitlines():
            h = json.loads(line)
            if h.get("runId") == run_id:
                return h
    except (json.JSONDecodeError, OSError):
        pass
    return None


def _advice_for(run_id: str) -> dict:
    """基于运行快照(或历史行)生成测试摘要与可点击的优化意见。"""
    snap = _read_report_snapshot(run_id) or {}
    hist = _run_history_row(run_id) or {}
    status = snap.get("status") or hist.get("status") or "failed"
    kind = snap.get("kind") or hist.get("kind") or "prescreen"
    factor = snap.get("factor") or hist.get("factor") or {}
    expr = str(factor.get("expression") or "")
    m = snap.get("metrics") or hist.get("metrics") or {}
    reason = str(snap.get("reason") or hist.get("reason") or "")
    ds = str(factor.get("data_source") or "static")
    uni = str(factor.get("universe") or "hs300")

    rankic = m.get("rankic"); icir = m.get("icir")
    dsr = m.get("dsr"); pbo = m.get("pbo")
    coverage = m.get("coverage"); turnover = m.get("turnover")

    def fnum(v, d=3):
        return "—" if v is None else f"{float(v):.{d}f}"

    # ---- 测试摘要(结构化: 标题/配置/指标表格/原因, 前端渲染层级) ----
    family = str(factor.get("family") or "未知家族")
    title = ""
    if status == "success" and kind == "ai_generate":
        # 修复: ai_generate 的 success 只是"候选生成成功(未经回测)", 不是通过预筛——
        # 此前落入通用分支被标"[OK] 因子通过预筛", 属状态语义污染(advice 层残留)
        title = f"[…] {family} 候选已生成（待检验）"
    elif status == "success":
        title = f"[OK] {family} 因子通过{'严格确认' if kind == 'confirm' else '预筛'}"
    elif status == "rejected":
        title = f"[X] {family} 因子被拒绝"
    elif status == "needs_revision":
        title = f"[!] {family} 因子待修订"
    elif status == "duplicate":
        title = f"[=] {family} 因子与已有因子重复"
    else:
        title = f"[!] {family} 因子运行失败"

    # 指标表格行(仅收集有值的, 保证结构清晰)
    metrics_rows: list[list[str]] = []
    for k, label, d in (("rankic", "RankIC", 4), ("icir", "ICIR", 3),
                        ("dsr", "DSR", 3), ("pbo", "PBO", 3),
                        ("coverage", "覆盖度", 3), ("turnover", "换手率", 2)):
        v = m.get(k)
        metrics_rows.append([label, "—" if v is None else f"{float(v):.{d}f}"])
    # 读数升级 #4/#5/#7/#8: 新读数进摘要指标表(有值才显示, 诚实缺省)
    _new_rows = (("monotonicity_pvalue", "单调性p值", 3),
                 ("signal_halflife_days", "信号半衰期(日)", 1),
                 ("trial_budget_ratio", "试验预算比", 2),
                 ("frozen_out_of_set_share", "冻结集外占比", 2))
    for k, label, d in _new_rows:
        v = m.get(k)
        if v is not None:
            metrics_rows.append([label, f"{float(v):.{d}f}"])
    # O2+O5: 平台口径复刻行(Top-30/日频/open成交/买万2.5卖万2.5+千1)
    if m.get("plat_total_ret") is not None:
        metrics_rows.append([
            "平台口径复刻",
            f"总收益 {float(m['plat_total_ret']):+.1%} · 年化 {float(m['plat_ann_ret']):+.1%}"
            f" · Sharpe {float(m['plat_sharpe']):.2f} · 回撤 {float(m['plat_max_dd']):.1%}"
            f" · 胜率 {float(m['plat_win_rate']):.1%}"])

    # 配置层级(缩进展示)
    config: list[list[str]] = [
        ["数据源", "static（本地快照）" if ds == "static" else "wind（Wind 日线世界）"],
        ["股票池", {
            "hs300": "沪深300", "zz500": "中证500", "zz1000": "中证1000",
            "hs300_snapshot": "沪深300快照(本地)",
        }.get(uni, uni) + (f"（实际 {hist.get('data_stocks')} 只）"
                           if hist.get("data_stocks") else "")],
        ["表达式", expr or "—"],
    ]
    # O3: 池名实不符警告进摘要
    _uw = str(snap.get("universe_warning") or hist.get("universe_warning") or "")
    if _uw:
        config.append(["⚠ 池校验", _uw.replace("[池校验警告] ", "")])

    # 原因(独立段, 换行展示)
    reason_txt = ""
    if reason:
        reason_txt = reason
    elif status == "success":
        reason_txt = f"RankIC={fnum(rankic)} · ICIR={fnum(icir)}" + (
            f" · DSR={fnum(dsr)} · PBO={fnum(pbo)}" if kind == "confirm" else "")
    elif status == "needs_revision":
        reason_txt = "需按反馈调整表达式后重跑"
    elif status == "duplicate":
        reason_txt = "已存在于因子池, 无需重跑"
    elif status == "failed":
        reason_txt = "运行异常, 见 stdout/stderr"
    else:
        reason_txt = f"RankIC={fnum(rankic)} · ICIR={fnum(icir)}"

    summary = f"{title}\n\n1. 运行配置\n   - " + "\n   - ".join(
        f"{a}: {b}" for a, b in config) + f"\n\n2. 测试指标\n   - " + "\n   - ".join(
        f"{a}: {b}" for a, b in metrics_rows) + f"\n\n3. 结果说明\n   {reason_txt}"

    # ---- 因子构建原理(假设 → 机制 → 表达式解读), 供摘要"为什么构建/怎么构建" ----
    hypothesis = str(factor.get("hypothesis") or "")
    mechanism = str(factor.get("mechanism") or "")
    principle_txt = ""
    if hypothesis and mechanism:
        principle_txt = f"{hypothesis}；构建机制：{mechanism}"
    elif hypothesis:
        principle_txt = hypothesis
    elif mechanism:
        principle_txt = mechanism
    else:
        principle_txt = f"基于 {family} 家族的价量信号构建（表达式见上）"

    # ---- 优化意见(确定性规则, 每条带可执行 factor 增量) ----
    advices: list[dict] = []
    base_factor = {k: factor.get(k) for k in ("name", "expression", "family", "hypothesis",
                                              "mechanism", "data_source", "universe",
                                              "start_date", "end_date")}
    base_factor = {k: v for k, v in base_factor.items() if v not in (None, "")}

    def add(text: str, hint: str, **delta):
        f = dict(base_factor)
        f.update({k: v for k, v in delta.items() if v not in (None, "")})
        advices.append({"id": f"a{len(advices) + 1}", "text": text, "hint": hint,
                        "kind": delta.get("__kind", "rerun"), "factor": f})

    if status == "success" and kind == "ai_generate":
        # 候选未经任何回测 → 第一步是预筛, 不是严格确认
        add("运行「预筛」检验该候选(RankIC/ICIR/覆盖度/区分度)", "AI 生成仅通过编译校验, 尚无回测证据", __kind="prescreen")
    elif status == "success" and kind != "confirm":
        add("立即提交「严格确认」验证全链稳健性(前视/DSR/PBO/holdout)", "预筛通过只是第一步, 严格确认才能入库", __kind="confirm")
    if status == "success" and kind != "ai_generate" and uni in ("hs300", ""):
        add("切换到 中证500/中证1000 验证中小盘反转/动量稳健性", "大盘信号已充分挖掘, 中小盘拥挤度低", universe="zz500")
    if status == "success" and kind != "ai_generate" and ds == "static":
        add("改用 wind 数据源(Wind 日线世界)重测, 排除快照口径偏差", "静态快照 vs Wind 官方复权/真PIT成分的覆盖度可能不同", data_source="wind")
    if status == "rejected" and icir is not None and float(icir) < 0.3:
        add("拉长观察窗口或改用截面 rank 增强 ICIR", "ICIR 不足说明信号噪声大, rank 可降尾部影响")
    if status == "rejected" and reason and ("覆盖" in reason or "coverage" in reason.lower()):
        add("更换数据源到 wind 提高覆盖度后重测", "覆盖度不足常因静态快照缺停牌/新股", data_source="wind")
    if status in ("rejected", "needs_revision") and uni in ("hs300", ""):
        add("切到中证500 重测(中小盘异象更强)", "大盘横截面信号已被充分挖掘", universe="zz500")
    if status == "failed":
        add("检查 stdout/stderr 后以相同参数重跑", "运行失败多为数据/环境问题, 非因子本身问题")
    # 通用兜底: 换区间/换窗口, 始终给出
    if len(advices) == 0:
        add("以 2018-2024 子区间重测, 验证时间稳定性", "全样本通过不代表分段稳健")
    add("换 10/20/60 日窗口参数敏感性扫描", "确认信号不是单窗口过拟合", family=factor.get("family") or "reversal")

    return {"runId": run_id, "summary": summary, "status": status,
            "title": title, "config": config, "metrics_rows": metrics_rows,
            "reason": reason_txt, "principle": principle_txt, "advices": advices[:5]}


def _save_knowledge_card(run_id: str) -> dict:
    """生成/更新该因子的知识卡片(按 ast_hash 聚合全部历史运行)。

    与单次「测试简报」区分: 简报=一次运行的摘要; 知识卡片=该因子的
    完整档案(信息+全部运行历史+成败原因), 存入 NOTES_DIR/knowledge_cards/。
    """
    from certalpha._paths import NOTES_DIR
    snap = _read_report_snapshot(run_id) or {}
    hist = _run_history_row(run_id) or {}
    factor = snap.get("factor") or hist.get("factor") or {}
    expr = str(factor.get("expression") or "")
    # ast_hash: 优先快照里的指纹, 兜底按表达式现算 (与运行器同源 canonical_ast_hash)
    ast_hash = ""
    try:
        _res = snap.get("result") or {}
        _m = snap.get("metrics") or {}
        ast_hash = str(_m.get("ast_hash") or _res.get("ast_hash") or "")
    except Exception:
        ast_hash = ""
    if not ast_hash:
        try:
            from certalpha.orchestrator import canonical_ast_hash
            ast_hash = canonical_ast_hash(expr) if expr else ""
        except Exception:
            ast_hash = ""
    if not expr or not ast_hash:
        return {"error": "无表达式/ast_hash, 无法生成知识卡片"}

    # 聚合该 ast_hash 的所有历史运行 (从 history.jsonl)
    runs = []
    if HISTORY_FILE.exists():
        try:
            for line in HISTORY_FILE.read_text(encoding="utf-8").splitlines():
                h = json.loads(line)
                hf = h.get("factor") or {}
                h_ast = ""
                if hf.get("expression"):
                    try:
                        from certalpha.orchestrator import canonical_ast_hash
                        h_ast = canonical_ast_hash(str(hf["expression"]))
                    except Exception:
                        h_ast = ""
                if h_ast == ast_hash:
                    runs.append(h)
        except (json.JSONDecodeError, OSError):
            pass
    # 当前 run 若不在历史(刚完成可能尚未落盘)也纳入
    if not any(r.get("runId") == run_id for r in runs):
        runs.append(hist or {"runId": run_id, "status": snap.get("status", ""),
                             "factor": factor, "kind": snap.get("kind", ""),
                             "metrics": snap.get("metrics", {})})
    runs.sort(key=lambda r: str(r.get("finishedAt") or r.get("startedAt") or ""),
              reverse=True)

    family = str(factor.get("family") or "unknown")
    successes = [r for r in runs if r.get("status") == "success"]
    failures = [r for r in runs if r.get("status") in ("rejected", "failed", "needs_revision")]

    # ---- 组装 Markdown 卡片 ----
    title = f"知识卡片: {factor.get('name') or expr[:40]} ({family})"
    lines = [f"# {title}", ""]
    lines += [f"- **表达式**: `{expr}`", f"- **家族**: {family}",
              f"- **AST 指纹**: `{ast_hash}`",
              f"- **构建假设**: {factor.get('hypothesis') or '—'}",
              f"- **构建机制**: {factor.get('mechanism') or '—'}",
              f"- **累计运行**: {len(runs)} 次（成功 {len(successes)} / 失败 {len(failures)}）", ""]
    # 运行历史表
    lines += ["## 运行历史", "", "| # | 时间 | 类型 | 状态 | RankIC | ICIR | 覆盖 | 换手 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    def _fmt(v, d=4):
        try: return f"{float(v):.{d}f}"
        except (TypeError, ValueError): return "—"
    for i, r in enumerate(runs, 1):
        m = r.get("metrics") or {}
        lines.append(f"| {i} | {str(r.get('finishedAt') or r.get('startedAt') or '—')[:19]} | "
                     f"{r.get('kind') or '—'} | {r.get('status') or '—'} | "
                     f"{_fmt(m.get('rankic'))} | {_fmt(m.get('icir'), 3)} | "
                     f"{_fmt(m.get('coverage'), 3)} | {_fmt(m.get('turnover'), 2)} |")
    lines += ["", "## 成败原因"]
    # 成功原因
    if successes:
        lines += ["### ✅ 成功经验", ""]
        for r in successes[:5]:
            reason = (r.get("reason") or "").strip()
            lines += [f"- {r.get('runId')}: {reason or '通过验证'}", ""]
    else:
        lines += ["### ✅ 成功经验", "- （暂无成功记录）", ""]
    # 失败原因
    if failures:
        lines += ["### ❌ 失败教训", ""]
        for r in failures[:8]:
            reason = (r.get("reason") or (r.get("stderr_tail") or "")[:80] or "未记录原因").strip()
            lines += [f"- {r.get('runId')} [{r.get('status')}]: {reason}", ""]
    else:
        lines += ["### ❌ 失败教训", "- （暂无失败记录）", ""]
    lines += [f"---", f"*知识卡片自动生成于 {_now()} · 运行 {run_id}*"]
    note = "\n".join(lines)

    # 落盘: knowledge_cards/<ast_hash>.md
    kdir = os.path.join(NOTES_DIR, "knowledge_cards")
    os.makedirs(kdir, exist_ok=True)
    fname = f"{ast_hash}.md"
    path = os.path.join(kdir, fname)
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(note)
        return {"ok": True, "file": fname, "path": path, "chars": len(note),
                "n_runs": len(runs)}
    except OSError as e:
        return {"error": f"写入失败: {e}"}


def _knowledge_card_for(run_id: str) -> dict | None:
    """返回该 run 对应因子的知识卡片内容(供前端「知识卡片」页签)。"""
    from certalpha._paths import NOTES_DIR
    snap = _read_report_snapshot(run_id) or {}
    hist = _run_history_row(run_id) or {}
    factor = snap.get("factor") or hist.get("factor") or {}
    expr = str(factor.get("expression") or "")
    if not expr:
        return None
    try:
        from certalpha.orchestrator import canonical_ast_hash
        ast_hash = canonical_ast_hash(expr)
    except Exception:
        return None
    kdir = os.path.join(NOTES_DIR, "knowledge_cards")
    p = os.path.join(kdir, f"{ast_hash}.md")
    if not os.path.exists(p):
        # 未生成则现场生成
        res = _save_knowledge_card(run_id)
        if not res.get("ok"):
            return None
    try:
        with open(p, encoding="utf-8") as f:
            text = f.read()
        return {"ast_hash": ast_hash, "expr": expr,
                "name": factor.get("name", ""), "content": text,
                "chars": len(text), "lines": text.count("\n") + 1}
    except OSError:
        return None


def _log_learning(run_id: str) -> dict:
    """把运行经验写入 NOTES_DIR 作为 learning_<date>_<runid>.md, 自动纳入 RAG 知识库。"""
    from certalpha._paths import NOTES_DIR
    snap = _read_report_snapshot(run_id) or {}
    hist = _run_history_row(run_id) or {}
    factor = snap.get("factor") or hist.get("factor") or {}
    expr = str(factor.get("expression") or "")
    if not expr:
        return {"error": "无表达式, 无法沉淀"}
    a = _advice_for(run_id)
    if a.get("status") in ("duplicate",):
        return {"error": "重复运行, 无需沉淀"}
    status = a["status"]
    kind = snap.get("kind") or hist.get("kind") or "prescreen"
    family = str(factor.get("family") or "unknown")
    ts = _now().replace(":", "-").replace(" ", "_")
    fname = f"learning_{ts}_{run_id[:12]}.md"
    path = os.path.join(NOTES_DIR, fname)
    title = f"[{'OK' if status == 'success' else 'X'}] {family} {kind} — {expr[:60]}"
    m = snap.get("metrics") or hist.get("metrics") or {}
    tags = [family, status, kind, "auto_learning"]
    note = f"""# {title}

- **表达式**: `{expr}`
- **运行 ID**: {run_id}
- **时间**: {_now()}
- **类型**: {kind}
- **状态**: {status}
- **家族**: {family}
- **标签**: {', '.join(tags)}

## 指标

| 指标 | 值 |
| --- | --- |
| RankIC | {m.get('rankic', '—')} |
| ICIR | {m.get('icir', '—')} |
| DSR | {m.get('dsr', '—')} |
| PBO | {m.get('pbo', '—')} |
| 覆盖度 | {m.get('coverage', '—')} |
| 换手率 | {m.get('turnover', '—')} |

## 测试摘要

{a['summary']}

## 优化方向

"""
    for ad in a["advices"]:
        note += f"- **{ad['text']}** — {ad['hint']}\n"
    note += f"\n---\n*自动沉淀于 {_now()}*"
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(note)
        return {"ok": True, "file": fname, "path": path, "chars": len(note)}
    except OSError as e:
        return {"error": f"写入失败: {e}"}



def _load_providers() -> dict:
    """读 providers.json；旧版明文/弱混淆 key 发现后立即从磁盘清除。"""
    if not PROVIDERS_FILE.exists():
        return {}
    try:
        data = json.loads(PROVIDERS_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            migrated = False
            for p in data.values():
                if isinstance(p, dict) and "api_key" in p:
                    p.pop("api_key", None)
                    migrated = True
            if migrated:
                _save_providers(data)
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return {}


def _save_providers(registry: dict) -> None:
    """原子写 provider 非密密配置；api_key 无条件剔除。"""
    PROVIDERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROVIDERS_FILE.with_suffix(".json.tmp")
    out = {}
    for n, p in registry.items():
        p = dict(p)
        p.pop("api_key", None)
        out[n] = p
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(PROVIDERS_FILE)


def _normalize_models(raw) -> list:
    """models 兼容数组/逗号字符串/None → 统一 list。"""
    if isinstance(raw, str):
        return [x.strip() for x in raw.split(",") if x.strip()]
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    return []


def _provider_public(name: str, p: dict) -> dict:
    """对外视图: 永不回显 api_key, 只暴露 has_key 与 key_tail(末4位)。"""
    key = _PROVIDER_KEYS.get(name, "")
    return {
        "name": name,
        "base_url": p.get("base_url", ""),
        "model": p.get("model", ""),
        "temperature": p.get("temperature"),
        "models": _normalize_models(p.get("models")),
        "has_key": bool(key),
        "key_tail": key[-4:] if key else "",
        "active": bool(p.get("active")),
    }


def _all_providers_public() -> list[dict]:
    reg = _load_providers()
    out = [_provider_public(n, p) for n, p in reg.items()]
    out.sort(key=lambda x: (not x["active"], x["name"]))
    return out


def _activate_provider(name: str) -> dict | None:
    """激活命名 provider: 同步 llm_settings + llm_key + 清模型缓存。

    返回该 provider 的公开视图; 名称不存在返回 None。active 标志只保留一处。
    """
    reg = _load_providers()
    p = reg.get(name)
    if p is None:
        return None
    for n, q in reg.items():
        q["active"] = (n == name)
    _save_providers(reg)
    Handler.llm_settings.update({
        "provider": name,
        "endpoint": p.get("base_url", ""),
        "model": p.get("model", ""),
        "temperature": p.get("temperature"),
        "models": _normalize_models(p.get("models")),
        "has_key": bool(_PROVIDER_KEYS.get(name)),
    })
    Handler.llm_key = _PROVIDER_KEYS.get(name, "")
    Handler._models_cache.update(at=0, models=None, source="")   # 缓存失效, 下回重新发现
    return _provider_public(name, p)


def _upsert_provider(body: dict) -> dict:
    """新增/更新命名 provider。name 必填; api_key 缺省时保留旧值(编辑场景)。"""
    name = str(body.get("name", "")).strip()
    if not name:
        raise ValueError("provider name 必填")
    reg = _load_providers()
    old = reg.get(name, {})
    p = dict(old)
    for k in ("base_url", "model"):
        if k in body and body[k] is not None:
            p[k] = str(body[k]).strip()
    if body.get("models") is not None:
        raw = body["models"]
        if isinstance(raw, str):
            p["models"] = [x.strip() for x in raw.split(",") if x.strip()]
        elif isinstance(raw, list):
            p["models"] = [str(x).strip() for x in raw if str(x).strip()]
    if body.get("temperature") is not None:
        try:
            p["temperature"] = max(0.0, min(float(body["temperature"]), 2.0))
        except (TypeError, ValueError):
            pass
    if body.get("api_key"):
        _PROVIDER_KEYS[name] = str(body["api_key"]).strip()
    p.pop("api_key", None)
    if "active" in body and body["active"]:
        p["active"] = True
    p.setdefault("base_url", "https://api.deepseek.com")
    p.setdefault("model", "deepseek-chat")
    reg[name] = p
    _save_providers(reg)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT_DEFAULT)
    ap.add_argument("--proxy", default="", help="出网代理, 如 http://127.0.0.1:7897 "
                      "(不设则直连; 影响 LLM API 与 arxiv 论文爬取)")
    ap.add_argument("--key", default="", help="BAI/OpenAI 兼容 API Key(评委自备; "
                      "也可设环境变量 BAI_API_KEY)")
    ap.add_argument("--key-file", default="", help="从文件读 key(每行 KEY=VALUE, 取 BAI_API_KEY)")
    args = ap.parse_args()
    if args.proxy:
        os.environ["HTTPS_PROXY"] = os.environ["HTTP_PROXY"] = args.proxy
        print(f"[NET] 出网代理: {args.proxy} (LLM API + arxiv 爬取均走此代理)")
    Handler.runner = ResearchRunner()
    startup_key = ""
    if args.key:
        startup_key = args.key.strip()
        Handler.llm_key = startup_key
        Handler.llm_settings["has_key"] = True
        print(f"[LLM] 已加载命令行 API Key(末4位 ****{Handler.llm_key[-4:]})")
    elif args.key_file:
        for line in open(args.key_file, encoding="utf-8"):
            line = line.strip()
            if line.startswith("BAI_API_KEY="):
                startup_key = line.split("=", 1)[1].strip().strip('"\'')
                Handler.llm_key = startup_key
                Handler.llm_settings["has_key"] = True
                print(f"[LLM] 已从 {args.key_file} 加载 BAI API Key(末4位 ****{Handler.llm_key[-4:]})")
                break
    # 无显式启动参数时，始终尝试从 Hermes .env 读取 BAI key；
    # 不能只在“无激活 provider”时读取，否则注册表一旦有 active 项仍会离线。
    if not startup_key:
        startup_key = _load_bai_key_from_hermes_env()
        if startup_key:
            Handler.llm_key = startup_key
            Handler.llm_settings["has_key"] = True
            print("[LLM] 已从 Hermes 环境自动加载 BAI API Key(进程内存, 不落盘)")
    # 启动时恢复上次激活的 provider(注册表优先)
    reg = _load_providers()
    active = next((n for n, p in reg.items() if p.get("active")), None)
    if active:
        # providers.json 只保存非密钥元数据。启动参数/环境文件读取到的 key
        # 必须先绑定到当前激活 provider，否则 _activate_provider 会把它清空。
        if startup_key:
            _PROVIDER_KEYS[active] = startup_key
        _activate_provider(active)
        print(f"[LLM] 已恢复上次激活 provider: {active} (key_bound={bool(_PROVIDER_KEYS.get(active))}, has_key={Handler.llm_settings.get('has_key')})")
    elif not Handler.llm_key:
        # 保留无 provider 时的旧兜底分支；通常 startup_key 已在上面加载。
        Handler.llm_key = _load_bai_key_from_hermes_env()
        if Handler.llm_key:
            Handler.llm_settings["has_key"] = True
            print("[LLM] 已从 Hermes 环境自动加载 BAI API Key(进程内存, 不落盘)")
            print(f"[LLM] provider=bai endpoint={Handler.llm_settings['endpoint']} "
                  f"model={Handler.llm_settings['model']}")
    print(f"执行方式: {Handler.runner.executionModeLabel()}")
    print(f"[LLM] provider registry: {PROVIDERS_FILE} (providers={len(reg)})")
    print(f"CertAlpha 研究工作台 → http://127.0.0.1:{args.port}")
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


# ResearchRunner 辅助标签(避免模板里散落三元)
def _mode_label(self) -> str:
    return "既有 Python 脚本" if self.mode == "python_script" else "离线内置演示回退"


ResearchRunner.executionModeLabel = _mode_label  # type: ignore[attr-defined]

if __name__ == "__main__":
    main()
