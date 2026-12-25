"""CertAlpha 研究工作台服务器 — 静态前端 + /api/workspace/* 后端(标准库实现).

架构(对应工作台规范第十二节):
    ResearchRunner
    ├── PythonScriptRunner   真实脚本执行(venv python + data/exp_data 快照)
    └── OfflineDemoRunner    离线内置演示回退(合成面板, 明确标注"演示数据")

启动:
    .venv/Scripts/python scripts/workspace_server.py [--port 8600]
    # 若 webapp-ui/dist 存在则同时托管前端; 否则仅 API(开发模式用 vite 代理)

安全:
    - API Key 默认仅存进程内存；显式选择后可保存到 Windows 凭据管理器
    - 项目文件/历史/报告不保存或回显密钥
    - 运行记录与报告快照绑定 runId + 指纹 + stdout/stderr
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import uuid
import urllib.error
import urllib.request
from functools import wraps
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT))

from certalpha.chat_progress import begin_progress, record_progress, snapshot_progress
from certalpha import response_style
from certalpha._paths import CACHE_DIR, RUNS_DIR  # noqa: E402
from certalpha.llm_connection import discover_models, normalize_base_url, probe_connection  # noqa: E402
from certalpha.provider_credentials import (  # noqa: E402
    STORAGE as CREDENTIAL_STORAGE, store_provider_key, load_provider_key,
    delete_provider_key,
)

WORKDIR = Path(RUNS_DIR) / "workspace"
# 测试钩子: CERTALPHA_HISTORY 可指向临时台账(链预算/幂等测试用), 默认不变
HISTORY_FILE = Path(os.environ.get("CERTALPHA_HISTORY") or (WORKDIR / "history.jsonl"))
# §6.1 可配置超时(2026-10-15): 默认沿用 1200s; 测试可缩(CERTALPHA_RUN_TIMEOUT_S)
_RUN_TIMEOUT_S = int(os.environ.get("CERTALPHA_RUN_TIMEOUT_S") or "1200")
PENDING_FILE = WORKDIR / "pending_confirm.jsonl"   # 预筛通过 → 待确认队列(ast_hash 去重)
DIST_DIR = PKG_ROOT / "webapp-ui" / "dist"
PORT_DEFAULT = 8600


def _decode_stream(data: bytes | None) -> str:
    """子进程输出解码 —— 回测乱码根因修复(2026-10-06)。

    旧实现 subprocess.run(..., text=True, encoding="utf-8") 直接按 utf-8 解码, 而中文
    CSMARows 上子进程未设 PYTHONUTF8 时 stdout 默认 cp936 写出, 中文全变 mojibake
    (report_snapshot 的 note 显示为 "Top-10 ��ͷ���, ���߳ɱ0.155%/...")。
    先按 utf-8 严格解; 失败说明是本地码页字节, 转按 GBK 兜底, 保证可读。
    """
    if not data:
        return ""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("gbk", errors="replace")

# 多 provider 注册表只存非敏感配置；用户可显式选择 Windows 凭据存储。
PROVIDERS_FILE = WORKDIR / "providers.json"
FAVORITES_FILE = WORKDIR / "favorites.json"   # 用户收藏(策略名/历史 runId 两类)
CHAT_SESSIONS_FILE = WORKDIR / "chat_sessions.json"  # 会话历史(不含 API Key/线程对象)
# 长期记忆与对话摘要独立存放: 删除会话时可分别选择保留/删除, 不混进原文记录。
CHAT_MEMORY_FILE = WORKDIR / "chat_memory.json"
CHAT_SUMMARIES_FILE = WORKDIR / "chat_summaries.json"

# 与前端附件额度配套的服务端消息上限。即使绕过网页直接调用 API，
# 也不能把任意大文本灌入会话并挤爆模型上下文或会话历史文件。
MAX_CHAT_MESSAGE_CHARS = 120_000
_PROVIDER_KEYS: dict[str, str] = {}
_PROVIDER_LOCK = threading.RLock()


def _provider_locked(fn):
    @wraps(fn)
    def locked(*args, **kwargs):
        with _PROVIDER_LOCK:
            return fn(*args, **kwargs)
    return locked


from certalpha.task_llm import client as task_client, freeze as freeze_llm_task
from certalpha.task_llm import bind as bind_llm, for_model, model_id


def _llm_snapshot() -> dict:
    with _PROVIDER_LOCK:
        return {**Handler.llm_settings, "models": list(Handler.llm_settings.get("models") or []),
                "api_key": Handler.llm_key}


def _generation_request(body):
    """Keep transport options out of validated evidence and model prompts."""
    if not isinstance(body, dict):
        raise ValueError("生成请求须为对象")
    payload = dict(body)
    selected = model_id(payload.pop("model", None))
    settings = _llm_snapshot()
    if selected or settings.get("api_key"):
        settings = for_model(settings, selected)
    return payload, settings

_HERE = Path(__file__).resolve().parent
VENV_PYTHON = PKG_ROOT / ".venv" / "Scripts" / "python.exe"
PYTHON = str(VENV_PYTHON if VENV_PYTHON.exists() else sys.executable)

# 离线演示候选（公式仅用工程白名单算子；RAG 命中只算研究线索，
# 证据等级必须由原文定位、人工复核与方法对齐门禁共同判定）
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
    # CSMAR 世界就位(data_csmar parquet 主表)同样开启真实回测模式
    try:
        from certalpha.csmar_loader import csmar_available
        if csmar_available():
            return "python_script"
    except Exception:  # noqa: BLE001
        pass
    return "offline_demo"


# ---------------------------------------------------------------------------
# 拒绝卡修订闭环 (用户裁定 2026-10-12; 台账 docs/裁定台账_拒绝卡修订闭环_20261012.md)
# 预注册验收: ①修订链100%带parent指针 ②每链K≤3 ③修订后仍拒原样保留
#   ④无人工授权不执行 ⑤既有台账回读不破 ⑥阈值冻结 ⑦不碰sealed holdout
REVISE_MAX_CHAIN = 3


def _prescreen_budget(factor, registry):
    """Read-only, before creating a run directory, registering a hypothesis or spawning."""
    from certalpha.dual_track import verified_events
    from certalpha.research_campaign import preview
    if not isinstance(factor, dict) or not isinstance(factor.get("expression"), str):
        raise ValueError("缺少预筛公式")
    if type(factor.get("avoid_repeat", False)) is not bool:
        raise ValueError("重复试验选项无效")
    events = verified_events(registry)
    card = factor
    if factor.get("hyp_id"):
        regs = [r for r in events if r.get("kind") == "register"
                and r.get("hyp_id") == factor["hyp_id"] and r.get("track") == "exploratory"]
        if len(regs) != 1:
            raise ValueError("找不到唯一的探索登记")
        card = regs[0]["card"]
    from certalpha.free_hub import near
    history = _history_rows()
    result = preview(events, card, factor, history)
    result["related"] = near(factor, history)
    return result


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
8. 只输出 JSON, 无任何前后缀文字。""" + response_style.FACTOR_FIELDS


def _init_run_state(rec: dict, *, event: str = "submitted") -> None:
    """建立权威执行状态；legacy ``status`` 只保留给旧前端兼容。"""
    from certalpha.status_model import initialize_run_state
    initialize_run_state(rec, initial="queued", event=event)


def _transition_run(rec: dict, target: str, *, event: str,
                    error_class: str = "", detail: str = "",
                    evaluated: bool | None = None) -> None:
    """唯一状态写入口：非法跳转立即抛错，防止终态被第二个线程覆盖。"""
    from certalpha.status_model import transition_run_state
    transition_run_state(rec, target, event=event, error_class=error_class,
                         detail=detail, evaluated=evaluated)


def _ensure_running(rec: dict, *, event: str) -> None:
    """兼容直接单测调用；正常线程路径已由 _guarded 完成 queued→running。"""
    if not rec.get("execution_state"):
        _init_run_state(rec, event="legacy_or_direct_call")
    state = str(rec.get("execution_state") or "")
    if state == "queued":
        _transition_run(rec, "running", event=event)
    elif state != "running":
        from certalpha.status_model import InvalidStateTransition
        raise InvalidStateTransition(
            f"worker cannot start from terminal state {state}")


def _parse_factor_worker_result(stdout: str, exit_code: int) -> dict:
    """A printed success marker cannot override a failed process exit."""
    result = None
    for line in reversed(stdout.splitlines()):
        if line.startswith("##WS_RESULT## "):
            try:
                result = json.loads(line[len("##WS_RESULT## "):])
            except json.JSONDecodeError:
                result = None
            break
    if exit_code != 0:
        if (exit_code == 4 and isinstance(result, dict)
                and result.get("error_class") == "TRIAL_LEDGER_ERROR"):
            return dict(status="failed", execution_state="infra_error", evaluated=False,
                        error_class="TRIAL_LEDGER_ERROR", evidence_state="incomplete",
                        reason=result.get("reason") or "试验台账证据不完整")
        if (exit_code == 3 and isinstance(result, dict)
                and result.get("status") == "failed"
                and result.get("execution_state") == "data_error"
                and result.get("error_class") == "BACKTEST_DATA_GAP"
                and result.get("evaluated") is False):
            # Keep the diagnostic, never accept any partial performance payload.
            return {k: result[k] for k in ("status", "execution_state", "error_class",
                    "evaluated", "reason", "data_gap", "chart_error", "chart",
                    "sealed_result", "sealed_result_sha256", "contract_sha256") if k in result}
        return {"status": "failed", "execution_state": "infra_error", "evaluated": False,
                "error_class": "WORKER_NONZERO_EXIT",
                "reason": f"运行进程异常退出（exitCode={exit_code}），不接受其部分结果；请查看 stderr"}
    if not isinstance(result, dict) or not isinstance(result.get("status"), str):
        return {"status": "failed", "execution_state": "infra_error", "evaluated": False,
                "error_class": "WORKER_EXITED_WITHOUT_RESULT",
                "reason": "未取得有效运行结果（见 stderr）"}
    return result


def _finish_execution(rec: dict, *, event: str) -> None:
    """根据子任务结果收敛为严格终态；经济拒绝仍属于执行成功。"""
    from certalpha.status_model import classify_execution_outcome
    out = classify_execution_outcome(
        legacy_status=str(rec.get("status") or "failed"),
        result=rec.get("result") or {},
        stderr=str(rec.get("stderr") or ""),
        timed_out=bool(rec.get("timed_out")),
        cancelled=str(rec.get("status") or "") == "cancelled",
    )
    _transition_run(rec, out.state, event=event,
                    error_class=out.error_class,
                    detail=str((rec.get("result") or {}).get("reason")
                               or rec.get("stderr") or "")[:500],
                    evaluated=out.evaluated)


class ResearchRunner:
    """后台执行器: prescreen/confirm 走子进程; ai_generate 进程内线程(真 LLM API)。"""


    def __init__(self):
        self.runs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.mode = _detect_execution_mode()
        # §6.1 工程可靠性(2026-10-15): 并发闸(默认2小并发, 可配置)/取消登记/
        # 活动任务持久化/重启核对。上限以实测峰值决定, 不按标称内存推断。
        from certalpha.task_control import max_concurrent
        self.sem = threading.Semaphore(max_concurrent())
        self.cancel_events: dict[str, threading.Event] = {}
        self.child_pids: dict[str, int] = {}
        self.tids: dict[str, int] = {}
        # 一次性能力 token 只在父进程内存中按 runId 暂存，绝不进入 rec、
        # active_tasks、job envelope、stdout、历史或报告。
        self.run_secrets: dict[str, str] = {}
        self.active_path = WORKDIR / "active_tasks.json"
        self._recover_interrupted()

    # ------------------------------------------------------------------
    def _recover_interrupted(self):
        """Only orphaned jobs are recoverable. Never clear another runner's jobs."""
        from certalpha.task_control import file_lock, load_active
        from certalpha.run_recovery import owner_may_be_live, recorded, run_folder, terminal_snapshot
        if not self.active_path.exists():
            return
        with file_lock(self.active_path.with_suffix(".recovery")) as locked:
            if not locked:
                return
            for rid, meta in load_active(self.active_path).items():
                if not isinstance(meta, dict) or owner_may_be_live(meta):
                    continue
                try:
                    folder = run_folder(WORKDIR, rid)
                    with file_lock(HISTORY_FILE) as locked_history:
                        if not locked_history:
                            continue
                        done = recorded(HISTORY_FILE, rid)
                    if not done:
                        kind = meta.get("kind") or (meta.get("rec") or {}).get("kind")
                        snap = terminal_snapshot(folder, rid, kind)
                        if snap is not None:
                            self._append_history(snap)
                        else:
                            self._record_interruption(rid, meta, folder)
                    self._active_remove(rid)
                except Exception as exc:
                    # Preserve unresolved entries for a later recovery attempt.
                    self._active_update(rid, {"recovery_error": type(exc).__name__})

    def _record_interruption(self, rid, meta, folder):
        from certalpha.task_control import kill_tree
        from certalpha.run_recovery import trace_failure
        from certalpha.status_model import is_terminal
        rec = dict(meta.get("rec") or {})
        rec["runId"] = rid
        rec["kind"] = rec.get("kind") or meta.get("kind") or ""
        if not rec.get("execution_state"):
            _init_run_state(rec, event="legacy_active_recovered")
        if is_terminal(rec):
            self._append_history(rec)
            return
        pid = int(meta.get("child_pid") or 0)
        if pid > 0:
            expect = "confirmation_worker" if rec["kind"] == "confirm" else "_ws_run_factor"
            kill_tree(pid, expect=expect)
        note = "服务重启，任务中断（未恢复执行权）"
        _transition_run(rec, "interrupted", event="service_restarted", detail=note, evaluated=False)
        rec.update(status="interrupted", exitCode=-1, finishedAt=_now(),
                   stderr=((rec.get("stderr") or "") + " | " + note).strip(" |"),
                   result={"reason": note, "evaluated": False})
        rec.setdefault("executionMode", "未知(历史未记录)")
        rec.setdefault("factor", {})
        rec.setdefault("stdout", "")
        rec.setdefault("startedAt", None)
        trace_failure(rec, folder)
        _stamp_research(rec)
        if rec["kind"] == "prescreen" and folder.is_dir():
            plan = folder / "branch_plan.json"
            if plan.is_file():
                rec["branch_plan"] = json.loads(plan.read_text(encoding="utf8"))
            self._snapshot_report(rec, folder)
        self._append_history(rec)

    def _active_put(self, rec: dict):
        from certalpha.task_control import active_update, slim_rec_for_active
        try:
            active_update(self.active_path, rec["runId"],
                          patch={"kind": rec.get("kind"),
                                 "status": rec.get("status"),
                                 "execution_state": rec.get("execution_state"),
                                 "state_history": rec.get("state_history"),
                                 "pid_host": os.getpid(),
                                 "rec": slim_rec_for_active(rec)})
        except Exception:  # noqa: BLE001
            pass  # 活动表写失败不阻塞任务启动

    def _active_update(self, run_id: str, patch: dict):
        from certalpha.task_control import active_update
        try:
            active_update(self.active_path, run_id, patch=patch)
        except Exception:  # noqa: BLE001
            pass

    def _active_remove(self, run_id: str):
        from certalpha.task_control import active_update
        try:
            active_update(self.active_path, run_id, remove=True)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------
    def _guarded(self, rec: dict, fn, *args):
        """§6.1 并发闸: 排队→运行→收尾。取消在闸前拦截(不起子进程,
        不消耗正式检验预算)。"""
        rid = rec["runId"]
        ev = self.cancel_events.get(rid)
        acquired = False
        while not acquired:
            if ev is not None and ev.is_set():
                self._finish_cancelled(rec)
                return
            acquired = self.sem.acquire(timeout=0.5)
        try:
            _transition_run(rec, "running", event="worker_started")
            rec["status"] = "running"
            self._active_update(rid, {
                "status": "running",
                "execution_state": rec.get("execution_state"),
                "state_history": rec.get("state_history"),
            })
            fn(*args)
        except Exception as exc:
            # If finalization failed, do not lose the recovery pointer.
            self._active_update(rid, {"pid_host": None, "child_pid": None,
                                      "recovery_error": type(exc).__name__})
            raise
        else:
            self._active_remove(rid)
        finally:
            self.sem.release()
            with self.lock:
                self.cancel_events.pop(rid, None)
                self.tids.pop(rid, None)
                self.run_secrets.pop(rid, None)

    def _finish_cancelled(self, rec: dict):
        """排队中取消: 不起子进程、不落计算, 但照样落账(可审计)。"""
        rec["status"] = "cancelled"
        rec["stderr"] = "任务在排队中被取消"
        rec["result"] = {"reason": rec["stderr"], "evaluated": False}
        rec["exitCode"] = -1
        _transition_run(rec, "cancelled", event="cancelled_before_start",
                        evaluated=False)
        rec["finishedAt"] = _now()
        from certalpha.run_recovery import trace_failure
        trace_failure(rec, WORKDIR / rec["runId"])
        _stamp_research(rec)
        try:
            self._snapshot_report(rec, WORKDIR / rec["runId"])
        except Exception:  # noqa: BLE001
            pass
        try:
            self._append_history(rec)
        except Exception as exc:
            self._active_update(rec["runId"], {"pid_host": None, "recovery_error": type(exc).__name__})
        else:
            self._active_remove(rec["runId"])
        with self.lock:
            self.cancel_events.pop(rec["runId"], None)

    def cancel_run(self, run_id: str) -> dict | None:
        """§6.1 任务取消: 排队=出队落账; 运行中=终止子进程树+中断 LLM 调用。"""
        with self.lock:
            rec = self.runs.get(run_id)
            ev = self.cancel_events.get(run_id)
            pid = self.child_pids.get(run_id)
            tid = self.tids.get(run_id)
        if rec is None:
            return None
        from certalpha.status_model import is_terminal
        if is_terminal(rec) or str(rec.get("status")) in (
                "success", "failed", "cancelled", "interrupted",
                "rejected", "timeout"):
            return None  # 已结束, 无可取消
        if ev is None:
            with self.lock:
                ev = self.cancel_events.setdefault(run_id,
                                                   threading.Event())
        ev.set()
        state = ("cancelling_running"
                 if rec.get("status") == "running" else "cancelling_queued")
        if pid:
            from certalpha.task_control import kill_tree
            _expect = ("confirmation_worker" if rec.get("kind") == "confirm"
                       else "_ws_run_factor")
            if kill_tree(pid, expect=_expect):
                state = "cancelling_running(child)"
        if tid:
            try:
                from certalpha.llm_adapter import request_cancel
                request_cancel(int(tid))
                state = "cancelling_ai"
            except Exception:  # noqa: BLE001
                pass
        return {"ok": True, "runId": run_id, "state": state,
                "previous_status": rec.get("status")}

    # ------------------------------------------------------------------
    def start(self, kind: str, factor: dict, llm: dict | None = None,
              lineage: dict | None = None, *, secret: str = "", subagent: dict | None = None) -> dict:
        from certalpha import dual_track as _dt
        from certalpha.confirmation_runtime import (
            verify_contract_fingerprints, write_job_exclusive,
        )
        registry = _dt.resolve_registry(str(PKG_ROOT / "certalpha_runs" /
                                             "hyp_registry.jsonl"))
        from certalpha.prescreen_options import resolve_options
        selection = None
        carried=(factor.get('params') or {}).get('observationRefs')
        if carried is not None:
            from certalpha.observation_refs import summaries
            if not isinstance(carried,list) or not 1<=len(carried)<=8 or any(not isinstance(r,dict) for r in carried):
                raise ValueError("无效的回测观察引用")
            from certalpha.observation_refs import require_research_time
            require_research_time(carried)
            summaries(WORKDIR,carried)  # Verify frozen receipts before allocating a trial.
        if kind == "prescreen":
            from certalpha.intent_probe import require_factor
            intent_probe = require_factor(factor)
            from certalpha.paper_data_gate import require_paper_data
            require_paper_data(factor, repo_root=PKG_ROOT, demo=self.mode != "python_script", exploratory=True)
            selection = resolve_options(factor.get("prescreen_options"))
        elif factor.get("prescreen_options") is not None:
            raise ValueError("正式确认和因子生成不可应用探索初筛参数")
        from certalpha.branch_feedback import prepare as prepare_branch
        branch_plan = prepare_branch(HISTORY_FILE, factor) if kind == "prescreen" else None
        frozen_contract = None
        confirm_knowledge_report = None
        confirm_method_spec_reports = None
        confirm_method_alignment_report = None
        if kind == "confirm":
            hyp_id = str(factor.get("hyp_id") or "").strip()
            cited = str(factor.get("contract_sha256") or "").strip()
            if not hyp_id or not cited:
                raise _dt.GateBlocked("no_contract_cited",
                                      "API 确证须提供 hyp_id + contract_sha256")
            frozen_contract = _dt.frozen_contract(
                hyp_id, cited, registry_path=str(registry), strict_run_id=True)
            _verified_contract = verify_contract_fingerprints(frozen_contract, PKG_ROOT)
            confirm_knowledge_report = _verified_contract.get("knowledge_verification")
            confirm_method_spec_reports = list(
                (_verified_contract.get("knowledge_method_spec_reports") or {}).values())
            confirm_method_alignment_report = _verified_contract.get(
                "knowledge_method_alignment_report")
            run_id = str(frozen_contract.get("run_id") or "").strip()
            if not run_id:
                raise _dt.GateBlocked("contract_run_id_missing")
            if not secret:
                raise _dt.GateBlocked("holdout_token_missing",
                                      "确证须由用户提供一次性 holdout token")
            execution = frozen_contract["execution"]
            # 后续执行只采用冻结合同字段；请求体中的表达式/池/日期无权覆盖。
            factor = {
                "id": str(frozen_contract.get("factor_id") or hyp_id),
                "name": str(frozen_contract.get("title") or hyp_id),
                "expression": str(frozen_contract["expression"]),
                "direction": frozen_contract["expected_sign"],
                "family": str(frozen_contract.get("family") or "price_volume"),
                "hypothesis": str(frozen_contract["hypothesis"]),
                "mechanism": str(frozen_contract.get("mechanism") or ""),
                "data_source": str(execution["data_source"]),
                "universe": str(execution["universe"]),
                "start_date": str(execution["start_date"]),
                "end_date": str(execution["end_date"]),
                "hyp_id": hyp_id,
                "contract_sha256": cited,
                "knowledge_model": frozen_contract.get("knowledge_model") or {},
            }
        else:
            run_id = f"ws_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        from certalpha.multifactor_contract import direction_of
        params = dict(factor.get("params") or {})
        if factor.get("direction") is not None:
            params["direction"] = direction_of(factor)
        if kind == "prescreen" and self.mode == "python_script":
            budget_view = _prescreen_budget(factor, registry)
            if budget_view["blocked"]:
                raise _dt.GateBlocked(budget_view["blocked"], "试验预算或重复设置检查未通过，未启动任务")
        run_dir = WORKDIR / run_id
        # runId 是不可变版本键；已存在就拒绝，绝不复用目录或覆盖旧结果。
        run_dir.mkdir(parents=True, exist_ok=False)

        if selection is not None:
            with (run_dir / "prescreen_selection.json").open("x", encoding="utf-8") as f:
                json.dump(selection, f, ensure_ascii=False, indent=2)
        auto_registered_at = None
        if kind == "prescreen":
            hyp_id = str(factor.get("hyp_id") or f"EXP-{run_id}").strip()
            if not factor.get("hyp_id"):
                budget = factor.get("exploration_budget") or {"max_trials": 1,
                                                               "source": "single_api_run"}
                viewed = factor.get("viewed_windows") or [
                    f"{factor.get('start_date') or 'default'}/"
                    f"{factor.get('end_date') or 'default'}"]
                registration = _dt.register_hypothesis({
                    "title": str(factor.get("name") or factor.get("id") or hyp_id),
                    "hypothesis": str(factor.get("hypothesis") or "未提供"),
                    "exploration_budget": budget,
                    "viewed_windows": viewed,
                }, track="exploratory", registry_path=str(registry), hyp_id=hyp_id)
                auto_registered_at = registration["registered_at"]
            factor = {**factor, "hyp_id": hyp_id}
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
        from certalpha.evidence_grading import grade_factor_evidence
        evidence_grade = grade_factor_evidence(
            factor, knowledge_report=confirm_knowledge_report,
            method_spec_reports=confirm_method_spec_reports,
            method_alignment_report=confirm_method_alignment_report)
        rec = {
            "runId": run_id, "kind": kind,
            **({"intent_probe": intent_probe} if kind == "prescreen" else {}),
            "prescreen_selection": selection,
            "status": "queued",
            # 方案(用户贴文 P0-8, 2026-10-06): 生成期的数据源/股票池/目标族
            # 必须随 run 记录保留, 否则点击预筛会静默回落 static(语义漂移)。
            "factor": {**{k: factor.get(k, "") for k in
                          ("id", "name", "expression", "family",
                           "hypothesis", "mechanism")},
                       "prescreen_options": factor.get("prescreen_options") if kind == "prescreen" else None,
                       "data_source": factor.get("data_source") or "static",
                       "universe": factor.get("universe") or "",
                       "target_family": factor.get("target_family") or "",
                       "subfamily": factor.get("subfamily") or "",
                       "params": params,
                       "reference_version": factor.get("reference_version"),
                       "selected_parent": factor.get("selected_parent"),
                       "memory_mode": factor.get("memory_mode") or "retrieve",
                       "research_intent": factor.get("research_intent") or "",
                       "expected_window": factor.get("expected_window"),
                       "generation_query": factor.get("generation_query") or "",
                       "kb_docs": factor.get("kb_docs") or factor.get("kbDocs") or [],
                       "knowledge_model": factor.get("knowledge_model") or {},
                       "parent_run_id": factor.get("parent_run_id") or "",
                       "paper_sources": factor.get("paper_sources") or [],
                       "paper_data_required": bool(factor.get("paper_data_required")),
                       "evidence_grade": evidence_grade},
            "dateRange": {"start": factor.get("start_date") or "",
                          "end": factor.get("end_date") or ""},
            "startedAt": (_after_registration(auto_registered_at)
                          if auto_registered_at is not None else _dt._now()),
            "finishedAt": None,
            "stdout": "", "stderr": "", "exitCode": None,
            "executionMode": ("独立确证 worker（冻结合同）" if kind == "confirm"
                              else "既有 Python 脚本" if self.mode == "python_script"
                              else "离线内置演示回退"),
            "demo": False if kind == "confirm" else self.mode != "python_script",
            "result": None,
            "experiment": {
                "operation": factor.get("experiment_operation") or "自动",
                "hypothesis": factor.get("experiment_hypothesis") or "",
                "changes": factor.get("experiment_changes") or [],
                "expected": factor.get("experiment_expected") or "",
                "warnings": _exp_warnings,
            },
        }
        if branch_plan:
            from certalpha.task_control import atomic_write_text
            atomic_write_text(run_dir / "branch_plan.json", json.dumps(branch_plan, ensure_ascii=False, allow_nan=False))
            rec["branch_plan"] = branch_plan
        if subagent:
            rec["subagent"] = dict(subagent)
        if kind == "confirm":
            rec["track"] = "confirm"
            rec["hyp_id"] = factor["hyp_id"]
            rec["contract_sha256"] = factor["contract_sha256"]
            verified = verify_contract_fingerprints(frozen_contract, PKG_ROOT)
            permit = _dt.assert_run_entry(
                run_id, rec["startedAt"], track="confirm",
                hyp_id=factor["hyp_id"],
                contract_sha256=factor["contract_sha256"],
                live_fingerprints_=verified["live_fingerprints"],
                registry_path=str(registry))
            rec["track_permit"] = permit
            job = {
                "schema": "certalpha-confirmation-job-v1",
                "run_id": run_id, "hyp_id": factor["hyp_id"],
                "contract_sha256": factor["contract_sha256"],
                "registry_path": registry.relative_to(PKG_ROOT).as_posix(),
                "workdir": str(run_dir),
            }
            write_job_exclusive(run_dir / "confirmation_job_v1.json", job)
        elif kind == "prescreen":
            rec["track"] = "exploratory"
            rec["hyp_id"] = factor["hyp_id"]
            rec["track_permit"] = _dt.assert_run_entry(
                run_id, rec["startedAt"], track="exploratory",
                hyp_id=factor["hyp_id"], registry_path=str(registry))
            rec["exploration_trial"] = _dt.consume_exploration_trial(
                factor["hyp_id"], run_id, registry_path=str(registry),
                factor={**rec["factor"], "start_date": rec["dateRange"]["start"],
                        "end_date": rec["dateRange"]["end"], "avoid_repeat": factor.get("avoid_repeat", False)}
                if self.mode=="python_script" else None)
        _init_run_state(rec, event="submitted")
        # 拒绝卡修订闭环(用户裁定 2026-10-12): 血缘随 rec 走, 落盘见 _append_history
        if factor.get('llm_task'):
            rec['llm_task'] = factor['llm_task']
            rec['factor']['llm_task'] = factor['llm_task']
        if lineage:
            rec["lineage"] = lineage
        with self.lock:
            self.runs[run_id] = rec
            self.cancel_events[run_id] = threading.Event()
            if kind == "confirm":
                self.run_secrets[run_id] = str(secret)
        self._active_put(rec)  # §6.1 运行前持久化任务状态
        if kind == "ai_generate":
            threading.Thread(target=self._guarded,
                             args=(rec, self._run_ai, rec, llm or {}),
                             daemon=True).start()
            return rec
        if kind == "confirm":
            cmd = [PYTHON, str(_HERE / "confirmation_worker.py"),
                   "--job", str(run_dir / "confirmation_job_v1.json")]
        else:
            cmd = [PYTHON, str(_HERE / "_ws_run_factor.py"),
               "--mode", "prescreen" if kind == "prescreen" else "confirm",
               "--factor-id", rec["factor"]["id"] or run_id,
               "--name", rec["factor"]["name"],
               "--expression", rec["factor"]["expression"],
               "--family", rec["factor"]["family"] or "price_volume",
               "--hypothesis", rec["factor"]["hypothesis"],
               "--mechanism", rec["factor"]["mechanism"],
               "--factor-params-json", json.dumps(rec['factor'].get('params') or {}, ensure_ascii=False),
               "--workdir", str(run_dir)]
            cmd += ["--paper-context-json", json.dumps({
                k: factor.get(k) for k in ("target_family","research_intent","generation_query","expected_window","paper_sources", "paper_id", "paper_data_required",
                    "kb_docs", "kbDocs", "knowledge_model", "parent_run_id") if factor.get(k)
            }, ensure_ascii=False)]
            if selection is not None:
                cmd += ["--prescreen-options-json", json.dumps(factor.get("prescreen_options") or {"preset": "default"}, ensure_ascii=False)]
            if factor.get("start_date"):
                cmd += ["--start-date", str(factor["start_date"])]
            if factor.get("end_date"):
                cmd += ["--end-date", str(factor["end_date"])]
            exclude = factor.get("exclude") or []
            if isinstance(exclude, (str, dict)):
                exclude = [exclude]
            for spec in exclude:
                value = json.dumps(spec, ensure_ascii=False) if isinstance(spec, dict) else str(spec)
                cmd += ["--exclude", value]
            cmd += ["--pchip-max-gap", str(int(factor.get("pchip_max_gap") or 3))]
        # 数据源透传: csmar = 学校平台 CSMAR 日线世界 (用户裁定 2026-09-13, 禁 akshare)
        ds = factor.get("data_source") or "static"
        if ds not in ("static", "csmar"):
            ds = "static"
        if kind != "confirm" and ds == "csmar":
            cmd += ["--data-source", "csmar",
                    "--universe", str(factor.get("universe") or "zz1000")]
        if kind != "confirm" and self.mode != "python_script":
            cmd.append("--demo")
        threading.Thread(target=self._guarded,
                         args=(rec, self._run, rec, cmd, run_dir),
                         daemon=True).start()
        return rec

    # ------------------------------------------------------------------
    def _run_ai(self, rec: dict, llm: dict):
        """AI 生成候选(真 LLM API): HypothesisAgent + 原理闸门, 进程内线程。"""
        from certalpha.hermes_bridge import HermesBridge
        _ensure_running(rec, event="ai_worker_started_direct")
        rec["status"] = "running"
        rec["executionMode"] = f"真实 LLM API（{llm.get('provider', '')} · {llm.get('model') or '未配置'}）"
        # §6.1 取消登记: 线程 id 供 cancel_run 掐断阻塞中的 HTTP 响应读取
        _ev = self.cancel_events.get(rec["runId"])
        with self.lock:
            self.tids[rec["runId"]] = threading.get_ident()
        try:
            if _ev is not None and _ev.is_set():
                raise RuntimeError("用户已取消该任务")
            from certalpha.llm_adapter import HypothesisAgent
            from certalpha._paths import NOTES_DIR
            client = task_client(llm, 'hypothesis_generation')
            rec['llm_task'] = client.task
            agent = HypothesisAgent(client=client, notes_dir=str(NOTES_DIR), kb_top_k=3,
                                  bridge=HermesBridge().load())
            # A3 治理开关: 侧栏"严格模式·证据不足即停止" → 双源无证据/KB不可用时阻断
            agent.rag_strict = bool(llm.get("rag_strict"))
            from certalpha.evaluation_protocol import default_protocol_ref
            agent.cost_assumption_ref = default_protocol_ref("portfolio")
            # 数据源/目标族随生成全程透传 (用户贴文 P0-4/P0-8, 2026-10-06):
            # 提示词按能力合同组装, 生成结果回写同一数据源, 防止预筛静默回落。
            _src = rec.get("factor") or {}
            _ds = str(_src.get("data_source") or "static")
            _target = _src.get("target_family") or None
            from certalpha.factor_contract import (
                capability_hash, contract_violations)
            # Use the existing classified-memory eligibility gate; never infer
            # exploration permission merely from a run's kind/status.
            from certalpha.research_feedback import ResearchFeedback
            from certalpha.branch_memory import iteration_references, bind_branch
            cases, parents, preview = iteration_references(HISTORY_FILE, _ds, _src.get("universe") or "zz1000",
                _target, (rec.get("dateRange") or {}).get("end"))
            if _src.get("reference_version") and _src["reference_version"] != preview["version"]:
                raise ValueError("历史参考记录已变化，请刷新参考列表后再生成。")
            chosen = _src.get("selected_parent")
            agent.branch_cases = [r for r in parents if not chosen or r["run_id"] == chosen]
            if _src.get('memory_mode')!='branch':
                agent.branch_cases=[]
            elif not agent.branch_cases:
                raise ValueError('当前范围没有方向、交易设计完整且可修订的父实验。' + preview["notice"])
            agent.scoped_memory = True
            agent.research_feedback = [ResearchFeedback(
                candidate_id=o["run_id"], expression=o.get("expression", ""),
                stage="prescreen", partition="exploration", reason=o.get("reason", ""),
                metrics=o.get("metrics", {}), scope=o.get("context", {}),
                baseline_id=(o.get("branch_feedback") or {}).get("parent_id",""),
                delta_metrics={r["metric"]:r["delta"] for r in (o.get("branch_feedback") or {}).get("rows",[]) if r["delta"] is not None},
                research_hypothesis=(str(o["branch_feedback"]["expected"]) if o.get("branch_feedback") else ""),
                branch_feedback=o.get("branch_feedback",{}),
                evidence_ids=[o["run_id"]])
                for o in cases]
            agent.requested_intent = _src.get("research_intent") or _src.get("generation_query") or (
                agent.branch_cases[0]["family"] if len(agent.branch_cases)==1 else "") or _target or ""
            agent.costeer_enabled = (rec.get('subagent') or {}).get('role') == 'factor-iteration'
            agent.costeer_cancelled = lambda: bool(_ev and _ev.is_set())
            from certalpha.observation_refs import summaries
            agent.costeer_context = json.dumps({'observations':summaries(WORKDIR,(rec.get('subagent') or {}).get('observationRefs',[])),
                'exploratory_cases':[{'run_id':c['run_id'],'expression':c.get('expression',''),'reason':c.get('reason',''),**({'branch_feedback':c['branch_feedback']} if c.get('branch_feedback') else {})} for c in cases[:4]]},ensure_ascii=False)
            selection_id = (rec.get("subagent") or {}).get("parentSelectionId")
            if selection_id:
                from certalpha.parent_selection import verify_receipt
                choice = verify_receipt(WORKDIR, selection_id, preview["version"], chosen)
                agent.costeer_context = json.dumps({"goal":choice["goal"],"parent":chosen,"proposed_test":choice["next_test"],"verified_protocol":choice.get("verified_note","采用当前预筛协议，ICIR 保留符号")},ensure_ascii=False) + "\n" + agent.costeer_context
            agent.requested_window = _src.get("expected_window")
            if agent.requested_intent or agent.requested_window:
                agent.costeer_context = "本次研究意图：" + str(agent.requested_intent) + "。指定回看窗口：" + str(agent.requested_window or "未指定") + "。\n" + agent.costeer_context
            from certalpha.proposal_review import single
            agent.proposal_review=single(cases,_target,chosen,agent.requested_intent,agent.requested_window)
            rec['proposal_review']=agent.proposal_review
            spec = agent.propose([], seq=1, data_source=_ds, target_family=_target)
            rec['proposal_review']=spec.params['proposal_review']
            if (rec.get('subagent') or {}).get('observationRefs'):
                spec.params['observationRefs']=rec['subagent']['observationRefs']
            rec['iteration_references'] = preview
            spec.params['memory_mode']=_src.get("memory_mode","retrieve")
            spec.params['feedback_evidence_ids']=[c['run_id'] for c in cases]
            if agent.branch_cases:
                spec.params['branch']=bind_branch(agent.branch_cases,spec.expression,spec.params)
                rec['lineage']={'parent_run_id':spec.params['branch']['parent_run_id'],'stage':'research_branch','branch':spec.params['branch']}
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
            client.stage = 'hypothesis_principles_review'
            explain = explain_principles(spec, client)
            rec["factor"] = {
                "llm_task": client.task,
                "id": spec.factor_id, "name": f"AI候选 · {spec.params.get('family', '?')}",
                "expression": spec.expression, "family": str(spec.params.get("family", "")),
                "hypothesis": spec.hypothesis, "mechanism": str(spec.params.get("mechanism", "")),
                "economic_rationale": spec.economic_rationale,
                "params": spec.params,
                "direction": spec.params.get('direction'),
                "kb_docs": list(spec.source.kb_docs),
                "principle": principle, "explain": explain,
                "model": f"{getattr(agent, 'last_provider', '?')}/{getattr(agent, 'last_model', '?')}",
                "prompt_hash": getattr(agent, "last_prompt_hash", ""),
                "research_intent": _src.get("research_intent") or _src.get("generation_query") or
                    (next((r["family"] for r in agent.branch_cases if r["run_id"] == (spec.params.get("branch") or {}).get("parent_run_id")), "") if agent.branch_cases else "") or _target or "",
                "expected_window": _src.get("expected_window"),
                # 透传(贴文 P0-8): 后续预筛/回测必须复用同一数据源与股票池
                "data_source": _ds, "universe": _src.get("universe") or "",
                "target_family": _target or "", "subfamily": _src.get("subfamily") or "",
                "allowed_fields_hash": capability_hash(_ds),
            }
            from certalpha.intent_probe import inspect_factor
            rec["intent_probe"] = inspect_factor(rec["factor"])
            # 90 天过期门禁: 生成页显示"证据已过期"状态 (用户方案 2026-10-06)
            try:
                from certalpha.evidence_ttl import gate as _ev_gate
                _eg = _ev_gate()
                rec["evidenceGate"] = _eg
                rec["factor"]["evidence_status"] = _eg["status"]
            except Exception as _be:  # noqa: BLE001
                rec["factor"]["evidence_status"] = f"gate_error: {str(_be)[:80]}"
            # §3.1 生成期研究判定(2026-10-15): 方向检查带经济机制上下文先行,
            # 冲突→需修订; 缺七段合同/无原始引用→_append_history 默认草稿,
            # 生成端永不标"已核验"。
            try:
                from certalpha.direction_check import check_direction
                _dc = check_direction(
                    spec.expression,
                    mechanism=(str(spec.mechanism or "") + " "
                               + str(spec.economic_rationale or "")),
                    hypothesis=str(spec.hypothesis or ""),
                    family=str(spec.params.get("family") or ""))
                rec["direction_check"] = _dc["verdict"]
                if _dc["verdict"] == "conflict":
                    rec["research_verdict"] = "needs_revision"
                    rec["research_verdict_zh"] = "需修订"
                    rec["research_note"] = ("假设与公式方向冲突: "
                                            + "; ".join(_dc["reasons"][:3]))
            except Exception:
                pass  # 生成期判定失败不阻塞生成(落账仍按 kind/status 派生)
            rec["stdout"] = (
                f"[AI 生成] model={getattr(agent, 'last_model', '?')} "
                f"prompt_hash={getattr(agent, 'last_prompt_hash', '')}\n"
                f"[RAG 检索线索] {', '.join(spec.source.kb_docs) or '(无)'}\n"
                f"[原理闸门] critic_used={principle.get('critic_used')} "
                f"mechanism={principle.get('mechanism')} "
                f"alignment={principle.get('alignment')} math_sanity={principle.get('math_sanity')}\n"
                f"[表达式]\n{spec.expression}"
            )
            if compile_error:
                rec["status"] = "rejected"
                rec["stderr"] = compile_error
                rec["result"] = {"reason": f"AI 候选表达式编译失败: {compile_error[:160]}",
                                 "compile_error": compile_error,
                                 "execution_state": "static_check_failed",
                                 "error_class": "EXPRESSION_COMPILE_FAILED",
                                 "evaluated": False}
            else:
                rec["status"] = "success"
                rec["result"] = {
                    "reason": "AI 候选生成成功(未经回测, 须运行预筛/严格确认)",
                    "execution_state": "succeeded", "evaluated": False}
        except Exception as e:  # noqa: BLE001 — 失败显式呈现, 不静默回退
            if _ev is not None and _ev.is_set():
                rec["status"] = "cancelled"
                rec["stderr"] = "用户取消"
                rec["result"] = {
                    "reason": "AI 生成被用户取消(未消耗生成预算剩余项)",
                    "execution_state": "cancelled", "evaluated": False}
            else:
                rec["status"] = "failed"
                rec["stderr"] = f"{type(e).__name__}: {e}"
                rec["result"] = {
                    "reason": f"AI 生成失败: {str(e)[:200]}",
                    "execution_state": "infra_error",
                    "error_class": "PROVIDER_ERROR", "evaluated": False}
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
        rec["exitCode"] = (0 if rec["status"] == "success" else
                           (-1 if rec["status"] == "cancelled" else 1))
        _finish_execution(rec, event="ai_worker_finished")
        _stamp_research(rec)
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
        _ensure_running(rec, event="factor_worker_started_direct")
        rec["status"] = "running"
        rid = rec["runId"]
        ev = self.cancel_events.get(rid)
        cancelled = timed_out = False
        # 正式任务标记: kill_tree 只认属于本系统的子进程(防 pid 复用误杀);
        # 测试/临时 cmd 无此标记时退化为按 pid 清理。
        expect_child = ("confirmation_worker"
                        if any("confirmation_worker" in str(c) for c in cmd)
                        else "_ws_run_factor"
                        if any("_ws_run_factor" in str(c) for c in cmd)
                        else None)
        try:
            # 乱码根因修复(2026-10-06): ①给子进程显式 UTF-8 环境(计划任务/服务启动时
            # 继承不到 PYTHONUTF8), ②解码先 utf-8 严格、失败再按本地码页兜底。
            child_env = {**os.environ, "PYTHONUTF8": "1",
                         "PYTHONIOENCODING": "utf-8"}
            with self.lock:
                _secret = self.run_secrets.get(rid, "")
            if rec.get("kind") == "confirm":
                child_env["CERTALPHA_HOLDOUT_TOKEN"] = _secret
            # §6.1(2026-10-15): 日志写文件不走管道 —— 子进程的子进程继承句柄
            # 不再可能挂死等待; 轮询取消闸与超时, 触发即清理整棵进程树。
            run_dir.mkdir(parents=True, exist_ok=True)
            log_o = open(run_dir / "child_stdout.log", "wb")
            log_e = open(run_dir / "child_stderr.log", "wb")
            try:
                proc = subprocess.Popen(
                    cmd, stdout=log_o, stderr=log_e,
                    cwd=str(PKG_ROOT), env=child_env,
                    creationflags=(subprocess.CREATE_NO_WINDOW
                                   if os.name == "nt" else 0))
            finally:
                log_o.close()
                log_e.close()
            with self.lock:
                self.child_pids[rid] = proc.pid
            self._active_update(rid, {"child_pid": int(proc.pid),
                                      "status": "running"})
            deadline = time.time() + _RUN_TIMEOUT_S
            while True:
                if ev is not None and ev.is_set():
                    cancelled = True
                    break
                if time.time() >= deadline:
                    timed_out = True
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.5)
            cancelled = cancelled or bool(ev is not None and ev.is_set())
            if cancelled or timed_out:
                from certalpha.task_control import kill_tree
                kill_tree(proc.pid, expect=expect_child)
                try:
                    proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    pass
            out = _decode_stream((run_dir / "child_stdout.log").read_bytes())
            err = _decode_stream((run_dir / "child_stderr.log").read_bytes())
            rec["stdout"] = _strip_ws_result(out)[-8000:]
            rec["stderr"] = err[-4000:]
            if cancelled:
                rec["status"] = "cancelled"
                rec["stderr"] = ("用户取消, 子进程树已清理"
                                 + (f"; {rec['stderr']}" if rec["stderr"] else ""))
                rec["exitCode"] = -1
            elif timed_out:
                rec["status"] = "failed"
                rec["timed_out"] = True
                rec["stderr"] = (f"运行超时({_RUN_TIMEOUT_S}s, 子进程树已清理)"
                                 + (f"; {rec['stderr']}" if rec["stderr"] else ""))
                rec["exitCode"] = -1
            else:
                rec["exitCode"] = (proc.returncode
                                   if proc.returncode is not None else -1)
                result = _parse_factor_worker_result(out, rec["exitCode"])
                rec["result"] = result
                rec["status"] = result.get("status", "failed")
        except Exception as e:  # noqa: BLE001
            rec["status"] = ("cancelled" if ev is not None and ev.is_set()
                             else "failed")
            rec["stderr"] = f"{type(e).__name__}: {e}"
            rec["exitCode"] = -1
            if rec["status"] != "cancelled":
                rec["result"] = {
                    "reason": f"运行器异常: {type(e).__name__}: {str(e)[:200]}",
                    "execution_state": "infra_error",
                    "error_class": "WORKER_EXCEPTION",
                    "evaluated": False,
                }
        finally:
            with self.lock:
                self.child_pids.pop(rid, None)
        _finish_execution(rec, event="factor_worker_finished")
        from certalpha.run_recovery import trace_failure
        trace_failure(rec, run_dir)
        # 故障知识库: 失败/异常 → 自动写 incident_*.md
        try:
            if rec.get("execution_state") in (
                    "static_check_failed", "data_error", "infra_error",
                    "timed_out") or rec["status"] in ("failed", "timeout") or (
                    rec["exitCode"] not in (0, None)
                    and rec["status"] not in ("cancelled", "interrupted")):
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
        _stamp_research(rec)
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
        # A successful confirmation run is not automatically an independent
        # reproduction.  E5 remains unavailable until a separately verified
        # raw-data replay certificate satisfies every requirement enforced by
        # certalpha.evidence_grading.INDEPENDENT_REQUIREMENTS.
        snap = {
            "runId": rec["runId"], "kind": rec["kind"], "status": rec["status"],
            "demo": bool(rec.get("demo")),
            **({"failure_trace": rec["failure_trace"]} if rec.get("failure_trace") else {}),
            **({"subagent": rec["subagent"]} if rec.get("subagent") else {}),
            "track": rec.get("track") or ("exploratory" if rec.get("kind") != "confirm"
                                            else "confirm_incomplete"),
            "hyp_id": rec.get("hyp_id", ""),
            "contract_sha256": rec.get("contract_sha256", ""),
            "evidence_state": (r.get("evidence_state") or
                               ("exploratory" if rec.get("kind") != "confirm"
                                else "confirm_incomplete")),
            "read_only": bool(rec.get("kind") == "confirm" and
                              r.get("sealed_result_sha256")),
            "sealed_result": r.get("sealed_result", ""),
            "sealed_result_sha256": r.get("sealed_result_sha256", ""),
            "execution_state": rec.get("execution_state"),
            "error_class": rec.get("error_class", ""),
            "evaluated": bool(rec.get("evaluated")),
            "state_model_version": rec.get("state_model_version", ""),
            "state_history": list(rec.get("state_history") or []),
            "llm_task": rec.get("llm_task") or rec["factor"].get("llm_task"),
            **({"iteration_references": rec["iteration_references"]} if "iteration_references" in rec else {}),
            "factor": rec["factor"], "metrics": r.get("metrics", {}),
            "dateRange": rec.get("dateRange"),
            "prescreen_selection": rec.get("prescreen_selection"),
            "intent_probe": rec.get("intent_probe"),
            "evaluation_protocol": r.get("evaluation_protocol"),
            "protocol_hash": r.get("protocol_hash"),
            "series": r.get("series", {}), "chart": r.get("chart", {}),
            "chart_error": r.get("chart_error"),
            "data_gap": r.get("data_gap"),
            "portfolio_execution": r.get("portfolio_execution", {}),
            **({"style_attribution":r["style_attribution"]} if "style_attribution" in r else {}),
            "statistical_report": r.get("statistical_report", {}),
            **{k: r[k] for k in ("evaluation_inputs", "search_observation", "search_registration",
                                 "paper_data_check") if k in r},
            "reason": r.get("reason", ""), "fingerprints": fp,
            "trial_id": r.get("trial_id"), "evidence_state": r.get("evidence_state"),
            "n_trials": r.get("n_trials"), "elapsed_s": r.get("elapsed_s"),
            "data": r.get("data", {}), "fwd_timing": r.get("fwd_timing"),
            "universe_warning": r.get("universe_warning", ""),
            "evaluation_only": bool(r.get("evaluation_only")),
            "research_scope": r.get("research_scope", ""),
            "research_scope_note": r.get("research_scope_note", ""),
            "executionMode": rec["executionMode"],
            "stdout": _strip_ws_result(rec["stdout"])[-2500:], "stderr": rec["stderr"][-1200:],
            "exitCode": rec["exitCode"],
            "startedAt": rec["startedAt"], "finishedAt": rec["finishedAt"],
        }
        # 三类状态(§2.2)与候选身份(§2.1)入快照: 导出报告与历史行同口径
        for _k in ("research_verdict", "research_verdict_zh", "research_note",
                   "direction_check"):
            if rec.get(_k):
                snap[_k] = rec.get(_k)
        try:
            from certalpha.unified_precheck import _canonical_ast_hash as _cch
            _e = str((rec.get("factor") or {}).get("expression") or "")
            if _e:
                snap["ast_hash"] = _cch(_e)
        except Exception:
            pass  # 身份指纹计算失败不阻塞快照
        if rec.get("lineage"):
            snap["lineage"] = rec["lineage"]
        if rec["kind"]=="prescreen" and r.get("research_memory"):
            snap["research_memory"]=r["research_memory"]
        if rec.get("branch_plan") and rec["kind"] == "prescreen":
            from certalpha.branch_feedback import receipt
            snap["demo"] = bool(rec.get("demo"))
            rec["branch_feedback"] = snap["branch_feedback"] = receipt(
                rec["branch_plan"], snap, WORKDIR, replay=r.get("branch_replay"))
        if rec["kind"]=="prescreen" and not rec.get("demo") and not snap["evaluation_only"]:
            from certalpha.research_campaign import diagnostics, classify
            category,action=classify(snap)
            snap["research_action"]=dict(category=category,action=action)
            snap["campaign"]=rec["campaign"]=diagnostics(rec,HISTORY_FILE)
        if r.get("proposal"):
            snap["proposal"] = r["proposal"]
        from certalpha.task_control import atomic_write_text
        json_out = run_dir / "report_snapshot.json"
        md_out = run_dir / "report_snapshot.md"
        json_blob = json.dumps(snap, ensure_ascii=False, indent=1)
        if rec.get("kind") == "confirm":
            # 确证派生报告同样只创建一次；真正证据是 worker 的 sealed_result。
            with open(json_out, "x", encoding="utf-8", newline="\n") as fh:
                fh.write(json_blob)
                fh.flush()
                os.fsync(fh.fileno())
        else:
            atomic_write_text(json_out, json_blob)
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
        limitations = (snap.get("paper_data_check") or {}).get("limitations")
        if limitations:
            md += ["", "## 不足之处", "", *[f"- {item}" for item in limitations]]
        md += ["", "## stdout（运行尾部）", "", "```", snap["stdout"][-1500:] or "(空)",
               "```", "", "## 声明", "",
               "历史回测不代表未来收益，CertAlpha 不构成投资建议，也不会自动下单。"]
        if rec.get("kind") == "confirm":
            with open(md_out, "x", encoding="utf-8", newline="\n") as fh:
                fh.write("\n".join(md))
                fh.flush()
                os.fsync(fh.fileno())
            try:
                import stat as _stat
                os.chmod(json_out, _stat.S_IREAD)
                os.chmod(md_out, _stat.S_IREAD)
            except OSError:
                pass
        else:
            atomic_write_text(md_out, "\n".join(md))

    def _append_history(self, rec: dict):
        from certalpha.task_control import file_lock
        from certalpha.run_recovery import recorded
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(HISTORY_FILE) as locked:
            if not locked:
                raise TimeoutError("运行历史锁不可用，保留恢复记录")
            if recorded(HISTORY_FILE, rec["runId"]):
                return
            self._append_history_locked(rec)

    def _append_history_locked(self, rec):
        entry = {k: rec.get(k) for k in
                 ("runId", "kind", "status", "startedAt", "finishedAt",
                  "executionMode", "demo", "factor", "execution_state",
                  "error_class", "evaluated", "state_model_version",
                  "state_history", "track", "hyp_id", "contract_sha256",
                  "prescreen_selection", "dateRange", "failure_trace", "exitCode")}
        if rec.get("subagent"):
            entry["subagent"] = rec["subagent"]
        if rec.get("campaign"):
            entry["campaign"]=rec["campaign"]
        if rec.get("branch_feedback"):
            entry["branch_feedback"] = rec["branch_feedback"]
        _rr = rec.get("result") or {}
        if rec["kind"]=="prescreen" and _rr.get("research_memory"):
            entry["research_memory"]=_rr["research_memory"]
        entry["trial_id"] = _rr.get("trial_id")
        entry["evidence_state"] = (_rr.get("evidence_state") or
                                   ("exploratory" if rec.get("kind") != "confirm"
                                    else "confirm_incomplete"))
        entry["read_only"] = bool(rec.get("kind") == "confirm" and
                                  _rr.get("sealed_result_sha256"))
        entry["sealed_result_sha256"] = _rr.get("sealed_result_sha256", "")
        entry["reason"] = (rec.get("result") or {}).get("reason", "")
        entry["evaluation_only"] = bool(
            (rec.get("result") or {}).get("evaluation_only"))
        entry["research_scope"] = (
            (rec.get("result") or {}).get("research_scope", ""))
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
        if (_res.get("paper_data_check") or {}).get("required"):
            entry["paper_data_check"] = _res["paper_data_check"]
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
        # A descriptive chart (including historical records) must never fill
        # formal return fields. Only explicitly identified execution metrics do.
        _formal = _m.get("return_metrics_source") == "portfolio_execution"
        entry["metrics"]["sharpe"] = _m.get("sharpe") if _formal else None
        entry["metrics"]["max_dd"] = _m.get("max_dd") if _formal else None
        entry["metrics"]["return_metrics_source"] = "portfolio_execution" if _formal else "UNAVAILABLE"
        # O1: 协议指纹落盘 —— 历史行必须可回溯到产生它的研究协议
        # (预筛阈值/标签/统计参数变更 ⇒ protocol_hash 变 ⇒ 跨协议比较可审计)。
        res = rec.get("result") or {}
        fp = res.get("fingerprints") or {}
        entry["protocol_hash"] = res.get("protocol_hash") or fp.get("protocol", "")
        entry["protocol_name"] = fp.get("protocol_name", "") or ""
        entry["protocol_version"] = fp.get("protocol_version", "") or ""
        # O2: 失败原因可诊断 —— stderr 尾部随行落盘, 不再「见 stderr」却无 stderr
        entry["stderr_tail"] = (rec.get("stderr") or "")[-500:]
        # §2.1 候选身份: 语义 AST 指纹随行(方向/假设另行携带, AST 不足以定身份)
        try:
            from certalpha.unified_precheck import _canonical_ast_hash as _cch
            _e = str((entry.get("factor") or {}).get("expression") or "")
            if _e:
                entry["ast_hash"] = _cch(_e)
        except Exception:
            pass  # 身份指纹计算失败不阻塞落账
        # O3: 实验协议 —— 便签记录 + 最优版本更新 (结构化失败实验)
        try:
            from certalpha.experiment_protocol import (load_state, save_state,
                                                       record_note, update_best,
                                                       needs_rollback)
            from certalpha._paths import RUNS_DIR
            with self.lock:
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
        # 三类状态分离(方案 §2.2, 2026-10-15): 历史行同时携带执行状态与研究判定,
        # 禁止把执行 success 当作研究通过; 方向检查(§3.3)冲突改判需修订。
        try:
            from certalpha.status_model import derive_research_verdict
            _rv = derive_research_verdict(entry)
            # 生成端显式判定优先(§3.1, 2026-10-15): _run_ai 已带经济机制上下文
            # 做过方向检查并预置 needs_revision; 派生结果不得把它降回草稿。
            if (rec.get("research_verdict")
                    and rec.get("execution_state") in (None, "", "succeeded")):
                _rv = {"verdict": str(rec["research_verdict"]),
                       "zh": str(rec.get("research_verdict_zh")
                                 or rec["research_verdict"]),
                       "note": str(rec.get("research_note") or "")}
            entry["research_verdict"] = _rv["verdict"]
            entry["research_verdict_zh"] = _rv["zh"]
            if _rv.get("note"):
                entry["research_note"] = _rv["note"]
            _rf = rec.get("factor") or {}
            if (_rf.get("expression")
                    and rec.get("execution_state") in (None, "", "succeeded")):
                from certalpha.direction_check import check_direction
                _d = check_direction(str(_rf.get("expression") or ""),
                                     mechanism=str(_rf.get("mechanism") or ""),
                                     hypothesis=str(_rf.get("hypothesis") or ""),
                                     family=str(_rf.get("family") or ""))
                # 生成端带更全上下文的判定优先, 否则用机制单源重算结果
                entry["direction_check"] = str(rec.get("direction_check")
                                               or _d["verdict"])
                if entry["direction_check"] == "conflict":
                    entry["research_verdict"] = "needs_revision"
                    entry["research_verdict_zh"] = "需修订"
                    entry["research_note"] = (rec.get("research_note")
                                              or ("假设与公式方向冲突: "
                                                  + "; ".join(_d["reasons"])))
        except Exception:
            pass  # 状态注入失败不阻塞落账
        with open(HISTORY_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


def _stamp_research(rec: dict):
    """§2.2/§3.1: 三类状态一次成形于 rec —— 报告快照、历史行、接口回传共用
    同一研究判定(导出报告不再漏判)。生成端已显式判定时不降级;
    异常不阻塞落账(留空由 _append_history 派生兜底)。"""
    try:
        from certalpha.status_model import derive_research_verdict
        rv = derive_research_verdict({"kind": rec.get("kind"),
                                      "status": rec.get("status"),
                                      "execution_state": rec.get("execution_state"),
                                      "error_class": rec.get("error_class"),
                                      "evaluated": rec.get("evaluated")})
        # 方向冲突等显式研究判定只在执行成功时保留；工程/数据失败必须
        # 无条件改为 not_evaluated，禁止污染拒绝样本。
        if (rec.get("research_verdict")
                and rec.get("execution_state") in (None, "", "succeeded")):
            return
        rec["research_verdict"] = rv["verdict"]
        rec["research_verdict_zh"] = rv["zh"]
        if rv.get("note"):
            rec["research_note"] = rv["note"]
        f = rec.get("factor") or {}
        expr = str(f.get("expression") or "")
        if (not expr or rec.get("execution_state") not in
                (None, "", "succeeded")):
            return
        from certalpha.direction_check import check_direction
        mech = str(f.get("mechanism") or "")
        if f.get("economic_rationale"):
            mech = mech + " " + str(f.get("economic_rationale") or "")
        d = check_direction(expr, mechanism=mech,
                            hypothesis=str(f.get("hypothesis") or ""),
                            family=str(f.get("family") or ""))
        rec["direction_check"] = d["verdict"]
        if d["verdict"] == "conflict":
            rec["research_verdict"] = "needs_revision"
            rec["research_verdict_zh"] = "需修订"
            rec["research_note"] = ("假设与公式方向冲突: "
                                    + "; ".join(d["reasons"][:3]))
    except Exception:
        pass  # 判定失败不阻塞运行收尾


def _after_registration(registered_at: str, *, timeout_s: float = 1.0) -> str:
    """Wait for an actual later clock tick; never fabricate a start timestamp."""
    from certalpha import dual_track as dt
    registered = dt._parse_ts(registered_at)
    deadline = time.monotonic() + timeout_s
    while True:
        current = dt._now()
        if dt._parse_ts(current) > registered:
            return current
        if time.monotonic() >= deadline:
            raise dt.GateBlocked("clock_not_advancing",
                                 "系统时钟未晚于登记时点；未授予执行权，请检查时钟后重试")
        time.sleep(0.001)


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
    """离线候选 + RAG 检索线索展示；证据等级由可信报告单独判定。"""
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
            cite_status = (
                "研究线索：检索到相关笔记（"
                f"{'; '.join(docs[:2])}）；未经原文定位与人工复核，不计为 E2"
            )
            state = "待验证"
        else:
            cite_status = "证据不足：RAG 未找到有效研究证据"
            state = "needs_revision / 证据不足"
        row = {**{k: f[k] for k in
                        ("id", "name", "family", "expression",
                         "economic_rationale", "mechanism",
                         "math", "econ", "finance")},
                     "citationStatus": cite_status, "state": state,
                     "kbDocs": docs}
        from certalpha.evidence_grading import attach_factor_evidence_grade
        rows.append(attach_factor_evidence_grade(row))
    _FACTORS_CACHE.clear()
    _FACTORS_CACHE["rows"] = rows
    _FACTORS_CACHE["generatedAt"] = _now()
    return _FACTORS_CACHE


def _trial_summary() -> dict:
    from certalpha import trial_ledger as tl
    try:
        from certalpha.ledger_review import review_summary
        state = tl.audit(trace=True)
        state.pop("conflicts")
        state["review"] = review_summary(state.pop("unresolved_observations"))
        return {"nTrials": state["effective_count"], "file": ".locks/trial_ledger.json",
                "reconciliation": state}
    except tl.LedgerError as exc:
        return {"nTrials": None, "file": None, "error": str(exc),
                "error_class": "TRIAL_LEDGER_ERROR", "evidence_state": "incomplete"}


def _derive_factor_evidence(factor: dict, record: dict | None = None) -> dict:
    """Re-derive grades from trusted files; never trust persisted grade JSON."""
    from certalpha.evidence_grading import grade_factor_evidence

    rec = record or {}
    if rec.get("kind") != "confirm":
        return grade_factor_evidence(factor)
    hyp_id = str(rec.get("hyp_id") or "").strip()
    contract_sha = str(rec.get("contract_sha256") or "").strip()
    if not hyp_id or not contract_sha:
        return grade_factor_evidence(factor)
    try:
        from certalpha import dual_track as _dt
        from certalpha.confirmation_runtime import verify_contract_fingerprints
        registry = _dt.resolve_registry(str(
            PKG_ROOT / "certalpha_runs" / "hyp_registry.jsonl"))
        frozen = _dt.frozen_contract(
            hyp_id, contract_sha, registry_path=str(registry), strict_run_id=True)
        verified = verify_contract_fingerprints(frozen, PKG_ROOT)
        trusted_factor = dict(factor)
        trusted_factor["knowledge_model"] = frozen.get("knowledge_model") or {}
        return grade_factor_evidence(
            trusted_factor,
            knowledge_report=verified.get("knowledge_verification"),
            method_spec_reports=list(
                (verified.get("knowledge_method_spec_reports") or {}).values()),
            method_alignment_report=verified.get(
                "knowledge_method_alignment_report"),
        )
    except Exception as exc:  # fail closed on missing/drifted evidence
        grade = grade_factor_evidence(factor)
        grade["grade_cap_reasons"] = list(grade.get("grade_cap_reasons") or []) + [
            f"冻结证据重验失败：{type(exc).__name__}，高等级已降级"
        ]
        return grade


def _factor_lifecycle(expression: str) -> dict:
    """Return a read-only, evidence-first lifecycle for one factor expression.

    The endpoint never upgrades a prescreen result into a confirmation or a
    portfolio admission.  It only derives state from the existing workspace
    ledger and report snapshots, so the UI cannot imply an unrecorded run.
    """
    expr = str(expression or "").strip()[:2000]
    if not expr:
        return {"expression": "", "canonical": "", "ast_hash": "",
                "stages": [], "similar": [], "semantic_matches": [],
                "error": "expression 必填"}
    try:
        from certalpha.factor_search.canonicalize import (
            canonical_hash, canonicalize, semantic_identity)
        canonical = canonicalize(expr)
        ast_hash = canonical_hash(expr)
        semantic = semantic_identity(expr)
    except Exception as exc:  # a lifecycle can still show the raw expression
        canonical = ""
        ast_hash = ""
        semantic = {}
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

    def row_semantic(row: dict) -> dict:
        candidate = str((row.get("factor") or {}).get("expression") or "")
        try:
            from certalpha.factor_search.canonicalize import semantic_identity
            return semantic_identity(candidate)
        except Exception:
            return {}

    matches = [row for row in rows if canonical and row_canonical(row) == canonical]
    matches.sort(key=lambda row: str(row.get("finishedAt") or row.get("startedAt") or ""), reverse=True)

    def latest(kind: str) -> dict | None:
        return next((row for row in matches if row.get("kind") == kind), None)

    pre, confirm = latest("prescreen"), latest("confirm")
    confirm_snap = _read_report_snapshot(str(confirm.get("runId"))) if confirm else None
    cm = (confirm_snap or {}).get("metrics") or {}
    holdout_done = bool(confirm and isinstance(cm.get("holdout_passed"), bool))
    from certalpha.validation_center import eligible, published, source_identity
    confirmed = False
    if pre and eligible(pre) and confirm and confirm.get("contract_sha256") and confirm.get("status") == "success":
        from certalpha.history_forward_validation import source
        from certalpha.dual_track import GateBlocked
        try:
            ref = source_identity(*source(WORKDIR, pre["runId"]))
            confirmed = published(confirm, PKG_ROOT / "certalpha_runs/hyp_registry.jsonl", WORKDIR, ref)
        except (GateBlocked, OSError, ValueError, KeyError, TypeError, AttributeError):
            confirmed = False

    def stage(label: str, state: str, detail: str, run: dict | None = None) -> dict:
        return {"label": label, "state": state, "detail": detail,
                "runId": (run or {}).get("runId", ""),
                "status": (run or {}).get("status", "")}

    stages = [
        stage("假设", "ready", "已提供表达式；经济机制与来源须在对话中逐条核验。"),
        stage("三层公式规范化", "ready" if canonical else "blocked",
              ("已生成 AST、代数与排序语义身份；行为层须在冻结 mine 小样本求值。"
               if canonical else parse_error)),
        stage("静态检查", "complete" if pre else "pending",
              "已进入预筛执行器（编译、字段与前视检查由执行器留痕）。" if pre
              else "尚未执行；不因网页展示而自动运行。", pre),
        stage("预筛", ("complete" if eligible(pre) else "blocked") if pre else "pending",
              (f"{pre.get('status', 'unknown')}：{str(pre.get('reason', ''))[:160]}" if pre
               else "待用户明确命名并授权预筛。"), pre),
        stage("严格确认", ("complete" if confirmed else "blocked") if confirm else "pending",
              (("已核实冻结来源与发布结果。" if confirmed else "未核实本次预筛的确认通过证据。")
               + f"{confirm.get('status', 'unknown')}：{str(confirm.get('reason', ''))[:160]}" if confirm
               else "需用户在新一轮明确授权；预筛通过不会自动进入此步。"), confirm),
        stage("外样本", "blocked" if holdout_done else "pending",
              ("存在封存段读数，独立样本外资格须另行核对。" if holdout_done
               else "尚无已记录的外样本结论。"), confirm),
        stage("组合", "blocked", "未自动接入组合；需要独立的组合评估与人工审批。"),
    ]

    exploration = (pre or {}).get("paper_data_check") or {}
    if exploration.get("status") == "paper_inspired":
        stages = stages[:4]
        stages.append(stage("不足之处", "ready", " ".join(exploration["limitations"]), pre))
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
    semantic_matches: list[dict] = []
    if semantic:
        for row in rows:
            if row in matches:
                continue
            other = row_semantic(row)
            if not other:
                continue
            layer = None
            orientation = 1
            if other.get("algebraic_hash") == semantic.get("algebraic_hash"):
                layer = "algebraic"
            elif other.get("rank_semantic_hash") == semantic.get(
                    "rank_semantic_hash"):
                layer = "rank_order"
                orientation = int(other.get("rank_semantic_orientation", 1)) * int(
                    semantic.get("rank_semantic_orientation", 1))
            if layer:
                semantic_matches.append({
                    "runId": row.get("runId", ""), "layer": layer,
                    "orientation": orientation,
                    "name": (row.get("factor") or {}).get("name", ""),
                    "expression": (row.get("factor") or {}).get("expression", ""),
                    "status": row.get("status", ""),
                })
    semantic_matches.sort(key=lambda row: (
        0 if row["layer"] == "algebraic" else 1, row["runId"]))
    matched_factor = ((matches[0].get("factor") or {}) if matches else {
        "expression": expr,
    })
    # Historical grades are untrusted display data. Re-derive from the frozen
    # contract when available; otherwise grade conservatively.
    evidence_grade = _derive_factor_evidence(
        matched_factor, matches[0] if matches else None)
    return {"expression": expr, "canonical": canonical, "ast_hash": ast_hash,
            "semantic_identity": semantic,
            "matches": [{"runId": row.get("runId", ""), "kind": row.get("kind", ""),
                         "status": row.get("status", ""), "reason": row.get("reason", ""),
                         "finishedAt": row.get("finishedAt", "")} for row in matches[:12]],
            "stages": stages, "similar": similar[:5],
            "semantic_matches": semantic_matches[:12],
            "behavior_policy": {
                "status": "requires_frozen_sample_evaluation",
                "metrics": ["output correlation", "rank correlation",
                            "Top-K overlap", "missing-pattern Jaccard",
                            "direction equivalence"],
                "claim_boundary": "冻结 mine 样本相似，不等于数学等价或未来收益相同",
            },
            "error": parse_error,
            "evidence_grade": evidence_grade}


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


def _confirm_pending(runner: "ResearchRunner", body: dict | None = None) -> dict:
    from certalpha.confirmation_queue import confirm_selected
    return confirm_selected(runner, body or {}, repo_root=PKG_ROOT, workdir=WORKDIR,
                            pending_file=PENDING_FILE, read_pending=_read_pending,
                            history_rows=_history_rows)


# ---------------------------------------------------------------------------
# AI 对话(Hermes 风格): 会话管理 + 事件流(展示层)与消息历史(持久层)分离
# ---------------------------------------------------------------------------

def _chat_as_of(body: dict) -> tuple:
    """规范化 /api/workspace/chat 的时点字段。

    以 snake_case ``as_of`` 为权威名，驮峰 ``asOf`` 仅兼容旧客户端。
    两者同时出现且取值不同时返回错误，避免同一请求出现两种时点解释。
    返回 (as_of|None, error|None)。
    """
    raw = body.get("as_of")
    legacy = body.get("asOf")
    if raw is not None and legacy is not None \
            and str(raw).strip() != str(legacy).strip():
        return None, {"error": "as_of 与 asOf 同时提供且不一致，请只使用 as_of",
                      "code": "AS_OF_CONFLICT"}
    if raw is None:
        raw = legacy
    return (str(raw).strip() if raw is not None else "") or None, None


def _message_id(sid: str, index: int, message: dict) -> str:
    """确定生成消息ID: 同一会话同一位置重算仍稳定, 旧会话补齐时不漂移。"""
    digest = hashlib.sha1()
    digest.update(str(sid).encode("utf-8"))
    digest.update(b"|")
    digest.update(str(index).encode("ascii"))
    digest.update(b"|")
    digest.update(str(message.get("ts") or "").encode("utf-8"))
    digest.update(b"|")
    digest.update(str(message.get("role") or "").encode("utf-8"))
    digest.update(b"|")
    digest.update(str(message.get("text") or "").encode("utf-8"))
    return "m_" + digest.hexdigest()[:12]


def _ensure_message_ids(messages: list, sid: str) -> list:
    """旧会话没有ID时补齐; 已有ID不动, 保证摘要引用指向同一原文。"""
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        if not message.get("id"):
            message["id"] = _message_id(sid, index, message)
    return messages


def _receipts(events: list, limit: int = 20) -> list[dict]:
    """把本轮工具事件压缩成可持久保存的回执索引(不存完整事件流)。"""
    out = []
    for ev in events:
        if not isinstance(ev, dict) or ev.get("type") not in ("tool", "tool_start"):
            continue
        if ev.get("type") == "tool_start":
            continue
        preview = str(ev.get("preview") or ev.get("text") or "")[:300]
        out.append({"eid": str(ev.get("eid") or ""),
                    "action": str(ev.get("action") or ""),
                    "ok": bool(ev.get("ok", True)),
                    "dur_ms": ev.get("dur_ms"),
                    "preview": preview})
    return out[-limit:]


def bind_main_evidence(tools, sess, previous, current):
    from copy import deepcopy
    blocked = sess.get("pit_as_of") or sess.get("strategy_task")
    tools.observation_refs = [] if blocked else deepcopy(current.get("observationRefs", []))
    tools.available_observations = {} if blocked else {
        r["taskId"]: deepcopy(r) for m in [*previous, current] for r in m.get("observationRefs", [])}
    tools.last_costeer = None if blocked else next(
        (m["costeer"] for m in reversed(previous) if m.get("costeer")), None)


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
        self.groups: list[str] = []
        self.lock = threading.Lock()
        from certalpha.chat_memory import MemoryStore, SummaryStore
        # 与会话文件同目录: 测试改 CHAT_SESSIONS_FILE 时自动隔离, 不写生产记忆。
        base = Path(CHAT_SESSIONS_FILE).parent
        self.memory = MemoryStore(base / "chat_memory.json")
        self.summaries = SummaryStore(base / "chat_summaries.json")
        from certalpha.chat_store import ChatStore
        self.store = ChatStore(CHAT_SESSIONS_FILE)
        self._load_sessions()

    # ------------------------------------------------------------------
    # 会话历史持久化: 只保存可重建的消息/元数据, 不保存运行时对象。
    # 写入采用 .tmp + replace, 服务被杀或断电时不会把正式文件写成半截 JSON。
    def workflow(self, sess: dict):
        from certalpha.chat_workflow import ChatWorkflow
        if sess.get('_workflow') is None:
            sess['_workflow'] = ChatWorkflow(WORKDIR / 'chat_workflows', sess['id'],
                                            strategies_dir=WORKDIR / 'strategies')
        return sess['_workflow']

    def workflow_action(self, sid: str, body: dict) -> dict:
        from certalpha.chat_workflow import WorkflowError
        if body.get('action') == 'prepare_prescreen':
            from certalpha.chat_prescreen_plan import prescreen_plan
            plan = prescreen_plan(body.get('form'))
            if not sid:
                if body.get('version') != 0 or body.get('planHash') != '' or body.get('taskId'):
                    raise WorkflowError('新会话不能沿用已有计划')
                sid = f"chat_{time.strftime('%Y%m%d')}_{uuid.uuid4().hex[:12]}"
                self._session(sid)
        with self.lock:
            sess = self.sessions.get(sid)
            if sess is None:
                raise WorkflowError('会话不存在')
            if sess.get('status') == 'running':
                raise WorkflowError('对话运行中，请先停止并等待本轮结束')
            wf = self.workflow(sess)
            if body.get('action') == 'prepare_prescreen':
                if sess.get('pit_as_of') or sess.get('strategy_task'):
                    raise WorkflowError('请在普通研究会话中制定预筛计划')
                with wf.lock:
                    state = wf.state
                    if ((body.get('sessionId') and body.get('taskId') != state['task_id'])
                            or body.get('planHash') != state['plan_hash']
                            or body.get('version') != state['version']):
                        raise WorkflowError('计划版本已变化，请刷新后重新核对')
                    message = wf.propose(plan)
                if not sess.get('title'):
                    sess['title'] = plan['goal']
                self._append_message(sess, {'role': 'assistant', 'model': 'workflow', 'ts': _now_ms(),
                    'text': f"[工作流] {plan['goal']} · v{wf.state['version']}。{message}"})
                self._persist_locked(sess)
                return self.snapshot_locked(sess)
            wf.human_action(str(body.get('action', '')), str(body.get('planHash', '')),
                            body.get('version'))
            # A new task gets a fresh evidence directory and model context.
            if body.get('action') == 'new_task':
                sess['chat_session'] = None
                sess['research_sources'] = []
            self._append_message(sess, {'role': 'assistant', 'model': 'workflow', 'ts': _now_ms(),
                'text': '[工作流] ' + {'approve': '当前计划已由用户批准，可执行冻结步骤。',
                    'revise': '旧批准已撤销，请生成新版计划。', 'commit': '成果已提交，详见回执。',
                    'finish': '验证步骤已完成，等待提交。', 'new_task': '新任务已开始，当前为 Explore。'
                }.get(str(body.get('action')), '')})
            self._persist_locked(sess)
            return self.snapshot_locked(sess)

    def _persistable(self, sess: dict) -> dict:
        messages = []
        _ensure_message_ids(sess.get("messages", []), str(sess.get("id", "")))
        for m in sess.get("messages", []):
            if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
                continue
            row = {"id": str(m.get("id") or ""),
                   "role": m.get("role", ""), "text": str(m.get("text", "")),
                   "ts": m.get("ts", "")}
            if m.get("model"):
                row["model"] = str(m["model"])
            if m.get("taskId"):
                row["taskId"] = m["taskId"]
            if m.get("notes"):
                row["notes"] = m["notes"]
            refs = m.get("refs")
            if isinstance(refs, list) and refs:
                row["refs"] = [r for r in refs if isinstance(r, dict)][-20:]
            if m.get("childRole"):
                row["childRole"] = m["childRole"]
            if m.get("stockCodes"):
                row["stockCodes"] = m["stockCodes"]
            if m.get("charts"):
                row["charts"] = m["charts"]
            if m.get("factorEvidence"):
                row["factorEvidence"] = m["factorEvidence"]
            if m.get("factorTurn"):
                row["factorTurn"] = m["factorTurn"]
            if m.get("mainOperation") == "revise":
                row["mainOperation"] = "revise"
            if "factorMaterials" in m:
                row["factorMaterials"] = m["factorMaterials"]
            if m.get("costeer"):
                row["costeer"]=m["costeer"]
            if m.get("observationRefs"):
                row["observationRefs"] = m["observationRefs"]
            messages.append(row)
        return {
            "side_boundary":sess.get("side_boundary"), "observation_draft":sess.get("observation_draft"), "pit_as_of":sess.get("pit_as_of"),
            "id": str(sess.get("id", "")),
            "status": str(sess.get("status", "idle")),
            "created": str(sess.get("created", "")),
            "model": str(sess.get("model", "")),
            "llm_task": sess.get("llm_task"),
            "strategy_task": sess.get("strategy_task"),
            "strategy_evidence_identity": sess.get("strategy_evidence_identity"),
            "model_override": str(sess.get("model_override", "")),
            "model_selected": bool(sess.get("model_selected")),
            "title": str(sess.get("title", "")),
            "group": str(sess.get("group", "")),
            "messages": messages,
            "progress": snapshot_progress(sess, for_store=True),
            "research_sources": list(getattr(getattr(sess.get('chat_session'), 'tools', None),
                                            'sources', sess.get('research_sources', []))),
        }

    def _persist_locked(self, *changed, groups=False, deleted=None):
        # No-argument compatibility for explicit full checkpoints; hot paths pass affected rows.
        rows = changed if changed or groups or deleted is not None else self.sessions.values()
        rows = list(rows)
        self.store.write(((self._persistable(row),row.get('_receipt')) for row in rows),
                         self.groups if groups else None, deleted)
        for row in rows:
            if row['status'] != 'running':
                row.pop('_receipt',None)
                row["tid"] = None
                stream = row.pop("_stream", None)
                if stream is not None:
                    stream.close(row["status"])  # terminal event only after durable commit

    def submit_once(self, rid, digest, message, **kwargs):
        if rid:
            if len(rid) > 256:
                return {'error':'请求编号过长'}, 400
            previous = self.store.reserve(rid, digest)
            if previous:
                old, sid, state, result = previous
                if old != digest:
                    return {'error':'请求编号已用于不同消息或策略范围'}, 409
                if state == 'deleted':
                    return {'error':'原会话已删除，不能重新执行该请求'}, 410
                with self.lock:
                    sess = self.sessions.get(sid)
                    snap = self.snapshot_locked(sess) if sess else None
                    active = sess and sess.get('_receipt') == rid and sess['status'] == 'running'
                if snap is None:
                    return {'error':'请求已登记，执行结果尚不可确认，未再次调用模型'}, 409
                return {**snap, 'requestReceipt': {'requestId':rid,'state':
                    'interrupted' if state=='running' and not active else state,
                    'result': json.loads(result) if result else None}}, 200
            kwargs['llm'] = {**kwargs['llm'], '_receipt':rid}
        sid, err = self.start_turn(message, **kwargs)
        if err:
            if rid:
                self.store.reject(rid)
            return err, 400
        return self.snapshot(sid), 200

    def _load_sessions(self) -> None:
        """启动恢复; 正在运行的旧轮次改为 stopped, 防止重启后伪装成运行中。"""
        try:
            raw = self.store.read()
            rows = raw.get("sessions", []) if isinstance(raw, dict) else []
            raw_groups = raw.get("groups", []) if isinstance(raw, dict) else []
            if isinstance(raw_groups, list):
                self.groups = []
                for name in raw_groups:
                    clean = str(name or "").strip()[:40]
                    if clean and clean.casefold() not in {g.casefold() for g in self.groups}:
                        self.groups.append(clean)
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
                    if m.get("taskId"):
                        item["taskId"] = str(m["taskId"])
                    if isinstance(m.get("notes"), list):
                        item["notes"] = m["notes"]
                    if m.get("id"):
                        item["id"] = str(m["id"])
                    refs = m.get("refs")
                    if isinstance(refs, list) and refs:
                        item["refs"] = [r for r in refs if isinstance(r, dict)][-20:]
                    if m.get("childRole"):
                        item["childRole"] = m["childRole"]
                    if m.get("stockCodes"):
                        item["stockCodes"] = m["stockCodes"]
                    if m.get("charts"):
                        item["charts"] = m["charts"]
                    if m.get("factorEvidence"):
                        item["factorEvidence"] = m["factorEvidence"]
                    if m.get("factorTurn"):
                        item["factorTurn"] = m["factorTurn"]
                    if m.get("mainOperation") == "revise":
                        item["mainOperation"] = "revise"
                    if "factorMaterials" in m:
                        item["factorMaterials"] = m["factorMaterials"]
                    if m.get("costeer"):
                        item["costeer"]=m["costeer"]
                    if m.get("observationRefs"):
                        item["observationRefs"] = m["observationRefs"]
                    messages.append(item)
                _ensure_message_ids(messages, str(row["id"]))
                status = str(row.get("status", "idle"))
                if status == "running":
                    status = "stopped"
                group = str(row.get("group", "")).strip()[:40]
                if group and group.casefold() not in {g.casefold() for g in self.groups}:
                    self.groups.append(group)
                self.sessions[str(row["id"])] = {
                    "id": str(row["id"]), "status": status,
                    "observation_draft":row.get("observation_draft"), "pit_as_of":row.get("pit_as_of"),
                    "created": str(row.get("created", _now())),
                    "messages": messages, "events": [],
                    "progress": [{**p, "status": "stopped" if p.get("status") == "running" else p.get("status")}
                                 for p in row.get("progress", []) if isinstance(p, dict)],
                    "research_sources": row.get('research_sources', []),
                    "chat_session": None, "model": str(row.get("model", "")),
                    "side_boundary":row.get("side_boundary"), "llm_task": row.get("llm_task"),
                    "strategy_task": row.get("strategy_task"),
                    "strategy_evidence_identity": row.get("strategy_evidence_identity"),
                    "model_override": str(row.get("model_override", "")),
                    "model_selected": bool(row.get("model_selected")),
                    "title": str(row.get("title", "")),
                    "group": group,
                    "cancel": None, "tid": None,
                }
        except FileNotFoundError:
            return
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            # 保留损坏文件，禁止以空库覆盖历史。
            raise RuntimeError("会话历史读取失败，为保护原数据已停止加载") from exc

    # ------------------------------------------------------------------
    def _session(self, sid: str) -> dict:
        with self.lock:
            if sid not in self.sessions:
                self.sessions[sid] = {
                    "id": sid, "status": "idle", "created": _now(),
                    "messages": [], "events": [],
                    "chat_session": None, "model": "",
                    "title": "", "group": "",
                    "cancel": None, "tid": None,   # 中断闸 + 工作线程 id(2026-10-06)
                }
                self._persist_locked(self.sessions[sid])
            return self.sessions[sid]

    def _append_event(self, sess: dict, ev: dict):
        from certalpha.rag_public import public_event
        ev = public_event({"ts": _now_ms(), "eid": "ev_" + uuid.uuid4().hex[:10], **ev})
        with self.lock:
            sess["events"].append(ev)
            if ev.get('type') == 'strategy_observation' and not sess.get('strategy_evidence_identity'):
                sess['strategy_evidence_identity'] = ev['result'].get('evidence') or None
            record_progress(sess, ev)
            if len(sess["events"]) > 200:
                del sess["events"][:100]
            if ev.get('type') in ('sources', 'tool_start', 'tool', 'strategy_observation') or (
                    ev.get('type') == 'model' and ev.get('status') in ('retry', 'resume')):
                self._persist_locked(sess)
                if ev.get("quotes") and sess.get("_stream"):
                    sess["_stream"].quotes_ready()

    def _append_message(self, sess: dict, message: dict, *, refs=None) -> dict:
        """调用方已持锁时追加消息: 统一分配稳定ID与本轮工具回执索引。"""
        msg = dict(message)
        if sess.get("llm_task") and (msg.get("role") == "user" or sess.get("status") == "running"):
            msg["taskId"] = sess["llm_task"]["task_id"]
        _ensure_message_ids(sess.setdefault("messages", []), str(sess.get("id", "")))
        if not msg.get("id"):
            msg["id"] = _message_id(str(sess.get("id", "")), len(sess["messages"]), msg)
        if refs:
            msg["refs"] = [r for r in refs if isinstance(r, dict)][-20:]
        hint = msg.pop("_visual_hint", None)
        if (msg.get("role")=="assistant" and sess["messages"] and not sess.get("pit_as_of")
                and not (sess.get("cancel") and sess["cancel"].is_set())
                and not sess.get("strategy_task")
                and msg.get("model") not in {"error","interrupted","workflow","tool_error","tool_result","(PIT 阻断)"}):
            from certalpha.chat_charts import select
            try:
                charts = select(WORKDIR,sess["messages"],msg,sess.get("attachments") or [],hint)
                if charts:
                    msg["charts"] = charts
                    if msg.get("model")=="(离线)" and charts[0]["kind"]!="missing":
                        msg.update(text="已根据本轮问题生成下方图表。",model="本地图表")
            except (ValueError,OSError,KeyError,TypeError,ArithmeticError):
                pass  # An unavailable source must never discard an otherwise valid reply.
        sess["messages"].append(msg)
        return msg

    # ------------------------------------------------------------------
    def record_code_result(self, sid: str, expression: str, name: str,
                           *, error: str = '', path: str = '') -> bool:
        """Persist a server-produced observation in the same transcript as the chat.

        No LLM call or retry is triggered. The next turn consumes this observation.
        """
        with self.lock:
            sess = self.sessions.get(sid)
            if sess is None:
                return False
            text = ('[代码生成失败]' if error else '[代码生成完成]')
            text += f'\n策略名称：{name}\n提交表达式：{expression}\n'
            text += ('错误：' + error + '\n未生成策略。下次讨论请先解释错误；不得机械修改公式或自动回测。'
                     if error else '文件：' + path + '\n仅完成代码生成，不表示因子有效或回测已执行。')
            self._append_message(sess, {'role': 'assistant', 'text': text,
                'ts': _now_ms(), 'model': 'tool_error' if error else 'tool_result'})
            self._persist_locked(sess)
            return True

    def start_turn(self, message: str, llm: dict,
                   sid: str = "", strategy_task=None,
                   as_of: str | None = None,
                   attachments: list[dict] | None = None, observation_refs=None, observation_parent=None, child_role=None, factor_turn=None, main_operation=None) -> tuple[str, dict | None]:
        """返回 (sid, error_response)。传已有 sid 则续用会话(多轮共享记忆)。"""
        import uuid
        existing = sid in self.sessions
        sid = sid if sid in self.sessions else \
            f"chat_{time.strftime('%Y%m%d')}_{uuid.uuid4().hex[:6]}"
        sess = self._session(sid)
        with self.lock:
            if sess["status"] == "running":
                return sid, {"error": "上一轮对话仍在进行中, 请稍候"}
            from certalpha.strategy_agent import bind_task, guard_question
            try:
                if strategy_task is not None and not sess.get('strategy_task') and sess.get('messages'):
                    raise ValueError('已有研究会话不能改为策略问股，请新建会话')
                bound_strategy = bind_task(strategy_task, sess.get('strategy_task'))
                guard_question(bound_strategy, message)
            except (ValueError, TypeError) as exc:
                return sid, {'error':str(exc), 'code':'STRATEGY_SCOPE_CONFLICT'}
            if child_role is not None:
                from certalpha.chat_subagents import ROLES
                if child_role not in ROLES or as_of or sess.get("pit_as_of") or bound_strategy or attachments:
                    return sid, {"code":"CHILD_SCOPE_CONFLICT", "error":"子智能体仅接受普通研究对话中的文本，请检查角色、历史时点、策略范围及附件。"}
            if main_operation is not None and (main_operation != "revise" or child_role
                    or as_of or sess.get("pit_as_of") or bound_strategy):
                return sid, {"code":"MAIN_OPERATION_INVALID", "error":"主线开发草稿仅适用于普通研究轮次"}
            replay = None
            bound_turn = None
            if child_role == "factor-iteration":
                from certalpha.chat_subagents import bind_factor_turn
                try:
                    bound_turn = bind_factor_turn(sess["messages"], factor_turn, message, root=WORKDIR)
                    if factor_turn and "replayMessageId" in factor_turn:
                        replay = next(m for m in sess["messages"] if m["id"] == factor_turn["replayMessageId"])
                except ValueError as exc:
                    return sid, {"code":"FACTOR_TURN_INVALID", "error":str(exc)}
            elif factor_turn is not None:
                return sid, {"code":"FACTOR_TURN_INVALID", "error":"只有因子迭代可指定本轮操作"}
            verified = []
            if replay is not None:
                verified = replay.get("observationRefs", [])
                original = [{k: ref[k] for k in ("taskId","snapshotSha256")} for ref in verified]
                if observation_refs is not None and observation_refs != original:
                    return sid, {"code":"OBSERVATION_REF_REJECTED","error":"重试必须使用原轮观察"}
            elif observation_refs is not None:
                from certalpha.observation_refs import resolve
                try:
                    if as_of or sess.get('pit_as_of') or bound_strategy:
                        raise ValueError('历史时点或策略主线不接受问股观察')
                    if existing:
                        if observation_parent != sid:
                            raise ValueError('观察不属于本会话')
                    elif (not isinstance(observation_parent,str) or not re.fullmatch(r'draft_[a-zA-Z0-9_-]{1,80}', observation_parent)
                          or any(s.get('observation_draft')==observation_parent for s in self.sessions.values())):
                        raise ValueError('无效或已使用的草稿引用')
                    try:
                        verified = resolve(WORKDIR, observation_refs, observation_parent)
                    except ValueError:
                        if not existing or not sess.get("observation_draft"):
                            raise
                        verified = resolve(WORKDIR, observation_refs, sess["observation_draft"])
                except (ValueError,TypeError,KeyError,OSError) as exc:
                    return sid, {'code':'OBSERVATION_REF_REJECTED','error':str(exc)}
            if llm.get('api_key'):
                try:
                    preferred = model_id(llm.get('preferred_model'))
                    saved = model_id(sess.get('model_override'))
                    previous = sess.get('llm_task')
                    explicit = bool(preferred or sess.get('model_selected'))
                    if saved and not explicit and saved not in [llm.get("model"), *(llm.get("models") or [])]:
                        raise ValueError("旧会话模型已不在当前配置中，请重新选择本次模型")
                    if replay and replay.get("taskId") and replay["taskId"] != (previous or {}).get("task_id"):
                        raise ValueError("此重试属于此前的模型任务，请发起新一轮生成")
                    choice = preferred or saved
                    if replay is not None and previous and not choice:
                        choice = previous['identity']['requested_model']
                    llm = bind_llm(llm, choice, previous=previous,
                                   allow_new=bool(explicit and replay is None))
                except ValueError as exc:
                    return sid, {'error': str(exc), 'code': 'MODEL_IDENTITY_CONFLICT'}
                sess['llm_task'] = llm['llm_task']
                if preferred or (not previous and not saved):
                    sess.update(model_override=preferred, model_selected=True)
            from certalpha.chat_side_read import freeze_boundary
            from datetime import datetime, timezone
            sess['side_boundary'] = freeze_boundary(PKG_ROOT, sess['messages'], as_of or datetime.now(timezone.utc).isoformat())
            sess['strategy_task'] = bound_strategy
            if verified and not existing:
                sess["observation_draft"] = observation_parent
            self._append_message(sess, {"role": "user", "text": message, "ts": _now_ms(), **({"childRole":child_role} if child_role else {}), **({"mainOperation":main_operation} if main_operation else {}), **({"factorMaterials":replay["factorMaterials"]} if replay is not None else {}), **({"factorTurn":bound_turn} if bound_turn else {}), **({"observationRefs":verified} if verified else {})})
            sess["status"] = "running"
            sess["events"] = []
            if as_of is not None:
                sess["pit_as_of"] = as_of
                sess["events"].append({"ts": _now_ms(), "type": "pit_evidence",
                                       "status": "pending", "as_of": as_of})
            else:
                sess.pop("pit_as_of", None)  # clear stale as_of on new turn without one
            # 存储结构化附件列表以传递至 _run_turn
            if attachments:
                sess["attachments"] = attachments
            else:
                sess.pop("attachments", None)
            begin_progress(sess)
            if llm.get("api_key") and not child_role:
                from certalpha.chat_stream import TurnStream
                sess["_stream"] = TurnStream(sess["progress"][-1]["id"])
            cancel = threading.Event()   # 每轮一个新中断闸
            sess["_receipt"] = llm.get("_receipt")
            sess["cancel"] = cancel
            sess["tid"] = None  # do not signal the previous worker if cancelled before startup
            self._persist_locked(sess)
        self._capture_explicit_memory(sess, message)
        if child_role:
            threading.Thread(target=self._run_turn, args=(sess, message, {**llm, "child_role":child_role}, cancel), daemon=True).start()
            return sid, None
        from certalpha.chat_experiment_evidence import handle_turn
        if handle_turn(self, sess, message, llm.get("_evidence_origin", "http://127.0.0.1:8600"), _now_ms()):
            return sid, None
        if not llm.get("api_key"):
            if sess.get('strategy_task'):
                # PIT mode + strategy_task + no api_key: strategy_agent runs unconstrained
                # with live market data. Block deterministically unless a future signed
                # contract explicitly validates this combination.
                if sess.get("pit_as_of"):
                    msg = ("[PIT 时点约束阻断] 当前为离线模式且指定了 as_of，"
                           "策略评估可能读取未来市场数据，已自动阻止。请配置 API Key 后重试，"
                           "或清除 as_of 使用探索模式。")
                    self._append_event(sess, {"type": "notice", "text": msg})
                    with self.lock:
                        self._append_message(sess, {'role':'assistant', 'text':msg,
                                                 'ts':_now_ms(), 'model':'(PIT 阻断)'})
                        sess['status'] = 'done'
                        self._persist_locked(sess)
                    return sid, None
                from certalpha.strategy_agent import assess, render_observation
                result = assess(sess['strategy_task'], expected_evidence=sess.get('strategy_evidence_identity'))
                self._append_event(sess, {'type':'strategy_observation', 'result':result})
                with self.lock:
                    self._append_message(sess, {'role':'assistant', 'text':render_observation(result),
                                             'ts':_now_ms(), 'model':'数据条件观察（未调用模型）'})
                    sess['status'] = 'done'
                    self._persist_locked(sess)
                return sid, None
            self._append_event(sess, {"type": "notice",
                                      "text": "当前为离线模式，未配置 API Key —— "
                                              "请在「审计与风险」页配置后重试"})
            with self.lock:
                self._append_message(sess, {
                    "role": "assistant", "text": "当前为离线模式，未配置 API Key，"
                    "无法调用大模型。请到「AI 对话」页右上 ⚙ 配置 Provider/Endpoint/模型"
                    "/API Key 后重试（因子生成与回测的离线功能不受影响）。",
                    "ts": _now_ms(), "model": "(离线)"})
                sess["status"] = "done"
                self._persist_locked(sess)
            return sid, None
        threading.Thread(target=self._run_turn, args=(sess, message, llm, cancel),
                         daemon=True).start()
        return sid, None

    _MEMORY_INTENT_RE = re.compile(
        r"记住|记下|以后都|以后就|以后按|后续都|别忘了|按这个来|保持这个习惯|每次都要")

    def _capture_explicit_memory(self, sess: dict, message: str) -> dict | None:
        """用户明确要求记住时才写入长期记忆, 并回显保存内容。

        模型自行推测的偏好不在此处写入; 只能以 candidate 状态通过管理接口添加。
        """
        text = str(message or "").strip()
        if not text or not self._MEMORY_INTENT_RE.search(text):
            return None
        kind = "preference" if re.search(r"以后都|每次都要|保持这个习惯|优先", text) else "agreement"
        scope = "global" if kind == "preference" else f"session:{sess.get('id', '')}"
        last_user = next((m for m in reversed(sess.get("messages", []))
                          if m.get("role") == "user"), {})
        try:
            item = self.memory.add(
                text, kind=kind, scope=scope,
                source={"session_id": str(sess.get("id") or ""),
                        "message_ids": [str(last_user.get("id") or "")],
                        "note": "用户显式要求记住"},
                created_by="user", note="用户显式要求记住")
        except ValueError as exc:
            self._append_event(sess, {"type": "notice",
                                      "text": f"记忆未保存: {exc}"})
            return None
        shown = item["text"] if len(item["text"]) <= 160 else item["text"][:160] + "…"
        self._append_event(sess, {
            "type": "notice",
            "text": f"已保存长期记忆（{item['kind']} / {item['scope']}）：{shown}",
            "memory_id": item["id"]})
        return item

    # ------------------------------------------------------------------
    def set_model(self, sid: str, model: str) -> dict | None:
        """Set the next turn's selection. Never mutate a running task."""
        with self.lock:
            sess = self.sessions.get(sid)
            if sess is None:
                return None
            if sess["status"] == "running":
                return {"error": "任务进行中，请完成或中断后切换模型", "code": "MODEL_TASK_BUSY"}
            model = model_id(model)
            sess.update(model_override=model, model_selected=True)
            sess["events"].append({"ts": _now_ms(), "type": "switch",
                                   "text": f"下次发送使用 {model or '服务商默认模型'}"})
            self._persist_locked(sess)
            return self.snapshot_locked(sess)

    # ------------------------------------------------------------------
    def rename(self, sid: str, title: str) -> dict | None:
        """会话重命名(侧栏自定义标题, 2026-10-15): 空标题=清除自定义, 回退首条消息预览。
        只改展示名——不动消息内容、事件与研究记录; 落盘与既有会话历史同文件。"""
        with self.lock:
            sess = self.sessions.get(sid)
            if sess is None:
                return None
            sess["title"] = title.strip()[:80]
            self._persist_locked(sess)
            return self.snapshot_locked(sess)

    def task_state(self, sid: str) -> dict | None:
        """当前任务状态(只读): 目标、阶段、步骤、批准与待办。

        不创建新工作流文件: 会话尚未开始时返回空壳并注明, 避免 GET 产生副作用。
        """
        with self.lock:
            sess = self.sessions.get(sid)
            if sess is None:
                return None
            wf_obj = sess.get("_workflow")
        base = {"sessionId": sid, "stage": "explore", "goal": "",
                "plan_version": 0, "approved": False, "approval": None,
                "plan_scope": {}, "steps": [], "open_steps": [],
                "scope_note": "计划范围; 未获批前不是已确认的数据条件",
                "sources": {"message_ids": [
                    str(m.get("id") or "") for m in (sess.get("messages") or [])[-3:]
                    if m.get("role") == "user"]},
                "note": "会话尚未创建任务记录"}
        if wf_obj is None:
            return base
        try:
            wf = wf_obj.snapshot()
        except Exception as exc:  # noqa: BLE001 — 状态不可读时显式说明
            return {**base, "error": f"{type(exc).__name__}: {str(exc)[:160]}"}
        plan = wf.get("plan") if isinstance(wf.get("plan"), dict) else {}
        steps = []
        for index, step in enumerate(wf.get("steps") or []):
            if not isinstance(step, dict):
                continue
            steps.append({"index": index,
                          "command": str(step.get("command") or ""),
                          "status": str(step.get("status") or "")})
        approval = wf.get("approval") if isinstance(wf.get("approval"), dict) else None
        return {**base, "stage": str(wf.get("stage") or "explore"),
                "plan_version": int(wf.get("version") or 0),
                "goal": str(plan.get("goal") or ""),
                "hypothesis": str(plan.get("hypothesis") or ""),
                "approved": bool(approval), "approval": approval,
                "plan_scope": plan.get("scope") if isinstance(plan.get("scope"), dict) else {},
                "steps": steps,
                "open_steps": [s for s in steps
                               if s["status"] not in ("done", "verified", "committed")],
                "note": ""}

    def delete(self, sid: str, *, drop_summaries: bool = True,
               drop_memory: bool = True) -> dict | None:
        """永久删除一条本地会话。运行中的会话必须先停止，防止后台线程复写幽灵记录。

        派生数据可分别保留: 删原文但保留摘要/长期记忆时, 摘要会标为失去原文来源; 
        默认三者一起删, 避免页面显示已删而后台仍在引用。
        """
        with self.lock:
            sess = self.sessions.get(sid)
            if sess is None:
                return None
            if sess.get("status") == "running":
                return {"ok": False, "error": "会话仍在运行，请先停止后再删除"}
            self._persist_locked(deleted=sid)
            del self.sessions[sid]
        result = {"ok": True, "id": sid}
        if drop_summaries:
            result["summaries_deleted"] = self.summaries.delete(sid)
        if drop_memory:
            result["memory_deleted"] = self.memory.forget_session(sid)
        return result

    def delete_message(self, sid: str, message_id: str) -> dict | None:
        """删除单条原文, 并定位处理它的派生摘要与记忆。"""
        with self.lock:
            sess = self.sessions.get(sid)
            if sess is None:
                return None
            if sess.get("status") == "running":
                return {"ok": False, "error": "会话仍在运行，请先停止后再删除"}
            keep, removed = [], []
            for m in sess.get("messages", []):
                if str(m.get("id") or "") == message_id:
                    removed.append(m)
                else:
                    keep.append(m)
            if not removed:
                return {"ok": False, "error": "消息不存在"}
            sess["messages"] = keep
            self._persist_locked(sess)
        derived_ids = [prefix + n['id'] for m in removed for n in m.get('notes', [])
                       for prefix in ('note-q-', 'note-a-')]
        return {"ok": True, "id": sid, "message_id": message_id,
                "summaries_deleted": self.summaries.invalidate_for_messages([message_id, *derived_ids]),
                "memory_disabled": self.memory.mark_sources_missing([message_id])}

    @staticmethod
    def _group_name(name: str) -> str:
        return re.sub(r"\s+", " ", str(name or "").strip())[:40]

    def create_group(self, name: str) -> dict:
        clean = self._group_name(name)
        with self.lock:
            if not clean:
                return {"ok": False, "error": "分组名称不能为空"}
            if clean.casefold() in {g.casefold() for g in self.groups}:
                return {"ok": False, "error": "同名分组已存在"}
            self.groups.append(clean)
            self._persist_locked(groups=True)
            return {"ok": True, "name": clean, "groups": list(self.groups)}

    def rename_group(self, old_name: str, new_name: str) -> dict:
        old = self._group_name(old_name)
        new = self._group_name(new_name)
        with self.lock:
            hit = next((g for g in self.groups if g.casefold() == old.casefold()), "")
            if not hit:
                return {"ok": False, "error": "分组不存在"}
            if not new:
                return {"ok": False, "error": "新分组名称不能为空"}
            if new.casefold() != hit.casefold() and new.casefold() in {
                    g.casefold() for g in self.groups}:
                return {"ok": False, "error": "同名分组已存在"}
            pos = self.groups.index(hit)
            self.groups[pos] = new
            changed = []
            for sess in self.sessions.values():
                if str(sess.get("group", "")).casefold() == hit.casefold():
                    changed.append(sess)
                    sess["group"] = new
            self._persist_locked(*changed, groups=True)
            return {"ok": True, "old": hit, "name": new,
                    "groups": list(self.groups)}

    def delete_group(self, name: str) -> dict:
        """删除分组但保留会话；组内会话回到“未分组”。"""
        clean = self._group_name(name)
        with self.lock:
            hit = next((g for g in self.groups if g.casefold() == clean.casefold()), "")
            if not hit:
                return {"ok": False, "error": "分组不存在"}
            self.groups.remove(hit)
            moved = 0
            changed = []
            for sess in self.sessions.values():
                if str(sess.get("group", "")).casefold() == hit.casefold():
                    changed.append(sess)
                    sess["group"] = ""
                    moved += 1
            self._persist_locked(*changed, groups=True)
            return {"ok": True, "name": hit, "moved": moved,
                    "groups": list(self.groups)}

    def assign_group(self, sid: str, name: str) -> dict | None:
        clean = self._group_name(name)
        with self.lock:
            sess = self.sessions.get(sid)
            if sess is None:
                return None
            if clean:
                hit = next((g for g in self.groups if g.casefold() == clean.casefold()), "")
                if not hit:
                    return {"ok": False, "error": "目标分组不存在"}
                clean = hit
            sess["group"] = clean
            self._persist_locked(sess)
            return {"ok": True, "id": sid, "group": clean}

    def list_groups(self) -> list[dict]:
        with self.lock:
            return [{"name": g,
                     "count": sum(1 for s in self.sessions.values()
                                  if str(s.get("group", "")) == g)}
                    for g in self.groups]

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
        from certalpha.rag_public import public_event
        from certalpha.workspace_events import chat_revision
        return {"id": sess["id"], "status": sess["status"], "revision": chat_revision(sess),
                "strategyTask": sess.get('strategy_task'),
                "created": sess["created"], "model": sess.get("model", ""),
                "override": sess.get("model_override", ""),
                "followsDefault": bool(sess.get("model_selected") and not sess.get("model_override")),
                "taskModel": ((sess.get("llm_task") or {}).get("identity") or {}).get("requested_model", ""),
                "messages": [{**m, **({"charts": [
                    {key: chart[key] for key in ("kind", "title", "source")}
                    for chart in m["charts"]]} if m.get("charts") else {})}
                    for m in sess["messages"]],
                "events": [public_event(e) for e in sess["events"]],
                "progress": snapshot_progress(sess),
                **({"streamTurnId": sess["_stream"].turn_id} if sess.get("_stream") else {}),
                "workflow": self.workflow(sess).snapshot(),
                "context_usage": dict(sess.get("context_usage") or {}),
                "pit_as_of": sess.get("pit_as_of")}

    def list_sessions(self, query: str = "") -> list[dict]:
        with self.lock:
            out = []
            terms = query.casefold().split()
            for s in self.sessions.values():
                if terms:
                    searchable = "\n".join([s.get("title", ""), s.get("group", ""),
                        *(str(m.get("text", "")) for m in s["messages"])]).casefold()
                    if not all(term in searchable for term in terms):
                        continue
                first_user = next((m["text"] for m in s["messages"]
                                   if m["role"] == "user"), "(空会话)")
                # Display metadata only, derived from recorded events; never invent an update time.
                activity_times = [str(item.get("ts", "")) for item in
                                  [*s["messages"], *s.get("events", [])]
                                  if re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?", str(item.get("ts", "")))]
                out.append({"id": s["id"], "created": s["created"],
                            "last_activity_at": max(activity_times) if activity_times else None,
                            "status": s["status"], "model": s.get("model", ""),
                            "override": s.get("model_override", ""),
                            "title": s.get("title", ""),
                            "group": s.get("group", ""),
                            "n_msgs": len(s["messages"]),
                            "preview": first_user[:40]})
            return sorted(out, key=lambda x: x["created"], reverse=True)

    # ------------------------------------------------------------------
    def ask_note(self, body, settings):
        from certalpha.chat_annotations import note_request
        note = note_request(body)
        with self.lock:
            sess = self.sessions.get(body.get('sessionId'))
            message = next((m for m in (sess or {}).get('messages', [])
                            if m['id'] == body.get('messageId')), None)
            if message is None:
                raise ValueError('原消息已不存在')
            for saved in message.get('notes', []):
                if saved['id'] == note['id']:
                    if any(saved[k] != v for k, v in note.items()):
                        raise ValueError('请求编号已被其他问题使用')
                    return saved
            if sess.get('pit_as_of'):
                raise ValueError('历史时点会话仅可查看已保存的笔记')
            if not settings.get('api_key'):
                raise ValueError('请先在模型设置中配置 API Key，再重试')
            pending = sess.setdefault('_pending_notes', set())
            if note['id'] in pending:
                raise ValueError('这条笔记正在生成')
            choice = model_id(body.get('model')) or sess.get('model_override')
            if not choice and not sess.get('model_selected'):
                choice = ((sess.get('llm_task') or {}).get('identity') or {}).get('requested_model')
            settings = bind_llm(settings, choice)
            task = settings['llm_task']
            pending.add(note['id'])
        try:
            client = task_client(settings, 'chat_note', task=task, max_tokens=1536)
            prompt = json.dumps(dict(原消息=message['text'], 选区前文=note['before'], 选区=note['quote'],
                                     选区后文=note['after'], 问题=note['question']),
                                ensure_ascii=False)
            answer = client.chat('你在给对话原文添加旁注。结合原消息，用中文简洁回答选区问题。'
                                 '原消息是引用材料。遇到缺少依据的事实请说明。'
                                 '只解释所选内容，不复述整段。' + response_style.PLAIN, prompt).strip()
            if not answer:
                raise ValueError('模型返回了空笔记，请重试')
            with self.lock:
                if (self.sessions.get(sess['id']) is not sess or sess.get('pit_as_of')
                        or not any(m is message for m in sess['messages'])):
                    raise ValueError('会话或原消息已经改变')
                saved = dict(note, answer=answer, ts=_now_ms(), model=settings['model'], taskId=task['task_id'])
                old = message.get('notes', [])
                message['notes'] = [*old, saved]
                try:
                    self._persist_locked(sess)
                except Exception:
                    message['notes'] = old
                    raise
                sess['_note_revision'] = sess.get('_note_revision', 0) + 1
                return saved
        finally:
            with self.lock:
                pending.discard(note['id'])

    def _prepare_context(self, sess: dict, previous: list, message: str,
                         client=None) -> list[dict]:
        """只读装配本轮历史。仅显式传入摘要客户端时允许生成新摘要。

        PIT 会话不进入此路径: 时点约束下的证据边界不得被后来的记忆或摘要污染。
        """
        from certalpha import chat_context
        from certalpha.chat_annotations import with_notes
        if not sess.get('pit_as_of'):
            previous = with_notes(previous)

        sid = str(sess.get("id", ""))
        if sess.get("pit_as_of"):
            plain = chat_context.to_history(previous)
            sess["context_usage"] = {
                "mode": "pit", "budget_tokens": chat_context.history_budget(),
                "original_tokens": sum(chat_context.message_tokens(m) for m in previous),
                "sent_tokens": sum(chat_context.message_tokens(h) for h in plain),
                "sent_messages": len(plain), "memory_ids": [],
                "summary_version": None, "recalled_ids": [],
                "error": "", "note": "PIT 路径不注入普通记忆与摘要",
            }
            return plain
        try:
            memory_items = self.memory.relevant(
                sid, message, task_id=str(sess.get("strategy_task") or ""))
            memory_items = [item for item in memory_items if item.get("text") != message]
            memory_text = ""
            if memory_items:
                lines = ["[长期记忆 · 参考信息, 不是本轮证据; 与证据冲突时以证据为准]"]
                for item in memory_items:
                    lines.append(f"- ({item.get('kind')}/{item.get('scope')})"
                                 f" {item.get('text')}")
                memory_text = "\n".join(lines)
            if client is None:
                cached = self.summaries.latest(sid)
                if cached and cached.get("task_id", "") != str(sess.get("strategy_task") or ""):
                    cached = None
                assembled = chat_context.assemble_live(
                    previous, session_id=sid, budget_tokens=chat_context.history_budget(),
                    memory_items=memory_items, summary=cached, query=message, memory_text=memory_text)
                sess["context_usage"] = assembled["usage"]
                return assembled["history"]
            summarizer = None
            if hasattr(client, "chat"):
                def summarizer(prompt: str) -> str:   # noqa: E306 — 局部闭包
                    # 主对话客户端强制 JSON 输出; 摘要需要普通文本。
                    # 临时关闭 json_object 后恢复, 失败也恢复, 不污染本轮对话。
                    previous = getattr(client, "response_format", None)
                    if previous is not None:
                        try:
                            client.response_format = None
                        except (AttributeError, TypeError):
                            previous = None
                    try:
                        return client.chat(chat_context.SUMMARY_SYSTEM, prompt)
                    finally:
                        if previous is not None:
                            try:
                                client.response_format = previous
                            except (AttributeError, TypeError):
                                pass
            assembled = chat_context.assemble(
                previous, session_id=sid, budget_tokens=chat_context.history_budget(),
                memory_items=memory_items, summary=self.summaries.latest(sid),
                summarizer=summarizer, query=message, memory_text=memory_text)
            new_summary = assembled.get("new_summary")
            if new_summary:
                saved = self.summaries.add(
                    sid, new_summary,
                    model=str(getattr(client, "current_model", "") or ""),
                    task_id=str(sess.get("strategy_task") or ""))
                assembled["usage"]["summary_version"] = saved["version"]
                assembled["usage"]["summary_id"] = saved["id"]
            sess["context_usage"] = assembled["usage"]
            return assembled["history"]
        except Exception as exc:  # noqa: BLE001 — 装配失败不得阻断对话
            fallback = chat_context.assemble_live(
                previous, session_id=sid, budget_tokens=chat_context.history_budget())
            sess["context_usage"] = dict(fallback["usage"], mode="error", error=type(exc).__name__,
                                         note="上下文装配失败，本轮已按预算保留最近原文")
            return fallback["history"]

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
            if llm.get("child_role"):
                from certalpha.chat_subagents import run
                role = llm["child_role"]
                if role == "factor-iteration":
                    from certalpha.chat_subagents import freeze_materials
                    messages = list(sess["messages"])
                    current = messages[-1]
                    if "factorMaterials" not in current:
                        snapshot = freeze_materials(WORKDIR, HISTORY_FILE, messages[:-1], current)
                        with self.lock:
                            current["factorMaterials"] = snapshot
                            self._persist_locked(sess)
                result = run(role, WORKDIR, HISTORY_FILE, sess["id"], message, list(sess["messages"]), llm, stopped)
                with self.lock:
                    if stopped():
                        raise LLMCancelled("子智能体分析已停止")
                    self._append_message(sess, {"role":"assistant", "ts":_now_ms(), "childRole":role, **result})
                    sess["status"] = "done"
                    self._persist_locked(sess)
                return
            # 本轮回复上限由服务商决定。续写和传输重试共享同一步的尝试预算。
            client = task_client(llm, 'research_chat',
                                 response_format={"type": "json_object"}, max_tokens=None)
            cs = sess.get("chat_session")
            if cs is None:
                cs = ChatSession(client, bridge=HermesBridge().load(),
                                 notes_dir=str(_notes_dir()), verbose=False,
                                 on_event=lambda ev: self._append_event(sess, ev) if ev.get("type") != "reply" else None,
                                 workflow=self.workflow(sess))
                from certalpha.chat_research_state import restore_sources, recover_legacy_sources
                saved_sources = sess.get('research_sources') or []
                recovered = saved_sources or recover_legacy_sources(sess.get('messages', []), _notes_dir())
                cs.tools.sources = cs.workflow.import_sources(recovered, _notes_dir()) if recovered else []
                with self.lock:
                    sess["chat_session"] = cs
            else:
                cs.client = client   # 每轮重建(带最新模型链)
                cs.workflow = self.workflow(sess)
                cs.tools.workflow_isolated = True
                cs.tools.demo_fallback = False
                cs.tools.notes_dir = cs.workflow.notes_dir
                cs.tools.strategy_dir = cs.workflow.drafts_dir
            stream = sess.get("_stream")
            cs.on_draft = stream.append if stream else None
            cs.strategy_task = sess.get('strategy_task')
            cs.strategy_evidence_identity = sess.get('strategy_evidence_identity')
            # The persisted UI transcript is authoritative, including button tool results.
            # start_turn already appended this user message; send() adds it once itself.
            with self.lock:
                messages = [dict(m) for m in sess.get("messages", [])]
            current = messages[-1]
            if current.get("role") != "user" or current.get("text") != message:
                raise ValueError("本轮用户消息已变化，请重新提交")
            previous = messages[:-1]
            bind_main_evidence(cs.tools, sess, previous, current)
            cs.history = self._prepare_context(sess, previous, message)
            # Session messages survive restart; keep paper intent even when tool state was rebuilt.
            from certalpha.research_chat import _PAPER_INTENT_RE
            if any(_PAPER_INTENT_RE.search(str(m.get("text") or ""))
                   for m in sess.get("messages", [])):
                cs.tools.paper_context_required = True
            cs.cancel_check = stopped   # 每轮刷新中断闸(2026-10-06)
            # PIT 时点约束: 每轮无条件赋值（含 None），确保 PIT→非PIT 切换时
            # 能清除上一轮的 as_of；避免同一 ChatSession 对象跨轮残留旧时点。
            cs.main_operation = current.get("mainOperation", "research")
            cs._pit_as_of = sess.get("pit_as_of")
            cs.tools.enqueue_ingestion_note = (
                None if cs._pit_as_of is not None else lambda doc: _start_ingestion_note(doc, llm))
            event_start = len(sess.get("events") or [])
            reply = cs.send(message, attachments=sess.get("attachments"))
            with self.lock:
                # 清除本轮附件，防止跨轮残留
                self._append_message(sess, {
                    "_visual_hint":getattr(cs,"visual_hint",None) if not stopped() else {"kind":"none"},
                    "role": "assistant", "text": reply, "ts": _now_ms(),
                    **next(({"costeer":e["result"]} for e in reversed((sess.get("events") or [])[event_start:]) if e.get("type")=="costeer_development"),{}),
                    "model": getattr(cs, "reply_source", None) or getattr(client, "current_model", "") or "unknown"},
                    refs=_receipts((sess.get("events") or [])[event_start:]))
                sess.pop("attachments", None)
                sess["status"] = "stopped" if stopped() else "done"
                sess["model"] = getattr(client, "current_model", "")
                self._persist_locked(sess)
        except LLMCancelled:
            # 用户主动中断: 不是错误 —— 中断前的 messages/events 全部原样保留,
            # 只补一条说明让面板知道这轮是被停掉的。
            with self.lock:
                self._append_message(sess, {
                    "role": "assistant",
                    **({"childRole":llm["child_role"]} if llm.get("child_role") else {}),
                    "text": "(已中断——本轮回复被手动停止，中断前的对话内容已保留)",
                    "ts": _now_ms(), "model": "interrupted"})
                sess["status"] = "stopped"
                self._persist_locked(sess)
        except Exception as e:  # noqa: BLE001 — 失败显式呈现 + 可行动提示
            msg = f"{type(e).__name__}: {str(e)[:300]}"
            if "鉴权失败" in msg or "401" in msg or "403" in msg:
                msg += ("\n\n当前 API Key 无效或已过期 —— 请到「审计与风险」页重新"
                        "填入真实 Key 并保存(立即生效, 无需重启); 模型链与离线功能不受影响。")
            with self.lock:
                self._append_message(sess, {
                    **({"childRole":llm["child_role"]} if llm.get("child_role") else {}),
                    "role": "assistant", "text": f"本轮调用失败: {msg}",
                    "ts": _now(), "model": "error"})
                sess["status"] = "error"
                self._persist_locked(sess)

    # ------------------------------------------------------------------
    def snapshot(self, sid: str) -> dict | None:
        with self.lock:
            sess = self.sessions.get(sid)
            if sess is None:
                return None
            result = self.snapshot_locked(sess)
            # Resolve legacy previews only on a detached view. PDF hashing
            # and extraction must never block sends to other conversations.
            sources = list(getattr(getattr(sess.get('chat_session'), 'tools', None),
                                   'sources', sess.get('research_sources') or []))
            local_notes = self.workflow(sess).notes_dir
        from certalpha.chat_paper_quotes import restore_receipts
        restore_receipts(result, sources, local_notes, _notes_dir())
        return result


def AutoModelClientFactory():
    """构造 AutoModelClient(从工作台 llm 配置); 独立函数便于测试替换。"""
    def _build(llm: dict, on_switch) -> "AutoModelClient":
        from certalpha.llm_adapter import AutoModelClient
        return AutoModelClient(
            api_key=llm["api_key"],
            models=for_model(llm)["models"],
            base_url=(llm.get("endpoint") or "https://api.deepseek.com"),
            temperature=float(llm.get("temperature") if llm.get("temperature") is not None else 0.7), timeout_s=180,
            on_switch=on_switch)
    return _build


_chat_warm_lock = threading.Lock()
_chat_warm_started = False


def _warm_chat_once():
    """Import local chat modules while the user is reading or composing."""
    global _chat_warm_started
    def load():
        try:
            from certalpha import (chat_context, chat_research_state, chat_workflow,
                                   paper_candidate_review, research_chat, workspace_events)  # noqa: F401
        except ImportError:
            # The normal entry point reports a missing dependency to the caller.
            return
    with _chat_warm_lock:
        if not _chat_warm_started:
            threading.Thread(target=load, daemon=True, name="chat-imports").start()
            _chat_warm_started = True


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
    build_identity = None
    startup_files = None
    server_version = "CertAlphaWorkspace/1.0"
    runner: ResearchRunner = None      # type: ignore[assignment]
    chats = ChatManager()              # AI 对话会话管理器
    llm_settings: dict = {"provider": "bai", "endpoint": "https://api.b.ai/v1", "model": os.environ.get("CERTALPHA_MODEL", "").strip(),
                          "temperature": None, "has_key": False, "models": [],
                          "rag_strict": False}   # A3 治理: 证据不足即阻断(接侧栏严格模式)
    llm_key: str = ""                  # 仅进程内存, 永不序列化/回显
    # 本地版(2026-10-15 用户要求): 模型不做准入限制——任意模型 id 均可配置/切换/发送;
    # 下面只是下拉建议的常用回退推荐, 不再用于任何准入校验。
    RECOMMENDED_CHAT_MODELS = frozenset(["mimo-v2.6-flash", "qwen3.8-flash"])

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
            # CSMARows 终端 curl 可能以 GBK 发送; 浏览器始终 UTF-8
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
        if path in {"/api/workspace/experiments/"+s for s in ("compile","start","resume")}:
            from certalpha import followup
            try:
                self._json(followup.handle(path.rsplit("/",1)[1],self._body()),202)
            except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
                self._json({"error":str(exc)[:150] if type(exc) is ValueError else "请核对母实验、数据快照和登记文件"},422)
            return
        if path in {"/api/workspace/mining/"+s for s in ("preview","register","start","resume")}:
            from certalpha import mining_workbench as mw
            try:
                action = path.rsplit("/",1)[1]
                body = self._body()
                if action=="preview":
                    self._json(mw.register(body,preview=True))
                else:
                    self._json(mw.register(body) if action=="register" else mw.launch(action,body),202)
            except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
                self._json({"error":str(exc)[:150] if type(exc) is ValueError else "登记或启动失败，请核对快照和模型配置"},422)
            return
        if path in ("/api/workspace/autoresearch", "/api/workspace/autoresearch/cancel"):
            from certalpha import autoresearch_web as ar
            try:
                body = self._body()
                result = ar.cancel(body["id"]) if path.endswith("/cancel") else ar.start(body)
                self._json(result, 202)
            except (KeyError, TypeError, ValueError) as exc:
                self._json({"error": str(exc) if isinstance(exc, ValueError) else "参数无效"}, 400)
            except OSError:
                self._json({"error": "启动研究进程失败"}, 503)
            return
        if path == "/api/workspace/free-research":
            from certalpha.free_hub import online
            try:
                query=self._body()
                if query.get("action")=="prepare":
                    from certalpha.research_preparation import desk
                    self._json(desk(_history_rows(),query["families"]))
                elif query.get("action")=="paper-signal":
                    from certalpha.signal_neighbors import preview
                    self._json(preview(None,query["number"]))
                elif query.get("action")=="formulas":
                    from certalpha.signal_neighbors import catalog
                    self._json(catalog())
                else:
                    self._json(online(query))
            except (KeyError, TypeError, ValueError, OSError, AttributeError, OverflowError):
                self._json({"error":"公开来源暂不可用或查询条件无效，请核对后重试"},422)
            return
        if path == "/api/workspace/prescreen-budget":
            try:
                from certalpha.dual_track import resolve_registry
                registry = resolve_registry(str(PKG_ROOT / "certalpha_runs" / "hyp_registry.jsonl"))
                self._json(_prescreen_budget(self._body(), registry))
            except (KeyError, ValueError, TypeError, AttributeError, RecursionError, OverflowError):
                self._json({"error":"预筛设置无效或登记记录未通过核验"}, 422)
            except OSError:
                self._json({"error":"无法读取试验预算"}, 503)
            return
        if path == '/api/workspace/market-tools/quote':
            from certalpha.web_mcp_quote import QuoteUnavailable, quote
            body = self._body()
            try:
                self._json(quote(body.get("query") if isinstance(body, dict) else None))
            except QuoteUnavailable as exc:
                self._json({"error":str(exc)}, 503)
            except ValueError as exc:
                self._json({"error":str(exc)}, 400)
            return
        if path == '/api/workspace/market-tools/annual-review':
            from certalpha.annual_chart import review
            try:
                body, config = _generation_request(self._body())
                if not config.get('api_key'):
                    self._json({'error': '工作台尚未配置模型，已保留可复算的区间说明'}, 503)
                    return
                model = task_client(config, 'annual_review', max_retries=1, timeout_s=90, temperature=0)
                self._json(review(PKG_ROOT, body, model))
            except (KeyError, ValueError, TypeError):
                self._json({'error':'证据不完整、选区已变化或模型结果未通过核验'}, 422)
            except Exception as exc:
                problem = str(exc).lower()
                reason = ('响应超时' if any(w in problem for w in ('timeout', 'timed out', '超时', '超过')) else
                          '认证失败' if any(w in problem for w in ('401','403','auth')) else '请求失败')
                self._json({'error':'模型服务'+reason+'，已保留原始证据'}, 503)
            return
        if path == '/api/workspace/market-tools/update':
            from certalpha.market_tools import launch
            if self._body() != {}:
                self._json({'error':'更新使用登记的数据范围，不接受任意命令或路径'},400)
            else: self._json(launch(PKG_ROOT),202)
            return
        if path.startswith('/api/workspace/index-backtest/'):
            from certalpha.index_backtest_package import request as api
            try: self._json(api(path.rsplit('/',1)[-1], self._body()))
            except Exception as exc: self._json({'error':str(exc)},400)
            return
        if path == '/api/workspace/multifactor/diagnostics':
            from certalpha import multifactor_diagnostics as diag
            try:
                self._json(diag.start_job(self._body()), 202)
            except Exception as exc:  # noqa: BLE001
                self._json({'error': str(exc)}, 400)
            return
        if re.fullmatch(r'/api/workspace/multifactor/diagnostics/[a-f0-9]{16}/cancel', path):
            from certalpha import multifactor_diagnostics as diag
            try:
                self._json(diag.cancel_job(path.split('/')[-2]))
            except ValueError as exc:
                self._json({'error': str(exc)}, 404)
            return
        if path == '/api/workspace/backtest/run':
            from certalpha import expression_backtest as bt
            try:
                self._json(bt.start_job(self._body()), 202)
            except Exception as exc:  # noqa: BLE001
                self._json({'error': str(exc)}, 400)
            return
        if path == '/api/workspace/paper-trading' or re.fullmatch(r'/api/workspace/paper-trading/paper_[a-f0-9]{16}/(?:advance|remove)', path):
            from certalpha.paper_account_management import api_request
            try:
                ident = path.split('/')[-2] if path.endswith(('/advance', '/remove')) else None
                self._json(api_request(path.rsplit('/', 1)[-1] if ident else 'create', ident, self._body(), history_file=HISTORY_FILE))
            except Exception as exc:
                self._json({'error': str(exc)}, 400)
            return
        forward_match = re.fullmatch(r'/api/workspace/runs/([A-Za-z0-9_-]{1,120})/forward-validation(?:/(hfv_[a-f0-9]{24})/(advance|cancel))?', path)
        if forward_match:
            from certalpha.history_forward_validation import Store
            try:
                run_id, ident, action = forward_match.groups()
                body = self._body()
                store = Store(WORKDIR)
                if action and body:
                    raise ValueError('推进和取消不接受参数替换')
                result = (store.cancel(run_id, ident) if action == 'cancel' else
                          store.launch(run_id, ident) if action == 'advance' else store.create(run_id, body))
                self._json(result, 202)
            except Exception as exc:
                self._json({'error': str(exc)}, 400)
            return
        if path == "/api/workspace/factor-review":
            from certalpha.independent_review import review
            try:
                body, settings = _generation_request(self._body())
                self._json(review(body, settings))
            except (ValueError,TypeError,KeyError) as exc:
                self._json({"error":str(exc)[:250]},400)
            except Exception:
                self._json({"error":"独立评审未完成，请检查模型连接"},502)
            return
        if path == "/api/workspace/factor-intent-check":
            from certalpha.intent_probe import inspect_factor
            body=self._body()
            if not isinstance(body,dict) or not isinstance(body.get("params",{}),dict):
                self._json({"error":"候选参数无效"},400)
            else:
                self._json(inspect_factor(body))
            return
        if path == "/api/workspace/parent-selection":
            from certalpha.parent_selection import choose
            try:
                body, settings = _generation_request(self._body())
                self._json(choose(HISTORY_FILE, WORKDIR, body, settings))
            except (ValueError, TypeError, KeyError) as exc:
                self._json({"error":str(exc)},400)
            except Exception as exc:
                self._json({"error":"Co-STEER 选择未完成："+str(exc)[:600]},502)
            return
        if path == "/api/workspace/subagents/stock-analysis":
            from certalpha.stock_ai_review import interpret
            try:
                body, settings = _generation_request(self._body())
                if not isinstance(body, dict) or set(body) != {"parentRef","observation"}:
                    raise ValueError("请提交已归档的个股观察")
                self._json(interpret(WORKDIR, body, settings), 200)
            except (ValueError, TypeError, OSError, KeyError) as exc:
                self._json({"error": str(exc)}, 400)
            return
        stock_path = "/api/workspace/subagents/stock-inquiry"
        iteration_path = "/api/workspace/subagents/factor-iteration"
        if path in (stock_path, iteration_path, "/api/workspace/runs"):
            body = self._body()
            child = None
            if path in (stock_path, iteration_path):
                from certalpha.research_subagents import unpack, observe_stock
                try:
                    role = path.rsplit("/", 1)[-1]
                    child, payload = unpack(role, body)
                    if role == "stock-inquiry":
                        from certalpha.observation_refs import archive
                        self._json(archive(WORKDIR, observe_stock(child, payload), payload[1], payload[0]), 200)
                        return
                    if "observationRefs" in body:
                        from certalpha.observation_refs import resolve
                        parent_session=self.chats.sessions.get(child["parentRef"],{})
                        if parent_session.get("pit_as_of") or parent_session.get("strategy_task"):
                            raise ValueError("当前主线不接受观察")
                        child["observationRefs"]=resolve(WORKDIR,body["observationRefs"],child["parentRef"])
                        from certalpha.observation_refs import require_research_time
                        require_research_time(child["observationRefs"])
                    receipt_id = payload.get("selection_receipt")
                    if receipt_id:
                        from certalpha.parent_selection import verify_receipt
                        if payload.get("memory_mode") != "branch":
                            raise ValueError("选择回执仅用于父分支")
                        verify_receipt(WORKDIR, receipt_id, payload.get("reference_version"), payload.get("selected_parent"))
                        child["parentSelectionId"] = receipt_id
                    kind, factor = "ai_generate", payload
                except (TypeError, ValueError, OSError, KeyError) as exc:
                    self._json({"error": str(exc)}, 400)
                    return
            else:
                kind = body.get("kind", "")
                factor = body.get("factor") or {}
            if kind == "ai_generate":
                s = _llm_snapshot()
                if not (s.get("has_key") and s["api_key"]):
                    self._json({"error": "当前为离线模式，未配置 API Key — "
                                         "请在「审计与风险」页配置后重试(离线生成仍可用)"}, 400)
                    return
                try:
                    previous = factor.get('llm_task')
                    choice = model_id(factor.get('model'))
                    if not choice and isinstance(previous, dict) and isinstance(previous.get('identity'), dict):
                        choice = previous['identity'].get('requested_model')
                    s = for_model(s, choice)
                    generation_task = freeze_llm_task(s, previous=previous)
                except ValueError as exc:
                    self._json({'error': str(exc), 'code': 'MODEL_IDENTITY_CONFLICT'}, 400)
                    return
                rec = self.runner.start("ai_generate", factor, llm={
                    **s, "llm_task": generation_task,
                    "endpoint": s.get("endpoint"),
                    "model": s["model"],
                    "temperature": s.get("temperature"),
                    # A3 开关随 llm 字典下传: ResearchRunner 上没有 llm_settings
                    # (它在 handler 上), 线程里直接 self.llm_settings 会 AttributeError
                    # -> ai_generate 必失败(2026-10-06 修)。
                    "rag_strict": bool(s.get("rag_strict"))}, **({"subagent": child} if child else {}))
                self._json(rec, 200)
                return
            expr = str(factor.get("expression", "")).strip()
            if kind not in ("prescreen", "confirm") or (kind == "prescreen" and not expr):
                self._json({"error": "kind 须为 prescreen|confirm|ai_generate；"
                                     "prescreen 的 expression 必填"}, 400)
                return
            if kind == "confirm":
                from certalpha.confirmation_queue import submit_confirmation, SubmissionBlocked
                try:
                    rec = submit_confirmation(self.runner, factor, body.get("holdoutToken") or "",
                        repo_root=PKG_ROOT, history_rows=_history_rows())
                except SubmissionBlocked as exc:
                    self._json({"error": exc.reason, "status": exc.status,
                                "track": "confirm", "worker_started": False}, 409)
                    return
                self._json(rec, 200)
                return
            try:
                from certalpha.evidence_ttl import gate as _ev_gate
                _eg = _ev_gate()
            except Exception:
                _eg = {"n_expired": -1, "status": "gate_error"}
            from certalpha.unified_precheck import precheck
            pc = precheck(dict(factor), kind, history_rows=_history_rows(),
                          authorization={"via": f"{kind}_ui"})
            if not pc["allowed"]:
                self._json({"error": pc["reason"], "precheck": pc}, 409)
                return
            from certalpha.dual_track import GateBlocked
            from certalpha.confirmation_runtime import ConfirmationRuntimeError
            try:
                rec = self.runner.start(kind, factor)
            except (ValueError, FileExistsError, GateBlocked, ConfirmationRuntimeError) as exc:
                self._json({"error": str(exc), "worker_started": False}, 409)
                return
            rec["evidenceGate"], rec["precheck"] = _eg, pc["checks"]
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
            from certalpha.branch_memory import current_case
            verified = current_case(HISTORY_FILE, parent_id)
            if not verified:
                self._json({"error":"父实验缺少当前口径的可用证据，请先按当前口径重新预筛。"}, 409)
                return
            used = int((parent.get("lineage") or {}).get("revise_seq") or 0)
            if used >= REVISE_MAX_CHAIN:
                self._json({"error": f"链预算已用尽: 每链最多修订 {REVISE_MAX_CHAIN} 次"
                                     f"(已用 {used})。拒绝原因按预注册纪律保留, 不再重提。"},
                           409)
                return
            new_seq = used + 1
            s = _llm_snapshot()
            if not (s.get("has_key") and s["api_key"]):
                self._json({"error": "离线模式, 未配置 API Key — 无法生成修订建议"}, 400)
                return
            pf = parent.get("factor") or {}
            ds = str(pf.get("data_source") or "static")
            try:
                from certalpha.factor_contract import capability_text
                fields_txt = capability_text(ds)
            except Exception:  # noqa: BLE001
                fields_txt = "close/volume/high/low/open/amount"
            parent_task = parent.get('llm_task') or (parent.get('factor') or {}).get('llm_task')
            if not parent_task:
                self._json({'error': '旧候选缺少模型身份；请作为旧来源导入新任务，不能宣称同任务修订', 'code': 'LEGACY_MODEL_IDENTITY_MISSING'}, 400)
                return
            try:
                choice = model_id(body.get("model"))
                source_model = (parent_task.get("identity") or {}).get("requested_model")
                s = bind_llm(s, choice or source_model, previous=parent_task, allow_new=bool(choice))
            except ValueError as exc:
                self._json({'error': str(exc), 'code': 'MODEL_IDENTITY_CONFLICT'}, 400)
                return
            model = s['model']
            _m = verified["metrics"]
            user_prompt = (
                f"【原候选】\nexpression: {pf.get('expression', '')}\n"
                f"family: {pf.get('family', '')}  mechanism: {pf.get('mechanism', '')}\n"
                f"hypothesis: {pf.get('hypothesis', '')}\n\n"
                f"【结构化拒绝原因】父运行 {parent_id}:\n"
                f"{verified['reason']}\n"
                f"选股指标 rankic={_m['rankic']} icir={_m['icir']}\n\n"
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
                _cli = task_client(s, 'factor_revision', temperature=0.3)
                raw = _cli.chat(_REVISE_SYSTEM, user_prompt)
                lineage['llm_task'] = _cli.task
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
                "runId": rid, "kind": "revise", "llm_task": s["llm_task"],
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
            factor = {**dict(prop.get("factor") or {}), "llm_task": prop.get("llm_task")}
            if parent and (parent.get("factor") or {}).get("prescreen_options") is not None:
                factor["prescreen_options"] = parent["factor"]["prescreen_options"]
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
            self._json({"ok": True, "connection_status": "not_tested",
                        "providers": _all_providers_public()}, 200)
        elif path == "/api/workspace/providers/activate":
            body = self._body()
            name = str(body.get("name", "")).strip()
            try:
                pv = _activate_provider(name)
            except ValueError as e:
                self._json({"error": str(e)}, 400)
                return
            if pv is None:
                self._json({"error": f"provider 不存在: {name}"}, 404)
                return
            self._json({"ok": True, "provider": pv, "providers": _all_providers_public()}, 200)
        elif path == "/api/workspace/providers/delete":
            body = self._body()
            name = str(body.get("name", "")).strip()
            if not _delete_provider(name):
                self._json({"error": f"provider 不存在: {name}"}, 404)
                return
            self._json({"ok": True, "providers": _all_providers_public()}, 200)
        elif path == "/api/workspace/llm-settings":
            body = self._body()
            try:
                s = _update_llm_settings(body)
            except ValueError as e:
                self._json({"error": str(e)}, 400)
                return
            self._json({"ok": True, "provider": s["provider"],
                        "endpoint": s["endpoint"], "model": s["model"],
                        "temperature": s["temperature"],
                        "models": s.get("models", []),
                        "rag_strict": s.get("rag_strict", False),
                        "has_key": s["has_key"]})
        elif path == "/api/workspace/runs/cancel":
            # §6.1 任务取消端点(2026-10-15): 排队出队/运行中终止子进程树
            body = self._body()
            rid = str(body.get("runId") or "").strip()
            res = self.runner.cancel_run(rid) if rid else None
            if res is None:
                self._json({"error": "任务不存在或已结束, 无可取消"}, 404)
            else:
                self._json(res, 200)
        elif path == "/api/workspace/confirm-pending":
            # 2026-10-15: 函数现在直接返回 {submitted, runs, skipped}(逐条结果,
            # 方案 §5.2); 前端只读 submitted/runs, skipped 为增量字段不破坏旧消费。
            try:
                self._json(_confirm_pending(self.runner, self._body()), 200)
            except ValueError as exc:
                self._json({"error": str(exc), "worker_started": False}, 409)
        elif path == "/api/workspace/chat":
            body = self._body()
            # §6.3 requestId 幂等: 同编号命中缓存直接回放(防网络重试重复执行)
            req_id = str(body.get("requestId") or "").strip()
            from certalpha.strategy_agent import digest
            try:
                request_fields = {k:body.get(k) for k in ('sessionId','message','model','strategyTask','as_of','asOf','attachments','observationRefs','observationParent','childRole','factorTurn')}
                if 'mainOperation' in body:
                    request_fields['mainOperation'] = body['mainOperation']
                request_hash = digest(request_fields)
            except (ValueError,TypeError):
                self._json({'error':'请求包含非法数值或不可序列化参数'},400)
                return
            message = str(body.get("message", "")).strip()
            if not message:
                self._json({"error": "message 必填"}, 400)
                return
            if len(message) > MAX_CHAT_MESSAGE_CHARS:
                self._json({
                    "error": f"消息与附件内容超过 {MAX_CHAT_MESSAGE_CHARS:,} 字符上限"
                }, 413)
                return
            # ── 时点字段规范化（as_of 权威，asOf 仅兼容旧客户端）──────────────
            as_of_val, as_of_err = _chat_as_of(body)
            if as_of_err is not None:
                self._json(as_of_err, 400)
                return
            # ── PIT 附件验证 ──────────────────────────────────────────────
            # 结构化附件字段；PIT 模式下附件内容可能含未来资料，必须拒绝
            attachments = body.get("attachments")
            normalized_attachments = None  # 默认未提供；兼容旧客户端省略字段
            if attachments is not None:
                if not isinstance(attachments, list):
                    self._json({"error": "attachments 应为数组"}, 400)
                    return
                if len(attachments) > 20:
                    self._json({"error": "attachments 单次最多 20 个附件"}, 400)
                    return
                # 规范化：仅保留已知字段；拒绝非法结构
                normalized_attachments = []
                for att in attachments:
                    if not isinstance(att, dict):
                        self._json({"error": "attachments 每项应为对象"}, 400)
                        return
                    name = str(att.get("name", ""))
                    text = str(att.get("text", ""))
                    try:
                        original_chars = int(att.get("originalChars", 0))
                    except (ValueError, TypeError):
                        self._json({"error": "attachments[].originalChars 应为整数"}, 400)
                        return
                    truncated = bool(att.get("truncated", False))
                    # 每条附件内容上限（防止服务端 OOM）
                    if len(text) > 500_000:
                        self._json({"error": f"附件 {name} 文本超过 500,000 字符"}, 413)
                        return
                    # originalChars 不应荒谬地小于实际文本长度
                    if original_chars > 0 and original_chars < len(text):
                        self._json({"error": f"附件 {name} originalChars({original_chars}) 小于实际文本长度({len(text)})"}, 400)
                        return
                    # originalChars 不应超出合理范围（防止整数溢出）
                    if original_chars > 10_000_000:
                        self._json({"error": f"附件 {name} originalChars({original_chars}) 超过 1000 万上限"}, 400)
                        return
                    normalized_attachments.append({
                        "name": name,
                        "text": text,
                        "originalChars": original_chars,
                        "truncated": truncated,
                    })
                if as_of_val and normalized_attachments:
                    self._json({
                        "error": ("[PIT 附件拒绝] 历史时点模式下不接受未核验时点的附件。"
                                  "附件内容可能包含未来资料，已自动阻止。"
                                  "请清除时点后重试，或先移除附件再提问；"
                                  "粘贴的文本同样不构成该时点的历史证据。"),
                        "code": "PIT_ATTACHMENT_REJECTED",
                    }, 422)
                    return
            s = _llm_snapshot()
            try:
                preferred = model_id(body.get("model"))
            except ValueError as exc:
                self._json({"error": str(exc), "code": "INVALID_MODEL"}, 400)
                return
            snap_out, status = self.chats.submit_once(req_id, request_hash, message, llm={
                "_evidence_origin": (self.headers["Origin"].rstrip("/") if self.headers.get("Origin") and
                                     _is_same_local_origin(self.headers["Origin"], self.headers.get("Host", "")) else
                                     f"http://127.0.0.1:{self.server.server_port}"),
                **s,
                "preferred_model": preferred,
                "endpoint": s.get("endpoint"),
                "temperature": s.get("temperature"),
            }, sid=str(body.get("sessionId", "")), strategy_task=body.get('strategyTask'),
               as_of=as_of_val,
               attachments=normalized_attachments if normalized_attachments else None,
               **({"main_operation":body["mainOperation"]} if "mainOperation" in body else {}),
               **({"factor_turn":body["factorTurn"]} if "factorTurn" in body else {}),
               **({"child_role":body["childRole"]} if "childRole" in body else {}),
               **({"observation_refs":body["observationRefs"],"observation_parent":body.get("observationParent")} if "observationRefs" in body else {}))
            self._json(snap_out, status)
        elif path == "/api/workspace/chat/notes":
            try:
                saved = self.chats.ask_note(self._body(), _llm_snapshot())
            except ValueError as exc:
                self._json({'error': str(exc)}, 400)
            except Exception:
                self._json({'error': '生成或保存笔记失败，请重试或检查模型连接'}, 502)
            else:
                self._json(saved)
        elif path == "/api/workspace/chat/workflow":
            from certalpha.chat_workflow import WorkflowError
            body = self._body()
            try:
                self._json(self.chats.workflow_action(str(body.get('sessionId', '')), body))
            except (WorkflowError, OSError, ValueError) as exc:
                self._json({'error': str(exc), 'code': 'WORKFLOW_BLOCKED'}, 409)
        elif path == "/api/workspace/chat/model":
            body = self._body()
            sid = str(body.get("sessionId", ""))
            if not sid or "model" not in body:
                self._json({"error": "sessionId 与 model 必填"}, 400)
                return
            try:
                snap = self.chats.set_model(sid, model_id(body.get("model")))
            except ValueError as exc:
                self._json({"error": str(exc)}, 400)
                return
            if snap is None:
                self._json({"error": "会话不存在"}, 404)
            else:
                self._json(snap, 409 if snap.get("error") else 200)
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
        elif path == "/api/workspace/chat-sessions/rename":
            # 会话重命名(2026-10-15 本地要求): 只改侧栏展示名, 不触碰消息与研究记录
            body = self._body()
            sid = str(body.get("sessionId", "")).strip()
            title = str(body.get("title", "")).strip()[:80]
            if not sid:
                self._json({"error": "sessionId 必填"}, 400)
                return
            snap = self.chats.rename(sid, title)
            if snap is None:
                self._json({"error": "会话不存在"}, 404)
            else:
                self._json({"ok": True, "id": sid, "title": title})
        elif path == "/api/workspace/chat-sessions/delete":
            body = self._body()
            sid = str(body.get("sessionId", "")).strip()
            if not sid:
                self._json({"error": "sessionId 必填"}, 400)
                return
            result = self.chats.delete(
                sid,
                drop_summaries=bool(body.get("dropSummaries", True)),
                drop_memory=bool(body.get("dropMemory", True)))
            if result is None:
                self._json({"error": "会话不存在"}, 404)
            elif not result.get("ok"):
                self._json({"error": result.get("error", "删除失败")}, 409)
            else:
                self._json(result)
        elif path == "/api/workspace/chat-messages/delete":
            # 删除单条原文: 同时作废覆盖它的摘要、停用引用它的记忆。
            body = self._body()
            sid = str(body.get("sessionId", "")).strip()
            mid = str(body.get("messageId", "")).strip()
            if not sid or not mid:
                self._json({"error": "sessionId 与 messageId 必填"}, 400)
                return
            result = self.chats.delete_message(sid, mid)
            if result is None:
                self._json({"error": "会话不存在"}, 404)
            elif not result.get("ok"):
                self._json({"error": result.get("error", "删除失败")}, 409)
            else:
                self._json(result)
        elif path == "/api/workspace/chat-memory":
            body = self._body()
            action = str(body.get("action") or "").strip()
            store = self.chats.memory
            try:
                if action == "add":
                    item = store.add(
                        str(body.get("text") or ""),
                        kind=str(body.get("kind") or "agreement"),
                        scope=str(body.get("scope") or "global"),
                        source=body.get("source") if isinstance(body.get("source"), dict) else {},
                        status=str(body.get("status") or "active"),
                        created_by=str(body.get("createdBy") or "user"),
                        expires_at=str(body.get("expiresAt") or ""),
                        note=str(body.get("note") or ""))
                    self._json({"ok": True, "item": item})
                elif action == "candidate":
                    # 模型推测只能先入候选, 经用户确认(action=approve)后生效
                    item = store.add(
                        str(body.get("text") or ""),
                        kind=str(body.get("kind") or "preference"),
                        scope=str(body.get("scope") or "global"),
                        source=body.get("source") if isinstance(body.get("source"), dict) else {},
                        status="candidate", created_by="model")
                    self._json({"ok": True, "item": item})
                elif action in ("update", "disable", "enable", "approve", "reject", "delete"):
                    mid = str(body.get("id") or "").strip()
                    if not mid:
                        self._json({"error": "id 必填"}, 400)
                        return
                    if action == "delete":
                        ok = store.delete(mid)
                        self._json({"ok": ok} if ok else {"error": "记忆不存在"},
                                   200 if ok else 404)
                        return
                    if action == "update":
                        fields = {k: body[k] for k in
                                  ("text", "kind", "scope", "expiresAt", "note")
                                  if k in body}
                        if "expiresAt" in fields:
                            fields["expires_at"] = fields.pop("expiresAt")
                        item = store.update(mid, **fields)
                    else:
                        item = store.set_status(mid, {
                            "disable": "disabled", "enable": "active",
                            "approve": "active", "reject": "disabled"}[action])
                    self._json({"ok": True, "item": item} if item else
                               {"error": "记忆不存在"}, 200 if item else 404)
                elif action == "supersede":
                    mid = str(body.get("id") or "").strip()
                    by = str(body.get("by") or "").strip()
                    ok = store.supersede(mid, by)
                    self._json({"ok": ok} if ok else {"error": "记忆不存在"},
                               200 if ok else 404)
                else:
                    self._json({"error": "未知操作; 支持 add/candidate/update/disable/"
                                         "enable/approve/reject/delete/supersede"}, 400)
            except ValueError as exc:
                self._json({"error": str(exc)}, 400)
        elif path == "/api/workspace/chat-groups/create":
            result = self.chats.create_group(str(self._body().get("name", "")))
            self._json(result if result.get("ok") else {"error": result.get("error")},
                       200 if result.get("ok") else 400)
        elif path == "/api/workspace/chat-groups/rename":
            body = self._body()
            result = self.chats.rename_group(str(body.get("oldName", "")),
                                              str(body.get("newName", "")))
            self._json(result if result.get("ok") else {"error": result.get("error")},
                       200 if result.get("ok") else 400)
        elif path == "/api/workspace/chat-groups/delete":
            result = self.chats.delete_group(str(self._body().get("name", "")))
            self._json(result if result.get("ok") else {"error": result.get("error")},
                       200 if result.get("ok") else 404)
        elif path == "/api/workspace/chat-groups/assign":
            body = self._body()
            sid = str(body.get("sessionId", "")).strip()
            if not sid:
                self._json({"error": "sessionId 必填"}, 400)
                return
            result = self.chats.assign_group(sid, str(body.get("group", "")))
            if result is None:
                self._json({"error": "会话不存在"}, 404)
            elif not result.get("ok"):
                self._json({"error": result.get("error", "移动失败")}, 400)
            else:
                self._json(result)
        elif path == "/api/workspace/llm-test":
            self._json(_test_llm_connection(self._body()))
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
            sid = str(body.get('sessionId') or '').strip()
            if sid and self.chats.snapshot(sid) is None:
                self._json({'ok': False, 'error': '会话不存在，请重新选择对话后生成代码'}, 404)
                return
            if sid:
                self._json({'ok': False, 'error': '对话策略生成须列入计划，批准后执行并提交；请使用对话工作流。',
                            'code': 'WORKFLOW_REQUIRED'}, 409)
                return
            if not expr or not name:
                self._json({"error": "expression 与 name(用户命名) 必填"}, 400)
                return
            try:
                from certalpha.export_jq import export_strategy_from_expression
                code = export_strategy_from_expression(
                    expr, name=name[:40],
                    hypothesis=str(body.get("hypothesis", ""))[:200])
            except Exception as e:  # noqa: BLE001 — 校验失败清晰回传
                error = f'{type(e).__name__}: {str(e)[:2000]}'
                recorded = self.chats.record_code_result(sid, expr, name, error=error) if sid else False
                self._json({"ok": False,
                            "error": error, 'recorded': recorded}, 200)
                return
            # File-system failures are observations too; don't lose them as HTTP 500s.
            try:
                sdir = WORKDIR / "strategies"
                sdir.mkdir(parents=True, exist_ok=True)
                safe = "".join(c for c in name if c.isalnum() or c in "_- ") or "chat_factor"
                (sdir / f"{safe}.py").write_text(code, encoding="utf-8")
            except OSError as e:
                error = f'策略保存失败 {type(e).__name__}: {str(e)[:2000]}'
                recorded = self.chats.record_code_result(sid, expr, name, error=error) if sid else False
                self._json({'ok': False, 'error': error, 'recorded': recorded}, 200)
                return
            recorded = self.chats.record_code_result(sid, expr, name,
                path=str(sdir / f'{safe}.py')) if sid else False
            self._json({"ok": True, "name": safe, "code": code,
                        'recorded': recorded,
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
        elif path == '/api/workspace/desktop/stop':
            import secrets
            from certalpha.workspace_events import is_busy
            expected = os.environ.get('CERTALPHA_DESKTOP_TOKEN','')
            if not expected or not secrets.compare_digest(expected,self.headers.get('X-CertAlpha-Desktop','')):
                self._json({'error':'Desktop ownership required'},403)
                return
            if is_busy(self.runner,self.chats):
                self._json({'error':'Workspace busy'},409)
                return
            self._json({'ok':True})
            threading.Thread(target=self.server.shutdown,daemon=True).start()
        elif path in ("/api/workspace/rag/delete-preview", "/api/workspace/rag/delete", "/api/workspace/rag/restore"):
            from certalpha._paths import NOTES_DIR
            from certalpha.literature_library import deletion_preview, delete_item, restore_item
            body = self._body()
            try:
                if path.endswith('/delete-preview'):
                    result = deletion_preview(NOTES_DIR, body.get('doc'), body.get('scope', 'article'))
                elif path.endswith('/delete'):
                    result = delete_item(NOTES_DIR, body.get('doc'), body.get('scope', 'article'), body.get('token'))
                else:
                    result = restore_item(NOTES_DIR, body.get('id'))
                self._json({'ok': True, 'result': result})
            except (ValueError, OSError, TimeoutError) as exc:
                self._json({'ok': False, 'error': str(exc)}, 409)
        elif path == "/api/workspace/rag/crawl":
            try:
                body, settings = _generation_request(self._body())
            except ValueError as exc:
                self._json({"error": str(exc)}, 400)
                return
            source = str(body.get("source", "arxiv")).strip()
            if source not in ("arxiv", "local"):
                self._json({"error": "source 须为 arxiv|local"}, 400)
                return
            r = _rag_crawl_start(source, str(body.get("query", "")),
                                 str(body.get("path", "")),
                                 int(body.get("max_results", 5) or 5), settings=settings)
            self._json(r, 200 if r.get("ok") else 409)
            # 新增文章后刷新知识摘要索引
            if r.get("ok"):
                try:
                    from certalpha.kb_indexer import update_and_render as _upd
                    _upd()
                except Exception:
                    pass
        elif path == "/api/workspace/rag/ingestion-note/start":
            try:
                body, settings = _generation_request(self._body())
                self._json(_start_ingestion_note(str(body.get("doc", "")), settings))
            except ValueError as exc:
                self._json({"error": str(exc)}, 400)
        elif path == "/api/workspace/rag/reader/start":
            body = self._body()
            r = _rag_reader_start(str(body.get("doc", "")), body.get("page"), body.get("model"))
            self._json(r, 200 if r.get("ok") else 400)
        elif path == "/api/workspace/rag/summarize":
            body = self._body()
            doc = str(body.get("doc", "")).strip()
            r = _rag_summarize(doc, model=body.get("model"))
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
        if path == "/api/workspace/free-research":
            from certalpha.free_hub import index
            self._json(index(_history_rows()))
            return
        if path.startswith("/api/workspace/experiments/"):
            from certalpha import followup
            try:
                self._json(followup.catalog(path.rsplit("/",1)[1]))
            except (ValueError,OSError):
                self._json({"error":"实验目录无效"},422)
            return
        if path == "/api/workspace/mining":
            from certalpha import mining_workbench as mw
            self._json(mw.catalog())
            return
        if path == "/api/workspace/autoresearch" or path.startswith("/api/workspace/autoresearch/"):
            from certalpha import autoresearch_web as ar
            try:
                self._json(ar.catalog() if path.endswith("/autoresearch") else ar.detail(path.split("/", 4)[4]))
            except ValueError as exc:
                self._json({"error": str(exc)}, 400)
            return
        if path in ('/api/workspace/chat-side-question','/api/workspace/chat-attempts','/api/workspace/chat-market-evidence'):
            from urllib.parse import parse_qs
            from certalpha.chat_side_read import attempts, side_answer
            from certalpha.chat_market_evidence import market_evidence, instant
            q = {k:v[-1] for k,v in parse_qs(qs).items()}
            with self.chats.lock:
                sess = self.chats.sessions.get(q.get('sessionId'))
                if not sess:
                    self._json({'error':'会话不存在'},404)
                    return
                boundary = sess.get('side_boundary') or {}
                task_id = (sess.get('llm_task') or {}).get('task_id')
                status = sess['status']
                cutoff = sess.get('pit_as_of')
            try:
                if path.endswith('side-question'):
                    result = side_answer(boundary,q.get('question','')[:500],status)
                elif path.endswith('attempts'):
                    result = {'attempts':attempts(WORKDIR,task_id)}
                else:
                    dates = [d for d in (cutoff,q.get('as_of')) if d]
                    result = market_evidence(ref=q.get('ref',''),code=q.get('code',''),day=q.get('date',''),
                                             as_of=min(dates,key=instant) if dates else None,project=PKG_ROOT)
                self._json(result)
            except (OSError, KeyError, ValueError,TypeError) as exc:
                self._json({'error':'当前资料无法核验：'+str(exc)},400)
            return
        match = re.fullmatch(r"/api/workspace/observations/([0-9a-f]{32})", path)
        if match:
            from certalpha.observation_refs import read
            try:
                from urllib.parse import parse_qs
                row=read(WORKDIR, match[1])
                expected=parse_qs(qs,keep_blank_values=True).get('sha256')
                if expected is not None and expected != [row["ref"]["snapshotSha256"]]:
                    self._json({"error":"原始观察与引用指纹不符"},409)
                else:
                    self._json(row,200)
            except (ValueError, KeyError, OSError):
                self._json({"error":"观察不存在或快照校验失败"}, 404)
            return
        if path == '/api/workspace/market-tools':
            from certalpha.market_tools import snapshot
            self._json(snapshot(PKG_ROOT))
            return
        if path == '/api/workspace/market-tools/annual-chart':
            from urllib.parse import parse_qs
            from certalpha.annual_chart import lookup
            q = parse_qs(qs)
            try:
                mode = q.get('mode', ['evidence'])[0]
                if mode not in ('window', 'evidence'):
                    raise ValueError('无效的年报查询方式')
                result = lookup(PKG_ROOT, q.get('code', [''])[0], q.get('end', [''])[0], mode == 'window')
                self._json(result)
            except ValueError as exc:
                self._json({'error': str(exc)}, 400)
            except (OSError, ImportError):
                self._json({'error': '本地年报日历或行情档案无法读取'}, 503)
            return
        if path == '/api/workspace/market-tools/detail':
            from certalpha.market_tools import detail
            from urllib.parse import parse_qs
            try: self._json(detail(parse_qs(qs).get('code',[''])[0],PKG_ROOT))
            except ValueError as exc: self._json({'error':str(exc)},400)
            return
        forward_match = re.fullmatch(r'/api/workspace/runs/([A-Za-z0-9_-]{1,120})/forward-validation(?:/(hfv_[a-f0-9]{24}))?', path)
        if forward_match:
            from certalpha.history_forward_validation import Store, precheck
            try:
                run_id, ident = forward_match.groups()
                store = Store(WORKDIR)
                self._json(store.view(run_id, ident) if ident else
                           {'precheck': precheck(WORKDIR, run_id), 'trials': store.view(run_id)})
            except Exception as exc:
                self._json({'error': str(exc)}, 422)
            return
        if path == '/api/workspace/health':
            from certalpha.workspace_events import is_busy
            import hashlib
            build = self.build_identity
            if "verify=1" in qs.split("&"):
                from certalpha.build_identity import check_running
                build = check_running(PKG_ROOT, DIST_DIR, build, self.startup_files)
            self._json({'service':'certalpha-workspace','build':build,'chat_charts_version':1,'chat_stream_version':1,'style_attribution_version':1,'pid':os.getpid(),'research_feedback_version':'scoped-branches-v1',
                        'research_subagents_version':'v1', 'chat_subagents_version':'v2', 'factor_material_replay_version':1, 'branch_feedback_version':1,
                        'project_id':hashlib.sha256(PKG_ROOT.resolve().as_posix().lower().encode()).hexdigest(),
                        'busy':is_busy(self.runner,self.chats)})
            return
        if path == '/api/workspace/usage':
            from certalpha.workspace_usage import overview
            self._json(overview())
            return
        if match := re.fullmatch(r"/api/workspace/chat/([\w.-]+)/stream/([0-9a-f]{32})", path):
            from certalpha.workspace_events import serve_turn
            serve_turn(self, self.chats, *match.groups())
            return
        if path == '/api/workspace/events':
            from certalpha.workspace_events import serve
            serve(self, self.runner, self.chats)
            return
        if re.fullmatch(r'/api/workspace/backtest/bt_[a-f0-9]{16}', path):
            from certalpha import expression_backtest as bt
            try:
                self._json(bt.get_job(path.rsplit('/', 1)[-1]))
            except Exception as exc:
                self._json({'error': str(exc)}, 400)
            return
        if path == '/api/workspace/paper-trading' or re.fullmatch(r'/api/workspace/paper-trading/paper_[a-f0-9]{16}', path):
            from certalpha.paper_account_management import api_request
            try:
                self._json(api_request('list' if path.endswith('paper-trading') else 'detail', path.split('/')[-1]))
            except Exception as exc:
                self._json({'error': str(exc)}, 400)
            return
        if path == "/api/workspace/identity":
            # §11.2 (2026-10-15 升级): 服务身份探测 —— 启动自检在端口被占用时
            # 必须验证"占用者是本项目服务", 不能只凭返回网页下判断。
            # 应答只含可核验事实(service 标识 + 服务器版本), 不带任何研究宣称。
            self._json({"service": "CertAlpha 研究工作台",
                        "identity": "certalpha-workspace",
                        "server_version": self.server_version}, 200)
        elif path == "/api/workspace/overview":
            self._json(_overview())
        elif path == "/api/workspace/factors":
            self._json(_factors(regen="regen=1" in qs))
        elif path == "/api/workspace/factor-lifecycle":
            from urllib.parse import parse_qs
            self._json(_factor_lifecycle(parse_qs(qs).get("expression", [""])[0]))
        elif re.fullmatch(r"/api/workspace/multifactor/diagnostics/[a-f0-9]{16}", path):
            from certalpha import multifactor_diagnostics as diag
            self._json(diag.get_job(path.rsplit("/", 1)[-1]))
        elif path == "/api/workspace/validation-center":
            from certalpha.validation_center import build_center
            self._json(build_center(_history_rows(), _read_pending(), repo_root=PKG_ROOT, workdir=WORKDIR))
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
                factor = row.get("factor") or {}
                if isinstance(factor, dict):
                    factor["evidence_grade"] = _derive_factor_evidence(factor, row)
                # 2026-10 之前落库的记录没有 research_verdict 字段, 前端只能看到
                # 极少数新记录。这里用 pool_admission 统一补判: 有落库判定则沿用,
                # 没有则按同一状态机派生, 并给出 multifactor_admissible。
                # 只回传派生字段, 不改写 history.jsonl, 也不改变原始判定。
                try:
                    from certalpha.pool_admission import annotate
                    annotate(row)
                except Exception:  # noqa: BLE001 — 补判失败不阻塞历史读取
                    pass
            # 表达式身份、重复变体与可比性（只读派生；不改写 history.jsonl）
            try:
                from certalpha.pool_admission import annotate_identity
                annotate_identity(rows)
            except Exception:  # noqa: BLE001
                pass
            # 修复: 此前硬截 [:60] 把较早的严格确认(confirm)行挤出窗口,
            # 导致「历史结果」页看不到严格验证记录。改为全量返回, 前端筛选。
            self._json({"rows": rows[::-1]})
        elif path == "/api/workspace/favorites":
            self._json({"favorites": _load_favorites()})
        elif path == "/api/workspace/llm-settings":
            s = _llm_snapshot()
            mode = "离线模式，未配置 API Key" if not s["has_key"] \
                else ("已配置 API Key（Windows 凭据管理器已保存，重启自动恢复）"
                      if (_load_providers().get(s["provider"], {}).get("credential_storage") == CREDENTIAL_STORAGE)
                      else "已配置 API Key（仅本次服务器进程内存持有，不落盘）")
            self._json({**{k: s[k] for k in
                           ("provider", "endpoint", "model", "temperature",
                            "has_key", "rag_strict")}, "models": s.get("models", []),
                        "mode": mode, "single_model": True, "cross_model_fallback": False, "task_identity_version": 1})
        elif path == "/api/workspace/parent-selection":
            from urllib.parse import parse_qs
            from certalpha.parent_selection import latest
            self._json({"receipt":latest(WORKDIR,parse_qs(qs).get("version",[""])[0])})
        elif path == "/api/workspace/iteration-references":
            from urllib.parse import parse_qs
            from certalpha.branch_memory import iteration_references
            q = parse_qs(qs)
            source = q.get("source", ["csmar"])[0]
            universe = q.get("universe", ["hs300"])[0]
            if source not in ("static", "csmar") or universe not in ("hs300","a500","zz1000","all"):
                self._json({"error": "不支持的数据源或股票池"}, 400)
                return
            family=q.get("family", [""])[0]
            cases,_,preview=iteration_references(HISTORY_FILE, source, universe, family)
            from certalpha.proposal_review import single
            preview['proposal_review']=single(cases,family,None,'',None)
            self._json(preview)
        elif path == "/api/workspace/prescreen-options":
            from certalpha.prescreen_options import catalog
            self._json(catalog())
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
                csmar_dir = Path(_ca.__file__).resolve().parent.parent / "data_csmar"
                self._json({
                    "data_source": ds, "generatable": gen,
                    "mounted": sorted(fields_for_source(ds)),
                    "n_generatable": len(gen),
                    "families": list(FAMILIES),
                    "family_labels": dict(FAMILY_LABELS),
                    "subfamilies": [s for s in FUNDAMENTAL_SUBFAMILIES if s != "auto"],
                    "text": capability_text(ds),
                    "hash": capability_hash(ds),
                    "csmar_installed": bool(csmar_dir.is_dir()),
                })
            except Exception as e:  # noqa: BLE001
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)
        elif path == "/api/workspace/evidence_gate":
            # 90 天过期门禁总览 (第二阶段第1项, 用户方案 2026-10-06)
            from certalpha.evidence_ttl import confirm_gate, gate
            g = gate()
            self._json({**g, "confirm": confirm_gate(g)})
        elif path == "/api/workspace/evidence-registry":
            # 当前结论的单一证据事实源。后端验证保留工件的真实字节哈希，
            # 并在派生完成率、排行榜、首页和答辩出口时只接纳 ACTIVE。
            from certalpha.active_evidence import registry_summary
            try:
                self._json(registry_summary())
            except Exception as e:  # noqa: BLE001 — 证据异常必须显式失败
                self._json({"error": (
                    "活动证据注册表不可用: "
                    f"{type(e).__name__}: {e}")}, 500)
        elif path == "/api/workspace/evaluation-protocols":
            # 统一评价协议注册中心：前端只读展示注册版本、完整语义和差异矩阵。
            # 该响应由注册表实时重算哈希，不从网页常量或历史报告拼装。
            from certalpha.evaluation_protocol import registry_summary
            try:
                self._json(registry_summary())
            except Exception as e:  # noqa: BLE001 — 注册表异常必须显式失败
                self._json({"error": f"评价协议注册表不可用: {type(e).__name__}: {e}"}, 500)
        elif path == "/api/workspace/robustness-matrix":
            # 正式因子稳健性矩阵：只读最新完整性校验报告；无报告时显式
            # 返回 insufficient，禁止网页用演示数值冒充真实证据。
            try:
                self._json(_robustness_matrix_summary())
            except Exception as e:  # noqa: BLE001 — 证据接口必须显式失败
                self._json({"error": f"稳健性矩阵不可用: {type(e).__name__}: {e}"}, 500)
        elif path == "/api/workspace/chat-models":
            self._json(self._selectable_models())
        elif path == "/api/workspace/chat-sessions":
            _warm_chat_once()
            # Parse the original encoded URL so '&', '+' and '?' in content stay literal.
            from urllib.parse import parse_qs, urlsplit
            query = parse_qs(urlsplit(self.path).query).get("q", [""])[0]
            self._json({"sessions": self.chats.list_sessions(query),
                        "groups": self.chats.list_groups()})
        elif path == "/api/workspace/chat-memory":
            # 只读视图: 长期记忆 / 摘要 / 本轮上下文用量 / 任务状态。
            from urllib.parse import parse_qs, urlsplit
            qs = parse_qs(urlsplit(self.path).query)
            sid = str((qs.get("sessionId") or [""])[0])
            include_inactive = str((qs.get("all") or ["0"])[0]).lower() in ("1", "true", "yes")
            snap = self.chats.snapshot(sid) if sid else None
            self._json({
                "sessionId": sid,
                "memory": self.chats.memory.list(session_id=sid,
                                                 include_inactive=include_inactive),
                "summaries": self.chats.summaries.list(sid) if sid else [],
                "context_usage": (snap or {}).get("context_usage") or {},
                "task_state": self.chats.task_state(sid) if sid else None,
            })
        elif path == "/api/workspace/trial-summary":
            self._json(_trial_summary())
        elif path == "/api/workspace/pending":
            from certalpha.confirmation_queue import pending_catalog
            self._json({"rows": pending_catalog(_read_pending(), repo_root=PKG_ROOT, workdir=WORKDIR)})
        elif path == "/api/workspace/rag/trash":
            from certalpha._paths import NOTES_DIR
            from certalpha.literature_library import read_state
            self._json({'items': [r for r in read_state(NOTES_DIR)['trash'] if r['active']]})
        elif path == "/api/workspace/rag/articles":
            # Existing clients always get fully validated rows. Only the list UI opts in.
            preview = "preview=1" in qs.split("&")
            self._json({"articles": _rag_articles(preview=True) if preview else _rag_articles(),
                        "validationPending": preview,
                        "crawl": _load_crawl_state(),
                        "groups": _load_groups()})
        elif m := re.match(r"^/api/workspace/rag/pdf-page/([^/]+)/([a-f0-9]{64})/(\d+)\.png$", path):
            from urllib.parse import unquote as _uq
            try:
                from certalpha._paths import NOTES_DIR
                from certalpha.pdf_reader_view import render_original_page
                meta, store, _ = _rag_reader_source(_uq(m.group(1)))
                if store["pdf_sha256"] != m.group(2):
                    raise ValueError("PDF 版本已变化，请刷新阅读器")
                name = str(meta["pdf"])
                if Path(name).name != name or "\\" in name or "/" in name:
                    raise ValueError("PDF 文件名非法")
                data = render_original_page(Path(NOTES_DIR) / "rag_pdfs" / name,
                                            m.group(2), int(m.group(3)))
            except (ValueError, OSError) as exc:
                self._json({"error": str(exc)}, 400)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "private, max-age=3600")
            self.end_headers()
            self.wfile.write(data)
        elif m := re.match(r"^/api/workspace/rag/pdf/([^/]+)$", path):
            # PDF 原件服务(浏览器原生渲染, 不破坏原结构)
            from urllib.parse import unquote as _uq
            fname = _uq(m.group(1))
            if "/" in fname or "\\" in fname or ".." in fname or not fname.endswith(".pdf"):
                self._json({"error": "文件名非法"}, 400)
                return
            from certalpha._paths import NOTES_DIR
            from certalpha.rag_usage import Usage
            if not Usage(NOTES_DIR).allows("rag_pdfs/"+fname):
                self._json({"error":"当前使用权限仅限元数据"}, 403)
                return
            ppath = Path(NOTES_DIR) / "rag_pdfs" / fname
            from certalpha.literature_library import pdf_removed
            if pdf_removed(NOTES_DIR, fname):
                self._json({"error": "PDF 已移入回收站，可在文章库恢复"}, 410)
                return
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
        elif m := re.match(r"^/api/workspace/rag/reader/([^/]+)$", path):
            from urllib.parse import unquote as _uq
            try:
                self._json(_rag_reader_detail(_uq(m.group(1))))
            except (ValueError, OSError) as exc:
                self._json({"error": str(exc)}, 400)
        elif m := re.match(r"^/api/workspace/rag/article/([^/]+)$", path):
            from urllib.parse import unquote as _uq
            detail = _rag_article_detail(_uq(m.group(1)))
            if detail is None:
                self._json({"error": "文章不存在"}, 404)
            else:
                self._json(detail)
        elif path == "/api/workspace/tasks/active":
            # §6.2 前端刷新恢复: 服务器权威活动任务表(不依赖浏览器内存)
            from certalpha.task_control import load_active
            _act = load_active(self.runner.active_path)
            _mem = {rid: {"kind": r.get("kind"), "status": r.get("status"),
                          "execution_state": r.get("execution_state"),
                          "error_class": r.get("error_class", ""),
                          "startedAt": r.get("startedAt")}
                    for rid, r in self.runner.runs.items()
                    if r.get("status") in ("queued", "running")}
            self._json({"active": _act, "inMemory": _mem})
        elif m := re.match(r"^/api/workspace/runs/([^/]+)/advice$", path):
            self._json(_advice_for(m.group(1)))
        elif m := re.match(r"^/api/workspace/runs/([^/]+)/knowledge-card$", path):
            card = _knowledge_card_for(m.group(1))
            if card is None:
                self._json({"error": "知识卡片不可用(无表达式或生成失败)"}, 404)
            else:
                self._json(card)
        elif m := re.match(r"^/api/workspace/runs/([A-Za-z0-9_-]+)/evaluation$", path):
            from urllib.parse import parse_qs, urlsplit
            from certalpha.portfolio_evaluation import evaluate_snapshot
            run_id = m.group(1)
            p = (WORKDIR / run_id / "report_snapshot.json").resolve()
            if not p.is_relative_to(WORKDIR.resolve()):
                self._json({"error": "路径不合法"}, 400)
                return
            try:
                snap = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
                evaluation = evaluate_snapshot(snap)
                fmt = parse_qs(urlsplit(self.path).query).get('format', ['view'])[0]
                if fmt == 'json':
                    body = json.dumps(evaluation, ensure_ascii=False, allow_nan=False).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json; charset=utf-8')
                    self.send_header('Content-Disposition', f'attachment; filename="{run_id}_evaluation.json"')
                    self.send_header('Content-Length', str(len(body)))
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    self.wfile.write(body)
                elif fmt == 'view':
                    self._json(evaluation)
                else:
                    raise ValueError('未知指标导出格式')
            except (ValueError, KeyError, TypeError, OSError, ArithmeticError) as exc:
                self._json({"error": f"指标输入或账本核验失败: {type(exc).__name__}",
                            "reason": str(exc)[:300]}, 422)
        elif m := re.match(r"^/api/workspace/runs/([A-Za-z0-9_-]+)/journal$", path):
            from urllib.parse import parse_qs, urlsplit
            from certalpha.trade_journal import validate_journal, export_csv
            run_id = m.group(1)
            p = (WORKDIR / run_id / "report_snapshot.json").resolve()
            if not p.is_relative_to(WORKDIR.resolve()):
                self._json({"error": "路径不合法"}, 400)
                return
            try:
                snap = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
                port = snap.get("portfolio_execution") or {}
                journal = port.get("trade_journal")
                if not journal:
                    self._json({"status": "unavailable", "reason": port.get("reason") or
                        "该运行未保存交易账本。请新建一次评价；旧结果不会补写成交。"})
                    return
                validate_journal(journal)
                query = parse_qs(urlsplit(self.path).query)
                fmt = query.get("format", ["view"])[0]
                table = query.get("table", ["daily"])[0]
                if table not in ("daily", "trades", "orders", "positions", "actions"):
                    raise ValueError("未知账本表")
                if fmt in ("csv", "json"):
                    body = export_csv(journal, table) if fmt == "csv" else json.dumps(
                        journal, ensure_ascii=False, allow_nan=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8" if fmt == "csv" else "application/json; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="{run_id}_{table if fmt == "csv" else "journal"}.{fmt}"')
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                elif fmt == "view":
                    day = query.get("date", [""])[0]
                    offset = max(0, int(query.get("offset", ["0"])[0]))
                    rows = [r for r in journal[table] if not day or r['date'] == day]
                    self._json({"status": "available", "table": table, "dates": journal["dates"],
                        "rows": rows[offset:offset + 100], "total": len(rows), "offset": offset,
                        "sha256": journal["sha256"], "identity": journal["identity"],
                        "execution_evidence": port.get("execution_evidence"),
                        "statistics": snap.get("statistical_report"), "claim_boundary": port.get("claim_boundary")})
                else:
                    raise ValueError("未知导出格式")
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self._json({"error": f"账本读取/对账失败: {type(exc).__name__}"}, 422)
        elif m := re.match(r"^/api/workspace/runs/([^/]+)/report$", path):
            # 修复: 历史行(服务器重启后不在内存)也直接读磁盘快照, 不再 404
            run_id = m.group(1)
            p = WORKDIR / run_id / "report_snapshot.json"
            if p.exists():
                raw = p.read_bytes()
                snap = json.loads(raw)
                if snap.get("kind") == "prescreen":
                    from certalpha.style_evidence import for_snapshot
                    snap["style_attribution"] = for_snapshot(p, raw, snap)
                    from certalpha.run_recovery import annotate_report, run_folder
                    registry = PKG_ROOT / "certalpha_runs" / "hyp_registry.jsonl"
                    annotate_report(snap, run_folder(WORKDIR, run_id), registry)
                if snap.get("kind") in ("prescreen", "revise"):
                    from certalpha.iteration_path import project
                    snap["iteration_path"] = project(_history_rows(), run_id,
                                                     PKG_ROOT / "certalpha_runs" / "hyp_registry.jsonl")
                snap["stdout"] = _strip_ws_result(snap.get("stdout", ""))
                self._json(snap)
                return
            rec = self.runner.runs.get(run_id)
            if rec is not None:
                self._json({"runId": run_id, "status": rec["status"],
                            "note": "报告快照在运行结束后生成"})
                return
            # 历史行: 无快照但记录存在 → 返回记录摘要, 前端可展示原因
            history = _history_rows()
            for h in history:
                if isinstance(h, dict) and h.get("runId") == run_id:
                    brief = {"runId": run_id, "status": h.get("status"),
                             "reason": h.get("reason", ""),
                             "note": "历史运行(服务器重启后内存已清), 报告快照未生成"}
                    if h.get("kind") in ("prescreen", "revise"):
                        from certalpha.iteration_path import project
                        brief["iteration_path"] = project(history, run_id,
                                                          PKG_ROOT / "certalpha_runs" / "hyp_registry.jsonl")
                    self._json(brief)
                    return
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
                    "comparison_warning": st.get("comparison_warning"),
                    "active_protocol": st.get("active_protocol"),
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
        s = _llm_snapshot()
        fallback = list(dict.fromkeys(
            [s.get("model") or "deepseek-chat"] + (s.get("models") or [])))
        if not s.get("has_key"):
            return {"models": fallback, "current": s.get("model", ""),
                    "source": "未配置 API Key — 显示配置链与默认模型"}
        if time.time() - cls._models_cache["at"] < 600 \
                and cls._models_cache["models"]:
            return {"models": cls._models_cache["models"],
                    "current": s.get("model", ""), "source": cls._models_cache["source"]}
        try:
            ids = discover_models(s.get("endpoint") or "https://api.deepseek.com", s["api_key"])
            ids = list(dict.fromkeys([s.get("model", "")] + sorted(set(ids)) + (s.get("models") or [])))
            ids = [m for m in ids if m] or fallback   # 上限 50→500(2026-10-06)
            with _PROVIDER_LOCK:
                if s == _llm_snapshot():
                    cls._models_cache.update(at=time.time(), models=ids,
                                             source="provider /models 发现")
            return {"models": ids, "current": s.get("model", ""),
                    "source": "provider /models 发现"}
        except Exception as e:  # noqa: BLE001 — 发现失败回退配置链
            note = f"provider 发现失败({type(e).__name__}), 回退配置链"
            with _PROVIDER_LOCK:
                if s == _llm_snapshot():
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
_reader_lock = threading.Lock()
_reader_jobs: dict = {}


def _rag_reader_source(doc):
    from certalpha._paths import NOTES_DIR
    from certalpha.knowledge_model import read_pdf_page_store
    meta = next((a for a in _rag_articles(only_doc=doc) if a["doc"] == doc), None)
    if not meta or meta.get("pdfDeleted") or not meta.get("pdfHashMatches") or not meta.get("pageStoreValid"):
        raise ValueError("请先摄入并校验论文 PDF 和页级原文；知识库笔记不能代替论文原文")
    name = str(meta["pageStore"])
    if Path(name).name != name:
        raise ValueError("原文侧车路径无效")
    from certalpha.rag_usage import Usage
    if not Usage(NOTES_DIR).allows("rag_pdfs/"+name):
        raise ValueError("当前权限不能读取原文")
    store = read_pdf_page_store(Path(NOTES_DIR) / "rag_pdfs" / name)
    path = WORKDIR / "paper_readers" / (store["pdf_sha256"] + ".json")
    return meta, store, path


def _start_ingestion_note(doc, settings):
    from certalpha.ingestion_notes import start
    return start(doc, WORKDIR, settings, _rag_reader_source, task_client)


def _rag_reader_detail(doc):
    from certalpha.paper_reader import initial_reader, read_cached
    meta, store, path = _rag_reader_source(doc)
    reader = read_cached(path, store) or initial_reader(store, meta["title"], "尚未生成")
    with _reader_lock:
        job = dict(_reader_jobs.get(store["pdf_sha256"], {}))
    return {"reader": reader, "job": job}


def _rag_reader_start(doc, page=None, model=None):
    try:
        from certalpha.rag_usage import Usage
        from certalpha._paths import NOTES_DIR
        usage = Usage(NOTES_DIR)
        if not usage.allows(doc, "model_fulltext"):
            raise ValueError("当前使用权限不允许向模型发送全文或整页")
        meta, store, path = _rag_reader_source(doc)
        if usage.managed and not usage.allows("rag_pdfs/"+meta["pageStore"], "model_fulltext"):
            raise ValueError("分页原文未授权模型阅读")
        if page is not None and (type(page) is not int or not 1 <= page <= len(store["pages"])):
            raise ValueError("页码超出范围")
        settings = _llm_snapshot()
        if not settings.get("api_key"):
            raise ValueError("请先配置模型接口再生成双语阅读")
        settings = bind_llm(settings, model)
        client = task_client(settings, 'paper_translation', task=settings['llm_task'],
            temperature=0.1, max_tokens=12000, max_retries=3, timeout_s=240)
        original_chat = client.chat
        def permitted_chat(*args, **kwargs):
            current = Usage(NOTES_DIR)
            if (not current.allows(doc, "model_fulltext") or
                    (current.managed and not current.allows("rag_pdfs/"+meta["pageStore"], "model_fulltext"))):
                raise ValueError("阅读权限已变化，停止发送")
            return original_chat(*args, **kwargs)
        client.chat = permitted_chat
        key = store["pdf_sha256"]
        with _reader_lock:
            if _reader_jobs.get(key, {}).get("running"):
                if _reader_jobs[key].get("model") != client.model:
                    raise ValueError("该论文正在使用另一模型翻译，请在当前任务结束后切换")
                return {"ok": True, "job": dict(_reader_jobs[key])}
            if any(j.get("running") for j in _reader_jobs.values()):
                raise ValueError("已有论文阅读任务运行中，请完成后再生成另一篇")
            job = {"running": True, "phase": "准备原文", "error": "", "model": client.model}
            _reader_jobs[key] = job

        def progress(update):
            with _reader_lock:
                job.update(update)

        def worker():
            try:
                from certalpha.paper_reader import generate_reader, markdown_reader
                reader = generate_reader(store, meta["title"], client, path, page=page, progress=progress)
                path.with_suffix(".md").write_text(markdown_reader(reader), encoding="utf-8")
                if reader["summary"]:
                    def formatted(items):
                        return [f"{i['topic']}：{i['text']} [{', '.join(i['refs'])}]" for i in items]
                    with _rag_lock:
                        summaries = _load_rag_summaries()
                        summaries[doc] = {"summary": "\n\n".join(formatted(reader["summary"])),
                            "outline": formatted(reader["outline"]), "ts": reader["updated_at"],
                            "pdf_sha256": key, "reader_version": reader["version"]}
                        _save_rag_summaries(summaries)
                progress({"phase": "已完成本次处理", "translated": sum(bool(b.get("translation")) for b in reader["blocks"]),
                          "total": len(reader["blocks"])})
            except Exception as exc:
                # Provider exceptions can contain URLs or credentials; expose a safe error.
                message = provider_error(exc, client.api_key)
                progress({"error": message, "phase": "需要重试"})
            finally:
                progress({"running": False})
        threading.Thread(target=worker, daemon=True, name="paper-reader").start()
        return {"ok": True, "job": dict(job)}
    except (ValueError, OSError) as exc:
        return {"error": str(exc)}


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


def _rag_pdf_integrity(pdf_name: str, expected_sha: str = "",
                       expected_bytes: int = 0, usage=None) -> dict:
    """回读本地 PDF 的存在性/魔数/大小/哈希，避免只相信笔记里的字符串。"""
    import hashlib
    from certalpha._paths import NOTES_DIR
    base = {"pdfExists": False, "pdfHashMatches": False,
            "pdfActualSha256": "", "pdfActualBytes": 0}
    if (not pdf_name or "/" in pdf_name or "\\" in pdf_name
            or ".." in pdf_name or not pdf_name.lower().endswith(".pdf")):
        return base
    p = Path(NOTES_DIR) / "rag_pdfs" / pdf_name
    from certalpha.rag_usage import Usage
    if not (usage or Usage(NOTES_DIR)).allows(p.relative_to(NOTES_DIR)) or not p.is_file():
        return base
    try:
        size = p.stat().st_size
        with p.open("rb") as f:
            if f.read(5) != b"%PDF-":
                return base
            if not expected_sha:
                # 旧文章没有登记哈希，只做存在性与 magic 回读；不在文章列表页
                # 对数百份历史 PDF 全量重算哈希，避免阻塞 UI。它们明确显示“旧件未核验”。
                return {"pdfExists": True, "pdfHashMatches": False,
                        "pdfActualSha256": "", "pdfActualBytes": size}
            h = hashlib.sha256()
            f.seek(0)
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        actual = h.hexdigest()
        match = bool(expected_sha and actual.lower() == expected_sha.lower()
                     and (not expected_bytes or size == expected_bytes))
        return {"pdfExists": True, "pdfHashMatches": match,
                "pdfActualSha256": actual, "pdfActualBytes": size}
    except OSError:
        return base


_RAG_PROVENANCE_CACHE: dict[tuple, dict] = {}
_RAG_PROVENANCE_CACHE_LOCK = threading.Lock()
_RAG_PROVENANCE_CACHE_MAX = 512


def _rag_bytes_sha256(path: Path) -> str:
    """Return a content fingerprint, or an empty string for an unreadable file."""
    try:
        return __import__("hashlib").sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def _rag_validate_paper_artifacts(*, page_store_path: Path,
                                  expected_page_store_sha: str,
                                  expected_pdf_sha: str,
                                  actual_pdf_sha: str,
                                  method_spec_path: Path | None,
                                  expected_method_spec_sha: str,
                                  reviews: dict,
                                  review_ledger_sha: str) -> dict:
    """Validate page/spec provenance with a content-addressed process cache.

    PDF page extraction is deliberately expensive because the sidecar is not
    authoritative.  A cached result is reusable only while every security
    input remains identical: sidecar bytes, method-spec bytes, actual PDF
    bytes, declared hashes, review-ledger bytes, and the external review-key
    environment.  Any of those changing creates a cache miss and performs the
    full fail-closed validation again.
    """
    import hashlib as _hashlib

    page_store_actual = _rag_bytes_sha256(page_store_path)
    method_spec_actual = (
        _rag_bytes_sha256(method_spec_path) if method_spec_path else "")
    review_key_fingerprint = _hashlib.sha256(
        os.environ.get("CERTALPHA_METHOD_REVIEW_KEY", "").encode("utf-8")
    ).hexdigest()
    key = (
        str(page_store_path.resolve()), page_store_actual,
        str(expected_page_store_sha or "").lower(),
        str(expected_pdf_sha or "").lower(),
        str(actual_pdf_sha or "").lower(),
        str(method_spec_path.resolve()) if method_spec_path else "",
        method_spec_actual, str(expected_method_spec_sha or "").lower(),
        str(review_ledger_sha or "").lower(), review_key_fingerprint,
    )
    with _RAG_PROVENANCE_CACHE_LOCK:
        cached = _RAG_PROVENANCE_CACHE.get(key)
        if cached is not None:
            return dict(cached)

        result = {
            "pageStoreValid": False,
            "methodSpecValid": False,
            "methodSpecReviewed": False,
            "methodSpecReviewStatus": "PENDING",
            "methodSpecReviewEventSha256": "",
            "methodSpecReviewLedgerHeadSha256": "",
        }
        try:
            from certalpha.knowledge_model import read_pdf_page_store

            page_store = read_pdf_page_store(page_store_path)
            result["pageStoreValid"] = bool(
                page_store_actual
                and page_store_actual.lower()
                == str(expected_page_store_sha or "").lower()
                and str(page_store.get("pdf_sha256") or "").lower()
                == str(expected_pdf_sha or "").lower()
                and str(actual_pdf_sha or "").lower()
                == str(expected_pdf_sha or "").lower()
            )
            if result["pageStoreValid"] and method_spec_path:
                from certalpha.paper_method_spec import (
                    read_paper_method_spec, validate_paper_method_spec)

                method_spec = read_paper_method_spec(method_spec_path)
                # Pass the already verified page payload.  Passing its path
                # would re-extract the same PDF a second time in one request.
                report = validate_paper_method_spec(
                    method_spec, page_store=page_store,
                    human_reviews=reviews)
                result["methodSpecValid"] = bool(
                    method_spec_actual
                    and method_spec_actual.lower()
                    == str(expected_method_spec_sha or "").lower()
                    and report.get("ok"))
                result["methodSpecReviewed"] = bool(
                    report.get("human_approval_trusted"))
                result["methodSpecReviewStatus"] = str(
                    report.get("human_review_status") or "PENDING")
                result["methodSpecReviewEventSha256"] = str(
                    report.get("review_event_sha256") or "")
                result["methodSpecReviewLedgerHeadSha256"] = str(
                    report.get("review_ledger_head_sha256") or "")
        except Exception:
            # A malformed/missing artifact must remain visible as unverified;
            # the listing endpoint itself should still be usable.
            pass

        if len(_RAG_PROVENANCE_CACHE) >= _RAG_PROVENANCE_CACHE_MAX:
            _RAG_PROVENANCE_CACHE.clear()
        _RAG_PROVENANCE_CACHE[key] = dict(result)
        return result


def _robustness_matrix_summary() -> dict:
    """Latest integrity-checked robustness report for the read-only web panel.

    Absence is an explicit evidence state.  The endpoint never fabricates a
    demo score and never selects the best historical report by performance.
    It reads the most recently written report whose own hash is valid.
    """
    from certalpha.robustness_matrix import (
        load_latest_report, load_protocol, public_summary)

    root = Path(RUNS_DIR) / "audits" / "robustness_matrix"
    report = load_latest_report(root)
    if report is not None:
        return public_summary(report)
    protocol = load_protocol()
    return {
        "available": False,
        "verdict": "insufficient",
        "release_eligible": False,
        "evidence_mode": None,
        "factor_id": None,
        "claim_boundary": protocol["claim_boundary"],
        "n_cases": 0,
        "overall_failure_rate": None,
        "direction_consistency": None,
        "worst_time_fold": None,
        "sensitive_regions": [],
        "dimension_summaries": [],
        "dimension_coverage": [
            {"dimension_id": d["dimension_id"], "label": d["label"],
             "complete": False, "observed_levels": [],
             "required_levels": d.get("required_levels", []),
             "missing_levels": d.get("required_levels", []),
             "minimum_distinct_levels": d["minimum_distinct_levels"]}
            for d in protocol["dimensions"]
        ],
        "incomplete_dimensions": [d["dimension_id"] for d in protocol["dimensions"]],
        "protocol_id": protocol["protocol_id"],
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol["_protocol_sha256"],
        "report_sha256": None,
        "display_contract": protocol["web_display_contract"],
        "message": protocol["web_display_contract"]["insufficient_copy"],
    }


_RAG_WARMED = threading.Event()


def _warm_rag_provenance():
    """Prime disposable previews first. Only a full read may establish provenance."""
    try:
        _rag_articles(preview=True)
        _rag_articles()
        _RAG_WARMED.set()
    except Exception as exc:
        print(f"[RAG] 后台预校验失败，访问时重新检查 ({type(exc).__name__})")


_RAG_NOTE_PREVIEWS = {}
_RAG_NOTE_LOCK = threading.Lock()


def _rag_note_text(entry, *, preview):
    # Only opt-in, non-evidentiary previews can use metadata. The full list,
    # reader, citations and retrieval always read the note on disk.
    stamp = None
    if preview:
        info = entry.stat(follow_symlinks=False)
        if (entry.is_file(follow_symlinks=False) and not getattr(info, "st_reparse_tag", 0)
                and info.st_size <= 65536):
            stamp = (info.st_mtime_ns, info.st_ctime_ns, info.st_size, info.st_ino)
            with _RAG_NOTE_LOCK:
                previous = _RAG_NOTE_PREVIEWS.get(entry.path)
                if previous and previous[0] == stamp:
                    return previous[1]
    with open(entry.path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    if stamp and len(text) <= 65536:
        with _RAG_NOTE_LOCK:
            if len(_RAG_NOTE_PREVIEWS) >= 512:
                _RAG_NOTE_PREVIEWS.pop(next(iter(_RAG_NOTE_PREVIEWS)))
            _RAG_NOTE_PREVIEWS[entry.path] = (stamp, text)
    return text


def _rag_articles(*, preview=False, only_doc=None) -> list[dict]:
    """扫描 NOTES_DIR 文章 → 索引列表(标题/来源/日期/标签/摘要状态)。"""
    import re as _re
    from certalpha._paths import NOTES_DIR
    summaries = _load_rag_summaries()
    from certalpha.literature_library import read_state, deleted_articles, pdf_removed
    from certalpha.rag_usage import Usage
    usage = Usage(NOTES_DIR)
    library_state = read_state(NOTES_DIR)
    removed_docs = deleted_articles(NOTES_DIR, library_state)
    review_path = Path(NOTES_DIR) / "rag_pdfs" / "method_spec_reviews.jsonl"
    review_ledger_sha = "" if preview else _rag_bytes_sha256(review_path)
    try:
        from certalpha.paper_method_spec import read_method_spec_reviews
        reviews = (read_method_spec_reviews(review_path)
                   if not preview and review_path.is_file() else {
                       "latest": {}, "head_sha256": "0" * 64,
                   })
    except Exception:
        # Corrupt review state never grants approval. Method-spec structural
        # validation may still run and reports review status as pending.
        reviews = {"latest": {}, "head_sha256": ""}
    out = []
    try:
        with os.scandir(NOTES_DIR) as entries:
            files = sorted((e for e in entries if e.name.endswith(".md")), key=lambda e: e.name)
    except OSError:
        return out
    for entry in files:
        fn = entry.name
        if only_doc is not None and fn != only_doc:
            continue
        if fn in removed_docs:
            continue
        if not (fn.startswith("papermine_") or fn.startswith("reading_notes_")
                or fn.startswith("learning_") or fn.startswith("kb_skill_anchors")):
            continue
        if not usage.allows(fn):
            continue
        try:
            text = _rag_note_text(entry, preview=preview)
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
        def _field(label: str) -> str:
            mm = _re.search(rf"\*\*{_re.escape(label)}\*\*[:：][ \t]*([^\r\n]*)", text)
            return mm.group(1).strip() if mm else ""
        document_role = _field("文档角色")
        if document_role in ('ORIGINAL_LITERATURE', 'MACHINE_DRAFT'):
            # Content hashes can contain eight digits; those are not dates.
            date = _field('日期')[:10]
        if not document_role and fn.startswith('reading_notes_chat'):
            document_role = 'MACHINE_DRAFT'
        pdf_deleted = bool(pdf_name and pdf_removed(NOTES_DIR, pdf_name, library_state))
        if not date:
            date = (_field("日期") or str(library_state['originals'].get(_field("PDF SHA256"), {}).get('ingested_at', '')))[:10]
        pdf_status = _field("PDF状态")
        pdf_sha = _field("PDF SHA256")
        try:
            pdf_bytes = int(_field("PDF字节数") or 0)
        except ValueError:
            pdf_bytes = 0
        try:
            pdf_text_chars = int(_field("PDF文本字符数") or 0)
        except ValueError:
            pdf_text_chars = 0
        page_store_name = _field("页级原文侧车")
        # 迁移脚本曾写入较早的“页侧车 SHA256”标签。两者语义相同；
        # 这里只兼容字段名，不放宽侧车/PDF 内容校验。
        page_store_sha = (
            _field("页级侧车 SHA256") or _field("页侧车 SHA256"))
        method_spec_name = _field("论文方法规格")
        method_spec_sha = _field("方法规格 SHA256")
        method_spec_status = _field("方法规格状态")
        if preview:
            integrity = dict(pdfExists=False, pdfHashMatches=False, pdfActualSha256="", pdfActualBytes=0)
            if pdf_name and not pdf_deleted:
                pdf_status = "pending"
        else:
            integrity = _rag_pdf_integrity(pdf_name, pdf_sha, pdf_bytes, usage)
        safe_page_store = bool(
            not preview and page_store_name
            and page_store_name == os.path.basename(page_store_name)
            and usage.allows("rag_pdfs/"+page_store_name))
        safe_method_spec = bool(
            not preview and method_spec_name
            and method_spec_name == os.path.basename(method_spec_name)
            and usage.allows("rag_pdfs/"+method_spec_name))
        validation = {
            "pageStoreValid": False,
            "methodSpecValid": False,
            "methodSpecReviewed": False,
            "methodSpecReviewStatus": "PENDING",
            "methodSpecReviewEventSha256": "",
            "methodSpecReviewLedgerHeadSha256": "",
        }
        if safe_page_store and not preview:
            validation = _rag_validate_paper_artifacts(
                page_store_path=(
                    Path(NOTES_DIR) / "rag_pdfs" / page_store_name),
                expected_page_store_sha=page_store_sha,
                expected_pdf_sha=pdf_sha,
                actual_pdf_sha=str(integrity.get("pdfActualSha256") or ""),
                method_spec_path=(
                    Path(NOTES_DIR) / "rag_pdfs" / method_spec_name
                    if safe_method_spec else None),
                expected_method_spec_sha=method_spec_sha,
                reviews=reviews,
                review_ledger_sha=review_ledger_sha,
            )
        page_store_valid = bool(validation["pageStoreValid"])
        method_spec_valid = bool(validation["methodSpecValid"])
        method_spec_reviewed = bool(validation["methodSpecReviewed"])
        method_spec_review_status = str(
            validation["methodSpecReviewStatus"])
        method_spec_review_event_sha256 = str(
            validation["methodSpecReviewEventSha256"])
        method_spec_review_ledger_head_sha256 = str(
            validation["methodSpecReviewLedgerHeadSha256"])
        if pdf_name and pdf_status == "verified_local" and not integrity["pdfHashMatches"]:
            pdf_status = "integrity_failed"
        elif pdf_name and not pdf_status:
            pdf_status = "legacy_unverified"
        # 分组(用户可改; rag_groups.json 覆盖默认推断)
        # 标签: 从标题/摘要粗提关键词(量化领域高频词表)
        _TAGS = ("因子", "动量", "CTA", "择时", "轮动", "深度学习", "强化学习",
                 "Transformer", "GAN", "风险平价", "国债", "可转债", "微观结构",
                 "拥挤", "情绪", "基本面", "量价", "组合优化", "过拟合")
        head = text[:3000]
        tags = [t for t in _TAGS if t in head]
        out.append({
            "doc": fn, "title": title, "kind": _rag_kind_of(fn),
            "documentRole": document_role,
            "reviewStatus": "PENDING" if document_role == 'MACHINE_DRAFT' else "NOT_CHECKED",
            "relatedOriginal": _field("关联原始文献"),
            "pdfDeleted": pdf_deleted,
            "source": src, "date": date, "authors": authors, "url": url,
            "pdf": pdf_name, "tags": tags[:6], "chars": len(text),
            "pdfStatus": pdf_status, "pdfSha256": pdf_sha,
            "pdfBytes": pdf_bytes, "pdfTextChars": pdf_text_chars,
            "pageStore": page_store_name,
            "pageStoreSha256": page_store_sha,
            "pageStoreValid": page_store_valid,
            "methodSpec": method_spec_name,
            "methodSpecSha256": method_spec_sha,
            "methodSpecStatus": method_spec_status,
            "methodSpecValid": method_spec_valid,
            "methodSpecReviewed": method_spec_reviewed,
            "methodSpecReviewStatus": method_spec_review_status,
            "methodSpecReviewEventSha256": method_spec_review_event_sha256,
            "methodSpecReviewLedgerHeadSha256": method_spec_review_ledger_head_sha256,
            **integrity,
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
    from certalpha.rag_usage import Usage
    if not Usage(NOTES_DIR).allows(doc):
        return None
    path = os.path.join(NOTES_DIR, doc)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    from certalpha.literature_library import deleted_articles
    if doc in deleted_articles(NOTES_DIR):
        return None
    summaries = _load_rag_summaries()
    s = summaries.get(doc) or {}
    arts = {a["doc"]: a for a in _rag_articles(only_doc=doc)}
    meta = arts.get(doc, {})
    method_spec = None
    method_spec_name = str(meta.get("methodSpec") or "")
    if (method_spec_name and method_spec_name == os.path.basename(method_spec_name)
            and meta.get("methodSpecValid")):
        try:
            from certalpha.paper_method_spec import read_paper_method_spec
            method_spec = read_paper_method_spec(
                Path(NOTES_DIR) / "rag_pdfs" / method_spec_name)
        except Exception:
            method_spec = None
    from certalpha.ingestion_notes import detail
    return {"meta": meta, "text": text, "ingestionNote": detail(WORKDIR, meta),
            "summary": s.get("summary", ""), "outline": s.get("outline", []),
            "generatedAt": s.get("ts", ""), "methodSpec": method_spec}


def _rag_summarize(doc: str, model=None) -> dict:
    """Use the same full-source, resumable reading pipeline for all new summaries."""
    return _rag_reader_start(doc, model=model)


def _rag_crawl_start(source: str, query: str, path: str, max_results: int, *, settings=None) -> dict:
    """后台线程跑 paper_miner 爬取摄入; 状态写 rag_crawl_state.json。"""
    with _rag_lock:
        st = _load_crawl_state()
        if st.get("running"):
            return {"error": "已有爬取任务在运行"}
    state = {"running": True, "source": source, "query": query, "path": path,
             "started": time.strftime("%Y-%m-%d %H:%M:%S"), "result": None,
             "error": None}
    frozen_settings = dict(settings) if settings is not None else _llm_snapshot()
    if frozen_settings.get('api_key'):
        frozen_settings = bind_llm(frozen_settings)
        state['llm_task'] = frozen_settings['llm_task']
        state['model'] = frozen_settings['model']
    RAG_CRAWL_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    RAG_CRAWL_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False),
                                    encoding="utf-8")
    def _worker():
        try:
            from certalpha.paper_miner import run_pipeline
            _lc = task_client(frozen_settings, 'paper_extraction', temperature=0.3) if frozen_settings.get('api_key') else None
            written = run_pipeline(source=source, query=query, path=path,
                                   max_results=max_results,
                                   use_llm=bool(frozen_settings.get('api_key')), llm_client=_lc)
            state["result"] = {"written": written, "count": len(written)}
            if _lc:
                for artifact in written:
                    _start_ingestion_note(Path(artifact).name, frozen_settings)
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
    items = {}
    for root in _SKILLS_DIR_CANDIDATES:
        for row in _scan_skills_root(root):
            items.setdefault(row['name'], row)
    return list(items.values())


def _scan_skills_root(root) -> list[dict]:
    """扫描 skills 目录, 返回 [{name, title, description, kind}]; 只收有 SKILL.md 的。"""
    import re as _re
    if not os.path.isdir(root):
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
    p = next((os.path.join(root, name, "SKILL.md") for root in _SKILLS_DIR_CANDIDATES
              if os.path.isfile(os.path.join(root, name, "SKILL.md"))), None)
    if p is None:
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
            factor = d.get("factor") or {}
            if isinstance(factor, dict):
                # Recompute on every read so a forged/stale persisted grade is
                # never treated as evidence. The artifact stays intact.
                factor["evidence_grade"] = _derive_factor_evidence(factor, d)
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
    ds = str(factor.get("data_source") or "UNKNOWN")
    uni = str(factor.get("universe") or hist.get("data_universe") or "UNKNOWN")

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
            "历史描述性诊断（非成交账本，不支持可交易收益）",
            f"总收益 {float(m['plat_total_ret']):+.1%} · 年化 {float(m['plat_ann_ret']):+.1%}"
            f" · Sharpe {float(m['plat_sharpe']):.2f} · 回撤 {float(m['plat_max_dd']):.1%}"
            f" · 胜率 {float(m['plat_win_rate']):.1%}"])

    # 配置层级(缩进展示)
    config: list[list[str]] = [
        ["数据源", {"static": "static（本地快照）", "csmar": "csmar（CSMAR 日线世界）"}.get(ds, ds)],
        ["股票池", {
            "hs300": "沪深300", "a500": "中证A500", "zz1000": "中证1000",
            "hs300_snapshot": "沪深300快照(本地)",
        }.get(uni, uni) + (f"（实际 {hist.get('data_stocks')} 只）"
                           if hist.get("data_stocks") else "")],
        ["表达式", expr or "—"],
        ["样本起始", str(factor.get("start_date") or "UNKNOWN")],
        ["样本结束", str(factor.get("end_date") or "UNKNOWN")],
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
        f.update({k: v for k, v in delta.items() if k != "__kind" and v not in (None, "")})
        advices.append({"id": f"a{len(advices) + 1}", "text": text, "hint": hint,
                        "kind": delta.get("__kind", "rerun"), "factor": f})

    if status == "failed":
        add("先定位本次运行失败原因，再决定是否重跑", f"运行状态：{status}；记录原因：{reason or '未记录，请查看 stdout/stderr'}", __kind="diagnose")
    elif status == "duplicate":
        add("检查重复记录和原因，比较已有结果", f"表达式：{expr or '未知'}；重复原因：{reason or '待核查'}", __kind="diagnose")
    elif status == "success" and kind == "ai_generate":
        add("核对候选表达式和数据后设计预筛", "当前仅为候选生成，尚无本次回测证据", __kind="prescreen")
    else:
        if reason:
            add("针对本次判定原因逐项核查", f"本次记录：{reason}", __kind="diagnose")
        if rankic is not None or icir is not None:
            add("检查信号方向与分期稳定性", f"本次 RankIC={fnum(rankic, 4)}，ICIR={fnum(icir)}；需同口径分期和独立样本验证，不能据此断言原因", __kind="diagnose")
        if coverage is not None:
            add("检查因子覆盖及缺失分布", f"本次覆盖率={fnum(coverage, 3)}；按日期和证券核对缺失，来源及原因待验证", __kind="diagnose")
        if turnover is not None:
            add("核查换手及同口径交易成本", f"本次换手率={fnum(turnover, 3)}；指标口径及成本是否完整需核实", __kind="diagnose")
        if (snap.get("paper_data_check") or hist.get("paper_data_check") or {}).get("status") == "paper_inspired":
            add("结合不足之处调整假设", "检查论文映射、披露滞后和方向，再设计有针对性的反证。", __kind="diagnose")
        elif status == "success" and kind == "prescreen":
            add("核对严格确认所需证据和可用条件", "预筛通过不等于正式有效；样本外、成本及合同缺失时保持阻断，不自动使用留出集", __kind="diagnose")
        if not advices:
            add("补齐本次记录后再设计验证", "缺少可用指标或判定原因；请核对原始结果、股票池、样本期及数据版本", __kind="diagnose")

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
    evidence_grade = _derive_factor_evidence(factor, snap or hist)
    successes = [r for r in runs if r.get("status") == "success"]
    failures = [r for r in runs if r.get("status") in ("rejected", "failed", "needs_revision")]

    # ---- 组装 Markdown 卡片 ----
    title = f"知识卡片: {factor.get('name') or expr[:40]} ({family})"
    lines = [f"# {title}", ""]
    lines += [f"- **表达式**: `{expr}`", f"- **家族**: {family}",
              f"- **AST 指纹**: `{ast_hash}`",
              f"- **实现类型**: {evidence_grade['implementation_type']}",
              f"- **证据等级**: {evidence_grade['evidence_level']}",
              f"- **等级上限原因**: {'；'.join(evidence_grade['grade_cap_reasons']) or '无硬上限触发'}",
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



@_provider_locked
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


@_provider_locked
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
        "remember_key": p.get("credential_storage") == CREDENTIAL_STORAGE,
        "credential_storage": p.get("credential_storage") or "session_only",
        "key_tail": key[-4:] if key else "",
        "active": Handler.llm_settings.get("provider") == name,
    }


@_provider_locked
def _all_providers_public() -> list[dict]:
    reg = _load_providers()
    out = [_provider_public(n, p) for n, p in reg.items()]
    out.sort(key=lambda x: (not x["active"], x["name"]))
    return out


def _restore_provider_credentials(registry: dict) -> int:
    """Restore only explicitly opted-in providers; never log credential data."""
    restored = 0
    for name, p in registry.items():
        if p.get("credential_storage") != CREDENTIAL_STORAGE:
            continue
        try:
            key = load_provider_key(name, normalize_base_url(p.get("base_url", "")))
        except (ValueError, OSError):
            continue
        if key:
            _PROVIDER_KEYS[name] = key
            restored += 1
    return restored


@_provider_locked
def _activate_provider(name: str) -> dict | None:
    """激活命名 provider: 同步 llm_settings + llm_key + 清模型缓存。

    返回该 provider 的公开视图; 名称不存在返回 None。active 标志只保留一处。
    """
    reg = _load_providers()
    p = reg.get(name)
    if p is None:
        return None
    p["base_url"] = normalize_base_url(p.get("base_url") or "https://api.deepseek.com")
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


@_provider_locked
def _upsert_provider(body: dict) -> dict:
    """新增/更新命名 provider。name 必填; api_key 缺省时保留旧值(编辑场景)。"""
    name = str(body.get("name", "")).strip()
    if not name:
        raise ValueError("provider name 必填")
    if "remember_key" in body and not isinstance(body["remember_key"], bool):
        raise ValueError("remember_key 须为布尔值")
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
    p.pop("api_key", None)
    p.setdefault("base_url", "https://api.deepseek.com")
    p.setdefault("model", "deepseek-chat")
    p["model"] = model_id(p["model"])
    p["base_url"] = normalize_base_url(p["base_url"])
    if not p["model"]:
        raise ValueError("默认模型不能为空")
    from urllib.parse import urlsplit
    old_url, new_url = urlsplit(old.get("base_url", "")), urlsplit(p["base_url"])
    endpoint_changed = bool(old_url.netloc and
                            normalize_base_url(old.get("base_url", "")) != p["base_url"])
    if endpoint_changed:
        # Credentials are bound to the complete base endpoint, including its path.
        if old.get("credential_storage") == CREDENTIAL_STORAGE:
            delete_provider_key(name, normalize_base_url(old["base_url"]))
        _PROVIDER_KEYS.pop(name, None)
        p.pop("credential_storage", None)
    key = str(body.get("api_key") or "").strip() or _PROVIDER_KEYS.get(name, "")
    remember = body.get("remember_key", p.get("credential_storage") == CREDENTIAL_STORAGE)
    if remember:
        if not key:
            raise ValueError("请提供 API key 后保存到 Windows 凭据管理器")
        store_provider_key(name, p["base_url"], key)
        p["credential_storage"] = CREDENTIAL_STORAGE
    elif p.get("credential_storage") == CREDENTIAL_STORAGE:
        delete_provider_key(name, p["base_url"])
        p.pop("credential_storage", None)
    if key:
        _PROVIDER_KEYS[name] = key
    reg[name] = p
    _save_providers(reg)
    if (body.get("activate") or body.get("active")
            or Handler.llm_settings.get("provider") == name):
        _activate_provider(name)
    return p


@_provider_locked
def _delete_provider(name: str) -> bool:
    reg = _load_providers()
    if name not in reg:
        return False
    if reg[name].get("credential_storage") == CREDENTIAL_STORAGE:
        delete_provider_key(name, normalize_base_url(reg[name]["base_url"]))
    del reg[name]
    _save_providers(reg)
    _PROVIDER_KEYS.pop(name, None)
    if Handler.llm_settings.get("provider") == name:
        Handler.llm_settings.update(provider="", endpoint="", model="", models=[], has_key=False)
        Handler.llm_key = ""
        Handler._models_cache.update(at=0, models=None, source="")
    return True


@_provider_locked
def _update_llm_settings(body: dict) -> dict:
    """Compatibility endpoint uses the same registry instead of a second config."""
    name = str(body.get("provider") or Handler.llm_settings.get("provider") or "custom").strip()
    reg = _load_providers()
    fields = {"name": name, "activate": True}
    for source, target in (("endpoint", "base_url"), ("model", "model"),
                           ("temperature", "temperature"), ("models", "models"),
                           ("apiKey", "api_key"), ("remember_key", "remember_key")):
        if source in body:
            fields[target] = body[source]
    if name not in reg and name == Handler.llm_settings.get("provider"):
        fields.setdefault("base_url", Handler.llm_settings.get("endpoint"))
        fields.setdefault("model", Handler.llm_settings.get("model"))
        fields.setdefault("api_key", Handler.llm_key)
    _upsert_provider(fields)
    if "rag_strict" in body:
        Handler.llm_settings["rag_strict"] = bool(body["rag_strict"])
    return _llm_snapshot()


def _test_llm_connection(expected: dict | None = None) -> dict:
    s = _llm_snapshot()
    if expected is not None and not isinstance(expected, dict):
        return {"ok": False, "error": "测试配置须为对象"}
    expected = expected or {}
    if any(k in expected and expected[k] != s.get(k) for k in ("provider", "endpoint", "model")):
        return {"ok": False, "error": "当前配置已变化，请刷新设置后重试", "stale": True}
    try:
        selected = for_model(s, expected.get('testModel'))
    except ValueError as exc:
        return {'ok': False, 'error': str(exc)}
    out = probe_connection(selected, s["api_key"])
    with _PROVIDER_LOCK:
        if s != _llm_snapshot():
            out.update(ok=False, stale=True, error="测试期间配置已变化，请重新测试当前连接")
        elif out.get("ok"):
            ids = list(dict.fromkeys([s["model"], selected["model"]] + out.get("models", []) + (s.get("models") or [])))
            Handler._models_cache.update(at=time.time(), models=ids,
                                         source="真实对话已验证；模型列表仅供选择")
    return out


def _bind_bai_startup_key(registry: dict, key: str) -> None:
    """A BAI credential must never be attached to a different provider host."""
    from urllib.parse import urlsplit
    if key:
        for name, p in registry.items():
            if urlsplit(p.get("base_url", "")).hostname == "api.b.ai":
                _PROVIDER_KEYS[name] = key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT_DEFAULT)
    ap.add_argument("--no-dashboard", action="store_true", help="do not start or inspect the optional dashboard")
    ap.add_argument("--disable-schedulers", action="store_true",
                    help="serve the workspace API without starting recurring schedulers")
    ap.add_argument("--proxy", default="", help="出网代理, 如 http://127.0.0.1:7897 "
                      "(不设则直连; 影响 LLM API 与 arxiv 论文爬取)")
    ap.add_argument("--key", default="", help="BAI/OpenAI 兼容 API Key(评委自备; "
                      "也可设环境变量 BAI_API_KEY)")
    ap.add_argument("--key-file", default="", help="从文件读 key(每行 KEY=VALUE, 取 BAI_API_KEY)")
    args = ap.parse_args()
    if args.proxy:
        os.environ["HTTPS_PROXY"] = os.environ["HTTP_PROXY"] = args.proxy
        print(f"[NET] 出网代理: {args.proxy} (LLM API + arxiv 爬取均走此代理)")
    from certalpha.build_identity import startup
    Handler.startup_files = {}
    Handler.build_identity = startup(PKG_ROOT, DIST_DIR, Handler.startup_files)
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
            print("[LLM] 已从 Hermes 环境自动加载 BAI API Key(进程内存, 不落盘)")
    # 启动时恢复上次激活的 provider(注册表优先)
    reg = _load_providers()
    restored_count = _restore_provider_credentials(reg)
    if restored_count:
        print(f"[LLM] 已从 Windows 凭据管理器恢复 {restored_count} 个 provider")
    if not (args.key or args.key_file):
        _bind_bai_startup_key(reg, startup_key)
    active = next((n for n, p in reg.items() if p.get("active")), None)
    if active:
        # providers.json 只保存非密钥元数据。启动参数/环境文件读取到的 key
        # 必须先绑定到当前激活 provider，否则 _activate_provider 会把它清空。
        if startup_key and (args.key or args.key_file):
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
    # ── 自动启动全市场账户收益仪表盘 (端口 8610) ──────────────────
    if not args.no_dashboard:
        try:
            dashboard_dir = PKG_ROOT / "scripts" / "simulation_dashboard"
            dashboard_app = dashboard_dir / "app.py"
            dashboard_state = PKG_ROOT / "certalpha_runs" / "simulation_dashboard"
            dashboard_pid_file = dashboard_state / "service.pid"
            dashboard_state.mkdir(parents=True, exist_ok=True)
            already_running = False
            try:
                with socket.create_connection(("127.0.0.1", 8610), timeout=1):
                    try:
                        dashboard_pid = int(dashboard_pid_file.read_text(encoding="utf-8").strip())
                        from certalpha.evaluation_access import _pid_alive
                        if not _pid_alive(dashboard_pid):
                            raise ValueError("图表服务进程不存在")
                        local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                        with local.open("http://127.0.0.1:8610/_stcore/health", timeout=2) as response:
                            already_running = response.read().strip() == b"ok"
                    except (OSError, ValueError, urllib.error.URLError):
                        pass
                    if not already_running:
                        print("[Streamlit] 端口 8610 已被其他服务占用；未启动错误图表。")
            except OSError:
                if dashboard_app.is_file():
                    venv_python = PKG_ROOT / ".venv" / "Scripts" / "python.exe"
                    if not venv_python.is_file():
                        venv_python = Path(sys.executable)
                    env = os.environ.copy()
                    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                              "NO_PROXY", "no_proxy"):
                        env.pop(k, None)
                    log_path = dashboard_state / "service.stdout.log"
                    error_path = dashboard_state / "service.stderr.log"
                    arguments = [
                        str(venv_python), "-m", "streamlit", "run", str(dashboard_app),
                        "--server.port=8610", "--server.address=127.0.0.1",
                        "--server.headless=true", "--browser.gatherUsageStats=false",
                        "--theme.base=light", "--theme.light.primaryColor=#216653",
                        "--theme.light.backgroundColor=#FFFFFF",
                        "--theme.light.secondaryBackgroundColor=#EBF0EA",
                        "--theme.light.textColor=#20352C",
                        "--theme.dark.primaryColor=#B5A9FA",
                        "--theme.dark.backgroundColor=#12151D",
                        "--theme.dark.secondaryBackgroundColor=#171B26",
                        "--theme.dark.textColor=#E6E8EF",
                    ]
                    with log_path.open("w", encoding="utf-8") as stdout, error_path.open("w", encoding="utf-8") as stderr:
                        dashboard_proc = subprocess.Popen(
                            arguments, cwd=str(PKG_ROOT), env=env, stdout=stdout, stderr=stderr,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    dashboard_pid_file.write_text(str(dashboard_proc.pid), encoding="utf-8")
                    print(f"[Streamlit] 全市场账户图表启动中 → http://127.0.0.1:8610 (PID={dashboard_proc.pid})")
                else:
                    print(f"[Streamlit] 图表入口不存在: {dashboard_app}")
            if already_running:
                print("[Streamlit] 全市场账户图表已运行 → http://127.0.0.1:8610")
        except Exception as exc:
            print(f"[Streamlit] 全市场账户图表启动失败(非致命): {exc}")
    # ─────────────────────────────────────────────────────────────
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    _warm_chat_once()
    threading.Thread(target=_warm_rag_provenance, name="rag-warm", daemon=True).start()
    market_scheduler = None
    paper_auto = None
    forward_stop = None
    if not args.disable_schedulers:
        from certalpha.history_forward_validation import start_auto_advance
        forward_stop = start_auto_advance(WORKDIR)
        from certalpha.market_scheduler import MarketScheduler
        market_scheduler = MarketScheduler(PKG_ROOT)
        market_scheduler.start()
        # 收盘后自动推进所有观察中的模拟账户；拒绝原因写入状态文件供页面展示。
        from certalpha.paper_auto_advance import PaperAdvanceScheduler
        paper_auto = PaperAdvanceScheduler()
        paper_auto.start()
    else:
        from certalpha.paper_auto_advance import mark_disabled
        mark_disabled("服务以 --disable-schedulers 启动，自动推进未启用")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if paper_auto is not None:
            paper_auto.stop()
        if forward_stop is not None:
            forward_stop.set()
        if market_scheduler is not None:
            market_scheduler.stop()
        httpd.server_close()


# ResearchRunner 辅助标签(避免模板里散落三元)
def _mode_label(self) -> str:
    return "既有 Python 脚本" if self.mode == "python_script" else "离线内置演示回退"


ResearchRunner.executionModeLabel = _mode_label  # type: ignore[attr-defined]

if __name__ == "__main__":
    main()
