"""运行状态机，以及执行、研究、证据三类状态的分离。

设计原则：
- status 保留为旧版 API 兼容字段；execution_state 是权威执行状态。
- 经济性拒绝是“执行成功 + 研究拒绝”，不是系统失败。
- 数据、静态、基础设施失败一律 not_evaluated，不得训练搜索器。
- 状态只能按 ALLOWED_TRANSITIONS 转移；终态不可重启。
- 每次转移追加 state_history，不修改旧事件。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final

STATE_MODEL_VERSION: Final[str] = "1.0"

EXECUTION_STATES = (
    "created", "queued", "running", "succeeded", "static_check_failed",
    "data_error", "infra_error", "timed_out", "cancelled", "interrupted",
)

TERMINAL_EXECUTION_STATES = frozenset({
    "succeeded", "static_check_failed", "data_error", "infra_error",
    "timed_out", "cancelled", "interrupted",
})

ALLOWED_TRANSITIONS = {
    "created": frozenset({"queued", "cancelled"}),
    "queued": frozenset({"running", "cancelled", "interrupted"}),
    "running": frozenset(TERMINAL_EXECUTION_STATES),
    **{state: frozenset() for state in TERMINAL_EXECUTION_STATES},
}

ERROR_CLASSES = (
    "EXPRESSION_COMPILE_FAILED", "LOOKAHEAD_DETECTED", "DATE_RANGE_EMPTY",
    "DATE_RANGE_OUTSIDE_MINING", "UNSUPPORTED_UNIVERSE", "FIELD_NOT_MOUNTED",
    "OUTPUT_ALIGNMENT_FAILED", "INSUFFICIENT_EVALUABLE_ROWS",
    "DATA_LOAD_FAILED", "WORKER_TIMEOUT", "WORKER_EXITED_WITHOUT_RESULT",
    "WORKER_EXCEPTION", "PROVIDER_ERROR", "USER_CANCELLED",
    "SERVICE_RESTARTED",
)

RESEARCH_VERDICTS = (
    "draft", "needs_revision", "prescreen_rejected", "prescreen_passed",
    "confirm_rejected", "confirm_passed", "not_evaluated",
)

EVIDENCE_STATES = (
    "unverified", "locatable", "supported", "contradicted", "insufficient",
)

_ZH = {
    "draft": "已生成／探索性候选",
    "needs_revision": "需修订",
    "prescreen_rejected": "预筛拒绝",
    "prescreen_passed": "预筛通过(未构成正式有效)",
    "confirm_rejected": "确认拒绝",
    "confirm_passed": "确认通过(外样本未检验)",
    "not_evaluated": "未评价",
}


class InvalidStateTransition(ValueError):
    """非法状态跳转。调用方必须显式处理，不能静默改写。"""


@dataclass(frozen=True)
class ExecutionOutcome:
    state: str
    error_class: str = ""
    evaluated: bool = False


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _event(seq: int, source: str | None, target: str, event: str,
           at: str, error_class: str = "", detail: str = "") -> dict:
    row = {
        "seq": int(seq), "from": source, "to": target,
        "event": str(event or "transition"), "at": at,
    }
    if error_class:
        row["error_class"] = str(error_class)
    if detail:
        row["detail"] = str(detail)[:500]
    return row


def initialize_run_state(rec: dict, *, initial: str = "queued",
                         event: str = "submitted", at: str | None = None) -> dict:
    """为新运行建立权威状态。重复初始化仅校验，不追加事件。"""
    if initial not in EXECUTION_STATES:
        raise ValueError(f"unknown execution state: {initial}")
    existing = str(rec.get("execution_state") or "")
    if existing:
        if existing not in EXECUTION_STATES:
            raise ValueError(f"corrupt execution state: {existing}")
        if not isinstance(rec.get("state_history"), list):
            raise ValueError("execution_state exists without state_history")
        return rec
    stamp = at or _now_iso()
    rec["state_model_version"] = STATE_MODEL_VERSION
    rec["execution_state"] = initial
    rec["error_class"] = ""
    rec["evaluated"] = False
    rec["state_history"] = [_event(0, None, initial, event, stamp)]
    return rec


def transition_run_state(rec: dict, target: str, *, event: str,
                         error_class: str = "", detail: str = "",
                         evaluated: bool | None = None,
                         at: str | None = None) -> dict:
    """严格转移 rec 并追加审计事件；同态转移也视为编程错误。"""
    if target not in EXECUTION_STATES:
        raise ValueError(f"unknown execution state: {target}")
    initialize_run_state(rec)
    source = str(rec["execution_state"])
    if target not in ALLOWED_TRANSITIONS[source]:
        raise InvalidStateTransition(
            f"illegal execution transition: {source} -> {target} ({event})")
    if target in {"static_check_failed", "data_error", "infra_error", "timed_out"}:
        if not error_class:
            raise ValueError(f"{target} requires error_class")
    elif error_class:
        raise ValueError(f"error_class is not allowed for terminal state {target}")
    hist = rec.setdefault("state_history", [])
    stamp = at or _now_iso()
    hist.append(_event(len(hist), source, target, event, stamp,
                       error_class=error_class, detail=detail))
    rec["execution_state"] = target
    rec["error_class"] = str(error_class or "")
    if evaluated is None:
        evaluated = target == "succeeded"
    rec["evaluated"] = bool(evaluated)
    rec["state_model_version"] = STATE_MODEL_VERSION
    return rec


def is_terminal(rec_or_state: dict | str) -> bool:
    state = (str(rec_or_state.get("execution_state") or "")
             if isinstance(rec_or_state, dict) else str(rec_or_state))
    return state in TERMINAL_EXECUTION_STATES


def _text_error_class(text: str) -> tuple[str, str]:
    low = str(text or "").lower()
    if "invalid choice" in low and "universe" in low:
        return "data_error", "UNSUPPORTED_UNIVERSE"
    if ("日期无法对齐" in low or ("output" in low and "align" in low)
            or "cannot align" in low):
        return "data_error", "OUTPUT_ALIGNMENT_FAILED"
    if "字段未挂载" in low or "not mounted" in low or "unknown field" in low:
        return "data_error", "FIELD_NOT_MOUNTED"
    if ("区间" in low and "为空" in low) or "date range empty" in low:
        return "data_error", "DATE_RANGE_EMPTY"
    if "封存" in low and ("区间" in low or "挖掘" in low):
        return "data_error", "DATE_RANGE_OUTSIDE_MINING"
    if ("filenotfounderror" in low or "csmar 数据不可用" in low
            or "load_csmar_bundle" in low or "data load" in low):
        return "data_error", "DATA_LOAD_FAILED"
    if "无有效" in low or "insufficient evaluable" in low:
        return "data_error", "INSUFFICIENT_EVALUABLE_ROWS"
    if "表达式编译" in low or "compile" in low or "syntaxerror" in low:
        return "static_check_failed", "EXPRESSION_COMPILE_FAILED"
    if "前视" in low or "lookahead" in low:
        return "static_check_failed", "LOOKAHEAD_DETECTED"
    return "infra_error", "WORKER_EXCEPTION"


def classify_execution_outcome(*, legacy_status: str,
                               result: dict | None = None,
                               stderr: str = "", timed_out: bool = False,
                               cancelled: bool = False) -> ExecutionOutcome:
    """将子进程旧结果转换成严格执行终态。"""
    result = result or {}
    if cancelled or legacy_status == "cancelled":
        return ExecutionOutcome("cancelled", evaluated=False)
    if timed_out or legacy_status in {"timeout", "timed_out"}:
        return ExecutionOutcome("timed_out", "WORKER_TIMEOUT", False)
    explicit = str(result.get("execution_state") or "")
    err = str(result.get("error_class") or "")
    has_evaluated = "evaluated" in result
    evaluated = bool(result.get("evaluated", False))
    if explicit:
        if explicit not in TERMINAL_EXECUTION_STATES:
            return ExecutionOutcome("infra_error", "WORKER_EXCEPTION", False)
        if explicit in {"static_check_failed", "data_error", "infra_error", "timed_out"}:
            return ExecutionOutcome(explicit, err or "WORKER_EXCEPTION", False)
        return ExecutionOutcome(
            explicit, "",
            evaluated if has_evaluated else explicit == "succeeded")
    if legacy_status in {"success", "passed", "rejected", "needs_revision"}:
        return ExecutionOutcome("succeeded", evaluated=True)
    if legacy_status in {"blacklisted", "duplicate", "not_evaluated"}:
        return ExecutionOutcome("succeeded", evaluated=False)
    state, error_class = _text_error_class(
        " ".join([str(result.get("reason") or ""), stderr]))
    return ExecutionOutcome(state, error_class, False)


def derive_research_verdict(rec: dict) -> dict:
    """从运行记录派生研究判定；执行失败永远不产生研究拒绝。"""
    rec = rec or {}
    kind = str(rec.get("kind") or "")
    status = str(rec.get("status") or "")
    execution_state = str(rec.get("execution_state") or "")
    if execution_state and execution_state != "succeeded":
        verdict = "not_evaluated"
    elif rec.get("evaluated") is False and execution_state == "succeeded":
        verdict = "draft" if kind == "ai_generate" and status == "success" else "not_evaluated"
    elif status in ("", "queued", "running", "failed", "cancelled",
                    "interrupted", "timeout", "stopped", "not_evaluated"):
        verdict = "not_evaluated"
    elif status == "needs_revision":
        verdict = "needs_revision"
    elif status in ("duplicate", "blacklisted"):
        verdict = "not_evaluated"
    elif kind == "ai_generate":
        verdict = "draft" if status == "success" else "not_evaluated"
    elif kind == "prescreen":
        verdict = {"success": "prescreen_passed",
                   "rejected": "prescreen_rejected"}.get(status, "not_evaluated")
    elif kind == "confirm":
        verdict = {"success": "confirm_passed", "passed": "confirm_passed",
                   "rejected": "confirm_rejected"}.get(status, "not_evaluated")
    else:
        verdict = "not_evaluated"
    note = ""
    if verdict == "prescreen_passed":
        note = "仅通过快速筛选, 未构成正式有效; 须经人工确认与外样本评估"
    elif verdict == "confirm_passed":
        note = "已过严格确认闸门; 外样本与组合层评估未检验"
    elif verdict == "draft":
        note = "候选已生成, 未经回测, 属探索性研究记录"
    elif status == "duplicate":
        note = "重复执行, 不产生新的研究证据"
    elif execution_state and execution_state != "succeeded":
        suffix = ":" + str(rec.get("error_class")) if rec.get("error_class") else ""
        note = f"执行未成功({execution_state}{suffix}), 未形成研究判定"
    elif status in ("failed", "timeout"):
        note = "执行失败, 未形成研究判定"
    return {
        "verdict": verdict, "zh": _ZH[verdict], "note": note,
        "execution": status, "execution_state": execution_state, "kind": kind,
    }


def assemble_status(rec: dict, evidence_state: str = "unverified") -> dict:
    """三类状态一次性组装，供前端和导出报告同构使用。"""
    rv = derive_research_verdict(rec)
    if evidence_state not in EVIDENCE_STATES:
        evidence_state = "unverified"
    canonical = str(rec.get("execution_state") or rv["execution"])
    legacy_ok = (not rec.get("execution_state")
                 and rv["execution"] in {"success", "passed"})
    return {
        "execution": {
            "state": canonical, "legacy_state": rv["execution"],
            "kind": rv["kind"], "terminal": canonical in TERMINAL_EXECUTION_STATES,
            "ok": canonical == "succeeded" or legacy_ok,
            "evaluated": bool(rec.get("evaluated", False)),
            "error_class": str(rec.get("error_class") or ""),
        },
        "research": {
            "verdict": rv["verdict"], "label": rv["zh"], "note": rv["note"],
        },
        "evidence": {"state": evidence_state},
    }
