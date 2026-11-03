"""
实验协议 (Experiment Protocol) — 结构化失败实验管理
====================================================
三步纪律:
  1. 实验便签: 每次因子挖掘前强制记录 操作类型/假设/改动/预期
  2. 单点假设: 自动检测本轮改了哪些变量, >1 维变化即警告
  3. 自动回滚: 维护最优配置 (best known config), 失败/退化时一键恢复
"""
from __future__ import annotations

import os
import tempfile
import hashlib
import math
import json
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 协议状态文件 (certalpha_runs/experiment_protocol.json)
# { "last": {factor}, "best": {factor, metrics, run_id, icir_score},
#   "notes": [{run_id, timestamp, operation, hypothesis, changes, expected,
#              actual, status, icir}] }
# ---------------------------------------------------------------------------
STATE_FILE = "experiment_protocol.json"

OPERATION_TYPES = [
    "新因子假设", "参数/窗口调整", "股票池切换",
    "数据源切换", "表达式结构重写", "时间区间调整", "其他",
]

TRACKED_VARS = ["expression", "universe", "data_source", "family",
                "start_date", "end_date"]


def _state_path(workdir: str | Path) -> Path:
    return Path(workdir) / STATE_FILE


def load_state(workdir: str | Path = "certalpha_runs") -> dict:
    p = _state_path(workdir)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"last": None, "best": None, "notes": []}


def save_state(state: dict, workdir: str | Path = "certalpha_runs") -> None:
    target = _state_path(workdir)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent,
                                     prefix=target.name, suffix=".tmp", delete=False) as fh:
        json.dump(state, fh, ensure_ascii=False, indent=1)
        tmp = fh.name
    os.replace(tmp, target)


def detect_variable_changes(prev: dict | None, curr: dict) -> dict:
    """对比上一轮与本轮, 返回 {changed: [{var,old,new}], n_changed, warnings}"""
    if not prev:
        return {"changed": [], "n_changed": 0, "warnings": []}
    changed = []
    for var in TRACKED_VARS:
        old = prev.get(var, "")
        new = curr.get(var, "")
        if old != new and (old or new):
            changed.append({"var": var, "old": old, "new": new})
    n = len(changed)
    warnings = []
    if n > 1:
        vars_list = ", ".join(c["var"] for c in changed)
        warnings.append(
            f"本轮改动了 {n} 个变量 ({vars_list}); "
            f"建议每次只改一个变量以便归因")
    elif n == 1:
        warnings.append(f"单点修改: {changed[0]['var']} → {changed[0]['new']}")
    return {"changed": changed, "n_changed": n, "warnings": warnings}


def _icir_score(metrics: dict | None) -> float:
    for key in ("icir", "ICIR", "rankic", "rankIC"):
        try:
            value = float((metrics or {}).get(key))
            if math.isfinite(value):
                return abs(value) if key in ("rankic", "rankIC") else value
        except (TypeError, ValueError):
            continue
    return -999.0


def comparison_scope(run_rec: dict) -> dict:
    result = run_rec.get("result") or {}
    fp = result.get("fingerprints") or {}
    factor = run_rec.get("factor") or {}
    dates = run_rec.get("dateRange") or {}
    return {
        "protocol": result.get("protocol_hash") or fp.get("protocol", ""),
        "data": fp.get("data", ""), "code": fp.get("code", ""),
        "universe": factor.get("universe", ""),
        "data_source": factor.get("data_source", ""),
        "start": dates.get("start") or factor.get("start_date", ""),
        "end": dates.get("end") or factor.get("end_date", ""),
        "kind": run_rec.get("kind", ""),
        "metric_basis": "icir" if any(k in (result.get("metrics") or {}) and isinstance(result["metrics"][k], (float,int)) and math.isfinite(result["metrics"][k]) for k in ("icir", "ICIR")) else "abs_rankic",
        "declared_context": result.get("research_memory") or run_rec.get("research_memory") or {},
    }


def comparison_key(run_rec: dict) -> str | None:
    scope = comparison_scope(run_rec)
    if any(v in (None, "") for v in scope.values()):
        return None  # Legacy records remain evidence, never comparable bests.
    return hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()


def update_best(run_rec: dict, state: dict) -> bool:
    """Exploration bests are scoped; confirmation outcomes are archived separately."""
    result = run_rec.get("result") or {}
    state.setdefault("research_candidates", {})[run_rec.get("runId", "")] = {
        "status": run_rec.get("status"), "scope": comparison_scope(run_rec),
        "context_status": "complete" if comparison_key(run_rec) else "待补全"}
    key = comparison_key(run_rec)
    state["active_protocol"] = key
    state["best"] = None
    if key is None:
        state["comparison_warning"] = "实验条件待补全，未参与最佳配置比较"
        return False
    state.pop("comparison_warning", None)
    result = run_rec.get("result") or {}
    metrics = result.get("metrics") or {}
    # Never feed a confirmation winner into exploration rollback.
    if run_rec.get("kind") != "prescreen":
        if (run_rec.get("kind") == "confirm" and run_rec.get("status") == "success"
                and metrics.get("holdout_passed") is True and metrics.get("pool_admitted") is True):
            state.setdefault("certified_records", {})[run_rec.get("runId", "")] = {
                "scope": comparison_scope(run_rec), "run_id": run_rec.get("runId"),
                "status": "certified_by_existing_gates"}
        return False
    bests = state.setdefault("best_by_protocol", {})
    state["best"] = bests.get(key)
    score = _icir_score(metrics)
    if run_rec.get("status") != "success" or score == -999.0:
        return False
    if state["best"] and score <= _icir_score(state["best"].get("metrics")):
        return False
    bests[key] = {
        "factor": dict(run_rec.get("factor") or {}), "metrics": dict(metrics),
        "run_id": run_rec.get("runId", ""), "icir_score": score,
        "scope": comparison_scope(run_rec), "comparison_key": key,
        "status": "exploration_only", "source_status": "success",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    state["best"] = bests[key]
    return True


def make_rollback_config(state: dict, protocol_key: str | None = None) -> dict | None:
    """返回最优配置 (用于前端一键恢复编辑器)"""
    key = protocol_key or state.get("active_protocol")
    best = (state.get("best_by_protocol") or {}).get(key)
    if not best or best.get("source_status") != "success":
        return None
    factor = best.get("factor") or {}
    metrics = best.get("metrics") or {}
    return {
        "comparison_key": key,
        "status": "exploration_only",
        "name": factor.get("name", "最优版本"),
        "expression": factor.get("expression", ""),
        "family": factor.get("family", ""),
        "hypothesis": factor.get("hypothesis", ""),
        "mechanism": factor.get("mechanism", ""),
        "data_source": factor.get("data_source", "static"),
        "universe": factor.get("universe", "hs300"),
        "start_date": (best.get("scope") or {}).get("start", factor.get("start_date", "")),
        "end_date": (best.get("scope") or {}).get("end", factor.get("end_date", "")),
        "icir": _icir_score(metrics),
        "run_id": best.get("run_id", ""),
    }


def record_note(run_id: str, factor: dict, experiment: dict | None,
                result: dict | None, state: dict) -> None:
    """记录实验便签到 notes 列表 (最新在前)"""
    exp = experiment or {}
    entry = {
        "run_id": run_id,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "operation": exp.get("operation") or "自动",
        "hypothesis": exp.get("hypothesis") or factor.get("hypothesis") or "",
        "changes": exp.get("changes", []),
        "expected": exp.get("expected") or "",
        "actual": (result or {}).get("reason", "") or "",
        "status": (result or {}).get("status", "") or "",
        "icir": _icir_score((result or {}).get("metrics") or {}),
        "fingerprints": (result or {}).get("fingerprints", {}),
        "scope": comparison_scope({"factor": factor, "result": result or {}}),
        "context_status": "待补全" if not (result or {}).get("research_memory") else "declared",
        "research_memory": (result or {}).get("research_memory", {}),
    }
    state.setdefault("notes", []).insert(0, entry)
    state["last"] = dict(factor)
    state["notes"] = state["notes"][:200]


def needs_rollback(run_rec: dict, state: dict) -> bool:
    key = comparison_key(run_rec)
    if not key or run_rec.get("kind") != "prescreen":
        return False
    best = (state.get("best_by_protocol") or {}).get(key)
    if not best:
        return False
    if run_rec.get("status") in ("failed", "duplicate"):
        return True
    score = _icir_score((run_rec.get("result") or {}).get("metrics"))
    best_score = _icir_score(best.get("metrics"))
    return score != -999.0 and best_score > 0 and score < best_score * 0.5
