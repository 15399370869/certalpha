"""研究记忆索引：通用规则与带条件的探索观察分开保存。

确认/终审结果和缺少实验条件的旧记录只进入隔离计数，不进入生成提示词。
历史状态或家族通过率不能自动升级为设计原则。
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .reference_policy import WS_PROTOCOL_VERSION, complete_attribution, current_policy, denial

SCHEMA_VERSION = 3
PROFILE_FILE = "knowledge_profile.json"
_SAFE_RUN_ID = re.compile(r"[A-Za-z0-9_-]+\Z")

# 来源为明确要求或当前代码合同，绝不从实验胜负中归纳。
GENERAL_RULES = [
    {"category": "user_requirement", "text":
     "IC、收益、换手等观察须附指标区间、股票池、协议和代码/数据版本；"
     "不能把局部失败写成机制无效或家族生成优先级。",
     "source": "用户要求 2026-10-15"},
    {"category": "fields", "text":
     "因子表达式的字段以当前编译白名单为准；当前提示词的日线字段为 "
     "close/volume/high/low/open/amount。",
     "source": "certalpha/llm_adapter.py::_SYSTEM_PROMPT_RAW"},
    {"category": "syntax", "text":
     "表达式需通过当前 DSL 编译与校验；窗口、算子和嵌套边界以当前代码为准。",
     "source": "certalpha/llm_adapter.py::_SYSTEM_PROMPT_RAW"},
    {"category": "timing", "text":
     "正式确认采用 next_open 标签口径并执行前视检测；具体口径以运行协议版本为准。",
     "source": "certalpha/orchestrator.py"},
]


def _str(value: object) -> str:
    return str(value).strip() if value is not None else ""


def _snapshot_bytes(row, history_path):
    run_id = _str(row.get("runId"))
    if not _SAFE_RUN_ID.fullmatch(run_id):
        return {}, b""
    path = history_path.parent / run_id / "report_snapshot.json"
    try:
        raw = path.read_bytes()
        snap = json.loads(raw)
        if isinstance(snap, dict) and snap.get("runId") == run_id:
            return snap, raw
    except (OSError, ValueError, RecursionError):
        pass
    return {}, b""


def _snapshot(row: dict, history_path: Path) -> dict:
    return _snapshot_bytes(row, history_path)[0]


def _scope(row: dict, snap: dict, *, for_prompt=False) -> tuple[dict, list[str]]:
    factor = row.get("factor") or {}
    data = snap.get("data") or {}
    fingerprints = snap.get("fingerprints") or {}
    date_range = row.get("dateRange") or {}
    declared = row.get("research_memory") or snap.get("research_memory") or {}
    metric_interval = declared.get("metric_interval") or {}
    context = {
        "data_start": _str(data.get("start") or date_range.get("start") or factor.get("start_date")),
        "data_end": _str(data.get("end") or date_range.get("end") or factor.get("end_date")),
        "label_available": _str(declared.get("label_available")),
        "metric_start": _str(metric_interval.get("start")),
        "metric_end": _str(metric_interval.get("end")),
        "universe": _str(data.get("universe") or row.get("data_universe") or factor.get("universe")),
        "data_source": _str(data.get("source") or factor.get("data_source")),
        "protocol_name": _str(row.get("protocol_name") or fingerprints.get("protocol_name")),
        "protocol_version": _str(row.get("protocol_version") or fingerprints.get("protocol_version")),
        "protocol_hash": _str(row.get("protocol_hash") or fingerprints.get("protocol")),
        "code_version": _str(row.get("code_hash") or fingerprints.get("code")),
        "data_version": _str(row.get("data_hash") or fingerprints.get("data")),
        "cost_assumption": None if for_prompt else declared.get("cost_assumption"),
        "phase": _str(declared.get("phase")),
        "exploration_cutoff": _str(declared.get("exploration_cutoff")),
        "holdout_touched": declared.get("holdout_touched"),
        "feedback_allowed": declared.get("feedback_allowed"),
    }
    # New IC-only receipts can reference a separately validated execution journal.
    # This never unlocks an unscoped observation or adds return metrics to its IC window.
    if (declared.get("metric_keys")==["rankic","icir"] and declared.get("comparison")
            and (not for_prompt or fingerprints.get("protocol_version") == WS_PROTOCOL_VERSION)):
        execution=snap.get("portfolio_execution") or {}
        journal=execution.get("trade_journal") or {}
        if execution.get("status")=="COMPUTED" and journal.get("complete") is True:
            from .trade_journal import validate_journal
            try:
                validate_journal(journal)
                cost=(journal.get("identity") or {}).get("cost_hash")
                if cost:
                    context["cost_assumption"]={"execution_protocol":execution["protocol_ref"],
                        "cost_hash":cost,"journal_sha256":journal["sha256"]}
            except (ValueError,KeyError,TypeError):
                pass
    required = ("data_start", "data_end", "metric_start", "metric_end", "universe", "data_source",
                "protocol_name", "protocol_version", "protocol_hash",
                "code_version", "data_version")
    missing = [field for field in required if not context[field]]
    if not missing and not (context["data_start"] <= context["metric_start"]
                            <= context["metric_end"] <= context["data_end"]):
        missing.append("valid_metric_interval")
    return context, missing


def feedback_denial(context, missing=(), as_of=None):
    """Shared fail-closed guard at ingestion and each prompt boundary."""
    from datetime import date
    from .holdout import MINING_END
    if missing or not isinstance(context,dict):
        return "MISSING_CONTEXT"
    if (context.get("phase")!="exploration" or context.get("holdout_touched") is not False
            or context.get("feedback_allowed") is not True):
        return "NOT_EXPLORATION"
    try:
        def day(x):
            d = date.fromisoformat(x)
            if d.isoformat()!=x:
                raise ValueError
            return d
        end=day(context.get("metric_end"))
        mature=day(context.get("label_available"))
        cutoff=min(day(context.get("exploration_cutoff")),day(MINING_END))
        if as_of is not None:
            cutoff=min(day(as_of),cutoff)
        if context.get("data_end"):
            cutoff=min(day(context["data_end"]),cutoff)
        if not end<=mature<=cutoff:
            return "LABEL_NOT_MATURE"
    except (ValueError,TypeError):
        return "INVALID_LABEL_DATE"
    return ""


def _feedback_eligible(context, missing, as_of=None):
    return not feedback_denial(context,missing,as_of)


def build_profile(notes_dir: str | None = None,
                  history_path: str = "certalpha_runs/workspace/history.jsonl",
                  cache_dir: str | None = None) -> dict:
    """只把可证明来自探索段的完整观察写入可注入索引。"""
    from certalpha._paths import NOTES_DIR

    notes = Path(notes_dir or NOTES_DIR)
    history = Path(history_path)
    rows = []
    if history.is_file():
        for line in history.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    policy = current_policy()
    observations, quarantined = [], []
    for row in rows:
        if row.get("demo") or row.get("kind") not in ("prescreen", "confirm"):
            continue
        snap, raw = _snapshot_bytes(row, history)
        if not (row.get("metrics") or snap.get("metrics")):
            continue
        try:
            context, missing = _scope(row, snap, for_prompt=True)
        except (KeyError, AttributeError, IndexError, TypeError, ValueError, ArithmeticError):
            quarantined.append({"run_id": _str(row.get("runId")), "reason":"INVALID_SNAPSHOT"})
            continue
        if (row.get("kind") != "prescreen"
                or row.get("status") not in ("success", "rejected")
                or not _feedback_eligible(context, missing)):
            quarantined.append({"run_id": _str(row.get("runId")),
                                "reason": feedback_denial(context,missing) or "not_proven_exploration",
                                "missing": missing})
            continue
        memory=row.get('research_memory') or snap.get('research_memory') or {}
        run_id = _str(row.get("runId"))
        try:
            issue = denial(row, snap, context, policy)
            style_ok = not issue and (memory["comparison"]["source"] != "csmar" or
                complete_attribution(history.parent / run_id / "report_snapshot.json", raw, snap))
        except (KeyError, AttributeError, IndexError, TypeError, ValueError, ArithmeticError):
            issue = "实验材料损坏或不完整"
        if issue:
            quarantined.append(dict(run_id=run_id, reason=issue, comparison=memory.get("comparison"),
                                    label_available=context["label_available"], missing=[]))
            continue
        # The verified interval only covers signed IC. Never import return metrics.
        metrics = {k:snap["metrics"][k] for k in ("rankic","icir")}
        factor = row.get("factor") or {}
        branch = snap.get("branch_feedback") or {}
        branch_info = {}
        if (isinstance(branch,dict) and "paired" in branch and branch.get("schema") == "branch-feedback/v1"
                and branch.get("prompt_allowed") is True and branch.get("child_id") == row.get("runId")
                and isinstance(branch.get("parent_id"),str)):
            from .branch_feedback import compact
            try:
                branch_info["branch_feedback"] = compact(branch)
            except KeyError:
                pass  # Incomplete delta evidence must not suppress independent IC.
        observations.append({
            **branch_info,
            "snapshot_sha256": hashlib.sha256(raw).hexdigest(),
            "attribution_ready": style_ok,
            "run_id": _str(row.get("runId")),
            "name": _str(factor.get("name")), "factor_id": _str(factor.get("id")),
            "finished_at": _str(row.get("finishedAt") or row.get("startedAt")),
            "kind": _str(row.get("kind")),
            "status": _str(row.get("status")),
            "family": _str(factor.get("family")),
            "comparison": memory.get("comparison"), "label_available": memory.get("label_available",""),
            "design": {k:v for k,v in (factor.get('params') or {}).items() if k in ('direction','trading_design')},
            "expression": _str(factor.get("expression")),
            "reason": _str(snap.get("reason"))[:160],
            "metrics": metrics,
            "context": context,
        })
    # A new child cannot reintroduce an archived parent through its delta table.
    accepted = {o["run_id"]:o for o in observations if o["attribution_ready"]}
    for obs in observations:
        branch = obs.get("branch_feedback")
        if not branch:
            continue
        parent = accepted.get(branch["parent_id"])
        if (not parent or not obs["attribution_ready"] or parent["comparison"] != obs["comparison"]
                or parent["expression"] != branch["parent_expression"]
                or obs["expression"] != branch["child_expression"]):
            obs.pop("branch_feedback")
        else:
            obs["parent_label_available"] = parent["label_available"]
    observations.sort(key=lambda item: item["finished_at"], reverse=True)
    return {
        "schema_version": SCHEMA_VERSION,
        "reference_policy": policy,
        "general_rules": GENERAL_RULES,
        "experiment_observations": observations,
        "quarantined_observations": quarantined,
        "n_total_runs": len(rows),
        "n_learning_files": len(list(notes.glob("learning_*.md"))) if notes.is_dir() else 0,
        "n_knowledge_cards": len(list((notes / "knowledge_cards").glob("*.md"))),
    }


def save_profile(profile: dict, cache_dir: str | None = None) -> str:
    from certalpha._paths import DATA_DIR

    base = Path(cache_dir or DATA_DIR)
    base.mkdir(parents=True, exist_ok=True)
    path = base / PROFILE_FILE
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=1), encoding="utf-8")
    return str(path)


def load_profile(cache_dir: str | None = None) -> dict | None:
    from certalpha._paths import DATA_DIR

    try:
        value = json.loads((Path(cache_dir or DATA_DIR) / PROFILE_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    # 老缓存曾把不同区间/协议的结果合并，必须失效。
    return value if _current_profile(value) else None


def _current_profile(profile):
    return (isinstance(profile, dict) and profile.get("schema_version") == SCHEMA_VERSION
            and profile.get("reference_policy") == current_policy())


def _context_text(context: dict) -> str:
    text = (f"指标区间 {context['metric_start']}~{context['metric_end']}；"
            f"数据区间 {context['data_start']}~{context['data_end']}；"
            f"股票池 {context['universe']}；协议 {context['protocol_name']} "
            f"{context['protocol_version']}#{context['protocol_hash'][:12]}；"
            f"代码 {context['code_version'][:12]}；数据版本 {context['data_version'][:12]}")
    if context.get("cost_assumption"):
        text += f"；成本假设 {context['cost_assumption']}"
    return text


def render_profile_text(profile: dict | None, max_chars: int = 3500) -> str:
    if not _current_profile(profile):
        return "(分类记忆未生成或旧版缓存不可用)"
    parts = ["[通用规则（来源为用户要求或代码合同）]"]
    for rule in profile.get("general_rules", []):
        parts.append(f"- {rule['category']}: {rule['text']} [来源: {rule['source']}]")
    parts.append("[带条件的探索观察（仅适用于所列条件）]")
    seen = set()
    rendered = 0
    for obs in profile.get("experiment_observations", []):
        context = obs.get("context") or {}
        required = ("data_start", "data_end", "metric_start", "metric_end", "universe", "data_source",
                    "protocol_name", "protocol_version", "protocol_hash",
                    "code_version", "data_version")
        if (obs.get("kind") != "prescreen"
                or obs.get("status") not in ("success", "rejected")
                or any(not context.get(k) for k in required)
                or obs.get("label_available") != context.get("label_available")
                or not _feedback_eligible(context, [])):
            continue
        key = (obs.get("expression"), json.dumps(context, ensure_ascii=False, sort_keys=True),
               json.dumps(obs.get("metrics"), ensure_ascii=False, sort_keys=True),
               obs.get("status"))
        if key in seen:
            continue
        seen.add(key)
        metric_text = ", ".join(f"{k}={v}" for k, v in obs.get("metrics", {}).items())
        line = (f"- 运行 {obs['run_id']}；{obs['family']}；{obs['kind']}={obs['status']}；"
                f"`{obs['expression']}`；{metric_text}；{_context_text(context)}；"
                f"本次判定: {obs['reason'] or '未记录'}。不得推广到其他区间或协议。")
        if len("\n".join(parts + [line])) > max_chars:
            break
        parts.append(line)
        rendered += 1
    if rendered == 0:
        parts.append("- 暂无经确认可回流的探索观察。")
    parts.append(f"*隔离 {len(profile.get('quarantined_observations', []))} 条旧版、缺条件或非探索记录。*")
    return "\n".join(parts)


def filter_profile_by_query(profile: dict, query: str) -> dict:
    if not profile or profile.get("schema_version") != SCHEMA_VERSION or not query:
        return profile
    words = {
        "reversal": ("reversal", "反转", "拐点", "超跌"),
        "momentum": ("momentum", "动量", "趋势"),
        "lowvol": ("lowvol", "低波", "波动"),
        "volume": ("volume", "成交量", "缩量", "换手"),
        "price_volume": ("price_volume", "量价", "价量"),
        "liquidity": ("liquidity", "流动性"),
        "event": ("event", "事件", "涨停", "复牌"),
    }
    q = query.lower()
    matched = {family for family, aliases in words.items() if any(a in q for a in aliases)}
    if not matched:
        return profile
    result = dict(profile)
    result["experiment_observations"] = [obs for obs in profile["experiment_observations"]
                                         if obs.get("family") in matched]
    return result


def extract_principles(notes_dir: str | None = None,
                       history_path: str = "certalpha_runs/workspace/history.jsonl") -> list[dict]:
    """旧接口保留，但不再把历史胜负提炼为通用设计原则。"""
    return []


def render_principles_text(principles: list[dict], max_chars: int = 1500) -> str:
    return ""


def update_and_render(notes_dir: str | None = None,
                      history_path: str = "certalpha_runs/workspace/history.jsonl") -> str:
    profile = build_profile(notes_dir=notes_dir, history_path=history_path)
    save_profile(profile)
    return render_profile_text(profile)
