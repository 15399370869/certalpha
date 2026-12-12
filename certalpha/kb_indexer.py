"""研究记忆索引：通用规则与带条件的探索观察分开保存。

确认/终审结果和缺少实验条件的旧记录只进入隔离计数，不进入生成提示词。
历史状态或家族通过率不能自动升级为设计原则。
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
import re
from pathlib import Path
from threading import Lock


SCHEMA_VERSION = 4
PROFILE_FILE = "knowledge_profile.json"
_SAFE_RUN_ID = re.compile(r"[A-Za-z0-9_-]+\Z")
_METRICS = ("rankic", "icir", "coverage", "turnover", "dsr", "pbo",
            "sharpe", "max_dd", "plat_total_ret", "plat_ann_ret",
            "plat_sharpe", "plat_max_dd", "plat_win_rate")
_RETURN_METRICS = {"sharpe", "max_dd", "plat_total_ret", "plat_ann_ret",
                   "plat_sharpe", "plat_max_dd", "plat_win_rate"}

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


def _history_file(path=None):
    from ._paths import RUNS_DIR
    return Path(path) if path is not None else Path(RUNS_DIR) / "workspace" / "history.jsonl"


def _history_key(history):
    # A shared notes directory must not mix independent workspace histories.
    return sha256(str(history.resolve()).encode("utf8")).hexdigest()


def history_records(history, only_ids=None):
    """Run IDs are immutable. A second, contradictory row invalidates both."""
    rows, conflicts, total = {}, set(), 0
    if history.is_file():
        with history.open("rb") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(row, dict):
                    continue
                total += 1
                ident = row.get("runId")
                if not isinstance(ident, str) or not _SAFE_RUN_ID.fullmatch(ident):
                    continue
                if only_ids is not None and ident not in only_ids:
                    continue
                if ident in rows and rows[ident] != row:
                    conflicts.add(ident)
                else:
                    rows[ident] = row
    for ident in conflicts:
        del rows[ident]
    return rows, conflicts, total


def _snapshot(row: dict, history_path: Path) -> dict:
    run_id = _str(row.get("runId"))
    if not _SAFE_RUN_ID.fullmatch(run_id):
        return {}
    path = history_path.parent / run_id / "report_snapshot.json"
    try:
        snap = _parse_snapshot(path.read_bytes(), run_id)
        return snap if _receipt_matches(snap, path.parent) else {}
    except OSError:
        return {}


# Cache denials only. Re-read bytes on every request, even if size and mtime
# are unchanged. Neither positive evidence nor raw reports live in this cache.
_DENIALS = {}
_DENIAL_LOCK = Lock()


def _checked_snapshot(row, history):
    if row.get("kind") != "prescreen" or row.get("status") not in ("success", "rejected"):
        return {}, "MISSING_EXPLORATION_RECEIPT"
    path = history.parent / row["runId"] / "report_snapshot.json"
    try:
        raw = path.read_bytes()
    except OSError:
        return {}, "MISSING_EXPLORATION_RECEIPT"
    from .evaluation_protocol import content_hash
    key = (content_hash(row), sha256(raw).digest())
    with _DENIAL_LOCK:
        denial = _DENIALS.get(key)
    if denial:
        return {}, denial
    snap = _parse_snapshot(raw, row["runId"])
    denial = record_denial(row, snap)
    if not denial and not _receipt_matches(snap, path.parent):
        return {}, "INVALID_EXPERIMENT_SNAPSHOT"
    if denial == "NOT_EVALUATED" or (denial in ("RUN_CODE_DRIFT", "RUN_DATA_DRIFT")
                                     and row.get("research_memory")):
        with _DENIAL_LOCK:
            if len(_DENIALS) >= 1024:
                _DENIALS.pop(next(iter(_DENIALS)))
            _DENIALS[key] = denial
    return snap, denial


def _receipt_matches(snap, run_dir):
    """Legacy reports predate this reference. New reports must retain the receipt."""
    if "experiment_snapshot" not in snap:
        return True
    from .experiment_snapshot import RECEIPT, SCHEMA
    ref = snap["experiment_snapshot"]
    try:
        raw = (run_dir / RECEIPT).read_bytes()
        data = json.loads(raw)
        return (isinstance(ref, dict) and isinstance(data, dict)
                and ref.get("schema") == SCHEMA and ref.get("run_id") == snap["runId"]
                and ref.get("receipt_sha256") == sha256(raw).hexdigest()
                and all(data.get(k) == v for k, v in ref.items() if k != "receipt_sha256"))
    except (OSError, ValueError, RecursionError):
        return False


def _parse_snapshot(raw, run_id):
    try:
        snap = json.loads(raw)
        return snap if isinstance(snap, dict) and snap.get("runId") == run_id else {}
    except (ValueError, RecursionError):
        return {}


def _source(value):
    """Only translate display names emitted by the known market loaders."""
    name = _str(value).lower()
    if name == "本地hs300后复权快照(data/exp_data)":
        return "static"
    if re.fullmatch(r"csmar data_csmar/trd_dalyr\((?:zz1000|hs300|a500|all), pit\)", name):
        return "csmar"
    return name


def _valid_shape(item):
    def mapping(obj, key):
        return obj.get(key) is None or isinstance(obj[key], dict)

    if not all(mapping(item, k) for k in ("factor", "data", "research_memory", "fingerprints",
                                            "metrics", "dateRange", "portfolio_execution")):
        return False
    factor = item.get("factor") or {}
    memory = item.get("research_memory") or {}
    if not (mapping(factor, "params") and mapping(memory, "comparison")
            and mapping(memory, "sample") and mapping(memory, "branch_turnover")
            and mapping(item.get("portfolio_execution") or {}, "trade_journal")):
        return False
    params = factor.get("params") or {}
    direction = params.get("direction")
    if direction is not None and (type(direction) not in (int, float) or direction not in (-1, 1)):
        return False
    if not mapping(params, "trading_design") or not isinstance(factor.get("expression", ""), str):
        return False
    if "metric_keys" in memory:
        keys = memory["metric_keys"]
        if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
            return False
    try:
        json.dumps([params.get("trading_design"), memory], allow_nan=False)
    except (ValueError, TypeError):
        return False
    return True


def _mismatch(*values):
    return len({_str(v) for v in values if _str(v)}) > 1


def _protocol_denial(row, snap, sources, pools):
    """The short policy ID, registered protocol and run protocol root are distinct."""
    from .run_fingerprint import SCHEMA, _run_root
    from .evaluation_protocol import ProtocolRegistryError, assert_protocol_binding
    from .prescreen_options import digest

    fp = snap.get("fingerprints") or {}
    binding = snap.get("evaluation_protocol")
    if not binding and not (fp.get("schema") or fp.get("legacy_protocol_short")):
        return ""
    if not isinstance(binding, dict) or not binding:
        return "INVALID_PROTOCOL_BINDING"
    if row.get("evaluation_protocol") is not None and row["evaluation_protocol"] != binding:
        return "INVALID_PROTOCOL_BINDING"
    try:
        assert_protocol_binding(binding, stage="prescreen")
        rt = binding["runtime"]
        if not isinstance(rt, dict):
            return "INVALID_PROTOCOL_BINDING"
        if fp.get("schema") != SCHEMA or fp.get("real_byte_verified") is not True or not all(
                re.fullmatch("[a-f0-9]{64}", str(fp.get(k, ""))) for k in ("code","data","protocol","run")):
            return "INVALID_RUN_FINGERPRINT"
        if fp["run"] != _run_root(fp["code"], fp["data"], fp["protocol"]):
            return "INVALID_RUN_FINGERPRINT"
        if rt.get("code_hash") != fp["code"]:
            return "RUN_CODE_DRIFT"
        if rt.get("data_hash") != fp["data"]:
            return "RUN_DATA_DRIFT"
        source = rt.get("data_source")
        pool = rt.get("universe_id")
        if source == "static" and pool == "hs300":
            pool = "hs300_snapshot"
        if source not in sources or pool not in pools:
            return "INCONSISTENT_DATA_SCOPE"
        memory = row.get("research_memory") or snap.get("research_memory") or {}
        comparison = memory.get("comparison") or {}
        selection = rt.get("prescreen_selection") or {}
        protocol = binding["protocol_hash"]
        short = protocol[:16]
        if selection and not selection["is_default_policy"]:
            short = digest([protocol, selection["policy_hash"]])[:16]
        if (fp.get("legacy_protocol_short") != short
                or (comparison and comparison.get("protocol") != protocol)
                or (comparison and selection and comparison.get("policy") != selection["policy_hash"])):
            return "INCONSISTENT_PROTOCOL"
        interval = memory.get("metric_interval") or {}
        if interval and memory.get("label_available"):
            from datetime import date
            start, end = (date.fromisoformat(rt[k]) for k in ("date_start", "date_end"))
            try:
                first = date.fromisoformat(interval["start"])
                mature = date.fromisoformat(memory["label_available"])
            except (KeyError, ValueError, TypeError):
                return "INVALID_LABEL_DATE"
            if not start <= first <= mature <= end:
                return "INCONSISTENT_PROTOCOL_WINDOW"
    except (ProtocolRegistryError, KeyError, OSError, TypeError, ValueError, AttributeError):
        return "INVALID_PROTOCOL_BINDING"
    return ""


def _consistency_denial(row, snap):
    """Absent legacy fields may be filled from the other receipt, never contradicted."""
    receipts = (row, snap)
    if any("experiment_snapshot" in item for item in receipts):
        ref = snap.get("experiment_snapshot")
        if (not isinstance(ref, dict) or ref != row.get("experiment_snapshot")
                or ref.get("run_id") != row["runId"]
                or ref.get("code_sha256") != (snap.get("fingerprints") or {}).get("code")
                or not all(re.fullmatch("[a-f0-9]{64}", str(ref.get(k, ""))) for k in (
                    "source_sha256", "code_sha256", "runtime_sha256", "environment_sha256", "receipt_sha256"))):
            return "INVALID_EXPERIMENT_SNAPSHOT"
    for name, fp_key, reason in (("code_hash", "code", "INCONSISTENT_CODE_VERSION"),
                                 ("protocol_hash", "legacy_protocol_short", "INCONSISTENT_PROTOCOL"),
                                 ("protocol_name", "protocol_name", "INCONSISTENT_PROTOCOL"),
                                 ("protocol_version", "protocol_version", "INCONSISTENT_PROTOCOL")):
        if _mismatch(*(value for r in receipts for value in
                       (r.get(name), (r.get("fingerprints") or {}).get(fp_key)))):
            return reason
    fp = snap.get("fingerprints") or {}
    if _mismatch((row.get("fingerprints") or {}).get("protocol"), fp.get("protocol")):
        return "INCONSISTENT_PROTOCOL"
    if not fp.get("schema") and _mismatch(row.get("protocol_hash"), fp.get("protocol")):
        return "INCONSISTENT_PROTOCOL"
    first, second = (r.get("factor") or {} for r in receipts)
    if _mismatch(first.get("expression"), second.get("expression")):
        return "INCONSISTENT_EXPRESSION"
    a, b = (f.get("params") or {} for f in (first, second))
    for k in ("direction", "trading_design"):
        if k in a and k in b and a[k] != b[k]:
            return "INCONSISTENT_DESIGN"
    memory = row.get("research_memory") or snap.get("research_memory") or {}
    for k in _METRICS:
        if k not in memory.get("metric_keys", _METRICS):
            continue
        values = [(r.get("metrics") or {}).get(k) for r in receipts]
        for value in values:
            if value is not None and (type(value) not in (int, float) or not -math.inf < value < math.inf):
                return "INVALID_METRIC"
        if None not in values and values[0] != values[1]:
            return "INCONSISTENT_METRIC"
    return ""


def record_denial(row, snap):
    """Cross-check both receipts before deriving a context or reading raw metrics."""
    if not (isinstance(row, dict) and isinstance(snap, dict) and row.get("runId")
            and snap.get("runId") == row["runId"] and row.get("kind") == "prescreen"
            and row.get("status") in ("success", "rejected")):
        return "MISSING_EXPLORATION_RECEIPT"
    if not any(item.get("evaluated") is True for item in (row, snap)):
        return "NOT_EVALUATED"
    sources, pools, versions = set(), set(), set()
    for item in (row, snap):
        if item.get("demo"):
            return "DEMO"
        if item.get("evaluation_only"):
            return "EVALUATION_ONLY"
        if (item.get("evaluated", True) is not True
                or item.get("execution_state") not in (None, "", "succeeded")):
            return "NOT_EVALUATED"
        if (item.get("kind", "prescreen") != "prescreen"
                or item.get("track") not in (None, "", "exploratory")
                or item.get("status", row["status"]) != row["status"]):
            return "NOT_EXPLORATION"
        if (item.get("evidence_state") not in (None, "", "exploratory")
                or item.get("sealed_result_sha256") or item.get("read_only")):
            return "NOT_EXPLORATION"
        if not _valid_shape(item):
            return "INVALID_RECEIPT"
        factor, data = item.get("factor") or {}, item.get("data") or {}
        memory = item.get("research_memory") or {}
        fingerprints = item.get("fingerprints") or {}
        if not isinstance(memory.get("metric_interval", {}), dict):
            return "INVALID_METRIC_INTERVAL"
        comparison = memory.get("comparison") or {}
        sources.update(_source(x) for x in (item.get("data_source"), data.get("source"),
                                             factor.get("data_source"), memory.get("data_source"),
                                             comparison.get("source")) if _str(x))
        versions.update(_str(x) for x in (item.get("data_hash"), fingerprints.get("data")) if _str(x))
        pools.update(_str(x) for x in (data.get("universe"), item.get("data_universe"),
                                       factor.get("universe"), comparison.get("universe")) if _str(x))
        if _source(data.get("source")) == "csmar" and "(" in _str(data.get("source")):
            pools.add(data["source"].split("(")[1].split(",")[0].lower())
    if len(versions) > 1:
        return "INCONSISTENT_DATA_VERSION"
    if (len(sources) != 1 or len(pools) != 1 or not sources <= {"static","csmar"}
            or (sources == {"static"} and pools != {"hs300_snapshot"})):
        return "INCONSISTENT_DATA_SCOPE"
    if (row.get("research_memory") is not None and snap.get("research_memory") is not None
            and row["research_memory"] != snap["research_memory"]):
        return "INCONSISTENT_RESEARCH_MEMORY"
    return _consistency_denial(row, snap) or _protocol_denial(row, snap, sources, pools)


def observation_eligible(obs, as_of=None):
    """Check the stored provenance again before rendering or case selection."""
    if not isinstance(obs, dict):
        return False
    ctx = obs.get("context") or {}
    comparison = obs.get("comparison") or {}
    if not isinstance(ctx,dict) or not isinstance(comparison,dict):
        return False
    if (obs.get("demo") or obs.get("evaluation_only") or obs.get("evaluated") is not True
            or obs.get("execution_state") not in (None, "", "succeeded")
            or obs.get("data_source", ctx.get("data_source")) != ctx.get("data_source")
            or obs.get("kind","prescreen") != "prescreen"
            or obs.get("status") not in ("success","rejected")
            or not obs.get("run_id") or obs.get("label_available") != ctx.get("label_available")):
        return False
    if comparison and (comparison.get("source") != ctx.get("data_source")
                       or comparison.get("universe") != ctx.get("universe")):
        return False
    return _feedback_eligible(ctx, [], as_of)


def _scope(row: dict, snap: dict) -> tuple[dict, list[str]]:
    factor = row.get("factor") or {}
    data = snap.get("data") or {}
    fingerprints = snap.get("fingerprints") or {}
    date_range = row.get("dateRange") or {}
    declared = row.get("research_memory") or snap.get("research_memory") or {}
    metric_interval = declared.get("metric_interval") or {}
    context = {
        "data_start": _str(data.get("start") or date_range.get("start") or factor.get("start_date")),
        "data_end": _str(data.get("end") or date_range.get("end") or factor.get("end_date")),
        "label_available": declared.get("label_available"),
        "metric_start": _str(metric_interval.get("start")),
        "metric_end": _str(metric_interval.get("end")),
        "universe": _str(data.get("universe") or row.get("data_universe") or factor.get("universe")),
        "data_source": _source(data.get("source") or factor.get("data_source")),
        "protocol_name": _str(row.get("protocol_name") or fingerprints.get("protocol_name")),
        "protocol_version": _str(row.get("protocol_version") or fingerprints.get("protocol_version")),
        "protocol_hash": _str(row.get("protocol_hash") or fingerprints.get("protocol")),
        "code_version": _str(row.get("code_hash") or fingerprints.get("code")),
        "data_version": _str(row.get("data_hash") or fingerprints.get("data")),
        "cost_assumption": declared.get("cost_assumption"),
        "phase": _str(declared.get("phase")),
        "exploration_cutoff": _str(declared.get("exploration_cutoff")),
        "holdout_touched": declared.get("holdout_touched"),
        "feedback_allowed": declared.get("feedback_allowed"),
    }
    # New IC-only receipts can reference a separately validated execution journal.
    # This never unlocks an unscoped observation or adds return metrics to its IC window.
    if declared.get("metric_keys")==["rankic","icir"] and declared.get("comparison"):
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
    missing = [field for field in required
               if context[field].lower() in {"", "unknown", "unverified", "none", "待补全"}]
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
    if (context.get("demo") or context.get("evaluation_only") or context.get("evaluated", True) is not True
            or context.get("phase")!="exploration" or context.get("holdout_touched") is not False
            or context.get("feedback_allowed") is not True):
        return "NOT_EXPLORATION"
    try:
        def day(x):
            d = date.fromisoformat(x)
            if d.isoformat()!=x:
                raise ValueError
            return d
        if context.get("label_available") in (None, ""):
            return "MISSING_LABEL_DATE"
        end=day(context.get("metric_end"))
        start = day(context["metric_start"]) if context.get("metric_start") else end
        if start > end or (context.get("data_start") and day(context["data_start"]) > start):
            return "INVALID_METRIC_INTERVAL"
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


def _day_in_scope(value, cutoff):
    from datetime import date
    try:
        return date.fromisoformat(value).isoformat() == value and value <= cutoff
    except (TypeError, ValueError):
        return False


def build_profile(notes_dir: str | None = None, history_path: str | None = None,
                  cache_dir: str | None = None, *, only_ids=None, diagnostic_scope=None) -> dict:
    """只把可证明来自探索段的完整观察写入可注入索引。"""
    from certalpha._paths import NOTES_DIR

    notes = Path(notes_dir or NOTES_DIR)
    history = _history_file(history_path)
    rows, conflicts, total = history_records(history, only_ids)
    observations = []
    exclusions = {}
    quarantined = [dict(run_id=ident, reason="CONFLICTING_HISTORY", missing=[])
                   for ident in sorted(conflicts)]
    for row in rows.values():
        if row.get("kind") not in ("prescreen", "confirm"):
            continue
        snap, denial = _checked_snapshot(row, history)
        if denial:
            if diagnostic_scope and denial in ("RUN_CODE_DRIFT", "RUN_DATA_DRIFT"):
                key, cutoff = diagnostic_scope
                memory = row.get("research_memory") or snap.get("research_memory") or {}
                if (memory.get("comparison") == key and memory.get("feedback_allowed") is True
                        and memory.get("phase") == "exploration" and memory.get("holdout_touched") is False
                        and _day_in_scope(memory.get("label_available"), cutoff)):
                    exclusions[denial] = exclusions.get(denial, 0) + 1
            quarantined.append({"run_id": _str(row.get("runId")), "reason": denial, "missing":[]})
            continue
        metrics = row.get("metrics") or snap.get("metrics") or {}
        metrics = {key: metrics[key] for key in _METRICS if metrics.get(key) is not None}
        if not metrics:
            continue
        context, missing = _scope(row, snap)
        if not _feedback_eligible(context, missing):
            quarantined.append({"run_id": _str(row.get("runId")),
                                "reason": feedback_denial(context,missing) or "not_proven_exploration",
                                "missing": missing})
            continue
        # 收益必须另有明确成本假设；不从协议名称推断。
        if not context["cost_assumption"]:
            metrics = {key: value for key, value in metrics.items()
                       if key not in _RETURN_METRICS}
        memory=row.get('research_memory') or snap.get('research_memory') or {}
        if 'metric_keys' in memory:
            metrics={k:v for k,v in metrics.items() if k in memory['metric_keys']}
        if not metrics:
            continue
        factor = row.get("factor") or {}
        branch = snap.get("branch_feedback") or {}
        branch_info = {}
        if isinstance(branch, dict) and isinstance(branch.get("parent_id"), str):
            from .branch_feedback import evidence, verified_comparison
            parent = rows.get(branch["parent_id"])
            baseline = evidence(parent, _snapshot(parent, history)) if parent else None
            checked = verified_comparison(history.parent, row, snap, baseline)
            if checked:
                branch_info["branch_feedback"] = checked
        observations.append({
            **branch_info,
            "run_id": _str(row.get("runId")),
            "name": _str(factor.get("name")), "factor_id": _str(factor.get("id")),
            "finished_at": _str(row.get("finishedAt") or row.get("startedAt")),
            "kind": _str(row.get("kind")), "evaluated": True,
            "status": _str(row.get("status")),
            "family": _str(factor.get("family")),
            "comparison": memory.get("comparison"), "label_available": memory.get("label_available",""),
            "design": {k:v for k,v in (factor.get('params') or {}).items() if k in ('direction','trading_design')},
            "expression": _str(factor.get("expression")),
            "reason": _str(row.get("reason") or snap.get("reason"))[:160],
            "metrics": metrics,
            "context": context,
        })
    # A child can remain useful even after its parent's evidence is revoked.
    observations = without_invalid_comparisons(observations)
    observations.sort(key=lambda item: item["finished_at"], reverse=True)
    return {
        **({"exclusions": exclusions} if exclusions else {}),
        "schema_version": SCHEMA_VERSION,
        "history_key": _history_key(history),
        "general_rules": GENERAL_RULES,
        "experiment_observations": observations,
        "quarantined_observations": quarantined,
        "n_total_runs": total,
        "n_learning_files": len(list(notes.glob("learning_*.md"))) if notes.is_dir() else 0,
        "n_knowledge_cards": len(list((notes / "knowledge_cards").glob("*.md"))),
    }


def without_invalid_comparisons(observations):
    """Keep a comparison only if both endpoints qualify in this exact selection."""
    by_id = {obs["run_id"]: obs for obs in observations}
    result = []
    for obs in observations:
        branch = obs.get("branch_feedback")
        if branch:
            parent = by_id.get(branch.get("parent_id"))
            if (not parent or parent is obs or parent.get("comparison") != obs.get("comparison")
                    or branch.get("child_id") != obs["run_id"]
                    or branch.get("parent_expression") != parent.get("expression")
                    or branch.get("child_expression") != obs.get("expression")):
                obs = {k: v for k, v in obs.items() if k != "branch_feedback"}
        result.append(obs)
    return result


def save_profile(profile: dict, cache_dir: str | None = None) -> str:
    from certalpha._paths import DATA_DIR

    base = Path(cache_dir or DATA_DIR)
    base.mkdir(parents=True, exist_ok=True)
    path = base / PROFILE_FILE
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=1), encoding="utf-8")
    return str(path)


def load_profile(cache_dir: str | None = None, *, history_path=None) -> dict | None:
    """The cache can nominate IDs, never authorize observations or choose a path."""
    from certalpha._paths import DATA_DIR

    history = _history_file(history_path)
    try:
        value = json.loads((Path(cache_dir or DATA_DIR) / PROFILE_FILE).read_text(encoding="utf-8"))
        if (not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION
                or value.get("history_key") != _history_key(history)):
            return None
        cached = value.get("experiment_observations")
        if not isinstance(cached, list):
            return None
        ids = {obs["run_id"] for obs in cached
               if observation_eligible(obs) and isinstance(obs["run_id"], str)}
        # Re-read only candidate snapshots. Do not expose cached metrics, text or
        # branch evidence once either the history row or its snapshot was revoked.
        return build_profile(history_path=history, only_ids=ids)
    except (OSError, ValueError):
        return None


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
    if not profile or profile.get("schema_version") != SCHEMA_VERSION:
        return "(分类记忆未生成或旧版缓存不可用)"
    parts = ["[通用规则（来源为用户要求或代码合同）]"]
    for rule in profile.get("general_rules", []):
        parts.append(f"- {rule['category']}: {rule['text']} [来源: {rule['source']}]")
    parts.append("[带条件的探索观察（仅适用于所列条件）]")
    seen = set()
    rendered = 0
    for obs in profile.get("experiment_observations", []):
        if not observation_eligible(obs):
            continue
        context = obs["context"]
        required = ("data_start", "data_end", "metric_start", "metric_end", "universe", "data_source",
                    "protocol_name", "protocol_version", "protocol_hash",
                    "code_version", "data_version")
        if obs.get("kind") != "prescreen" or any(not context.get(k) for k in required):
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
    parts.append(f"*隔离 {len(profile.get('quarantined_observations', []))} 条缺条件或非探索记录。*")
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
                      history_path: str | None = None) -> str:
    profile = build_profile(notes_dir=notes_dir, history_path=history_path)
    save_profile(profile)
    return render_profile_text(profile)
