"""Evidence shared by the workspace runner and approved chat pre-screens."""
import json

from .task_control import file_lock


def _prescreen_fields(rec):
    result = rec.get("result") or {}
    fields = dict(demo=bool(rec.get("demo") or result.get("demo")),
                  evaluation_only=bool(result.get("evaluation_only")),
                  intent_probe=result.get("intent_probe") or rec.get("intent_probe"),
                  statistical_report=result.get("statistical_report") or {})
    if result.get("research_memory"):
        fields["research_memory"] = result["research_memory"]
    if rec.get("exploration_trial"):
        fields["exploration_trial"] = rec["exploration_trial"]
    return fields


def attach_prescreen(snap, rec, history):
    if rec["kind"] != "prescreen":
        return
    snap.update(_prescreen_fields(rec))
    if rec.get("branch_plan"):
        from .branch_feedback import receipt
        rec["branch_feedback"] = snap["branch_feedback"] = receipt(rec["branch_plan"], snap, history.parent)
    if not snap["demo"] and not snap["evaluation_only"]:
        from .research_campaign import diagnostics, classify
        category, action = classify(snap)
        snap["research_action"] = dict(category=category, action=action)
        snap["campaign"] = rec["campaign"] = diagnostics(rec, history)


def attach_history(entry, rec):
    result = rec.get("result") or {}
    if rec.get("experiment_snapshot"):
        entry["experiment_snapshot"] = rec["experiment_snapshot"]
    if rec["kind"] == "prescreen":
        entry.update(_prescreen_fields(rec))
        for key in ("campaign", "branch_feedback"):
            if rec.get(key):
                entry[key] = rec[key]
    data = result.get("data") or {}
    entry["data_universe"] = data.get("universe") or ""
    entry["data_stocks"] = data.get("stocks")
    # 排序/筛选支持: 关键指标随行落盘(历史页可按 RankIC/ICIR/DSR 等排序)
    metrics = result.get("metrics") or {}
    entry["metrics"] = {k: metrics.get(k) for k in
                        ("rankic", "icir", "coverage", "dsr", "pbo", "turnover",
                         # 读数升级 #4/#5/#7/#8: 新读数随行落盘(历史页可排序/展示)
                         "monotonicity_pvalue", "signal_halflife_days",
                         "trial_budget_ratio", "frozen_out_of_set_share",
                         # O2+O5: 平台口径复刻读数随行落盘
                         "plat_total_ret", "plat_ann_ret", "plat_sharpe",
                         "plat_max_dd", "plat_win_rate")}
    # A descriptive chart (including historical records) must never fill
    # formal return fields. Only explicitly identified execution metrics do.
    formal = metrics.get("return_metrics_source") == "portfolio_execution"
    entry["metrics"]["sharpe"] = metrics.get("sharpe") if formal else None
    entry["metrics"]["max_dd"] = metrics.get("max_dd") if formal else None
    entry["metrics"]["return_metrics_source"] = "portfolio_execution" if formal else "UNAVAILABLE"
    # O1: 协议指纹落盘 —— 历史行必须可回溯到产生它的研究协议
    # (预筛阈值/标签/统计参数变更 ⇒ protocol_hash 变 ⇒ 跨协议比较可审计)。
    fp = result.get("fingerprints") or {}
    entry["protocol_hash"] = result.get("protocol_hash") or fp.get("protocol", "")
    entry["protocol_name"] = fp.get("protocol_name", "") or ""
    entry["protocol_version"] = fp.get("protocol_version", "") or ""


def append_history(path, entry):
    with file_lock(path):
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
