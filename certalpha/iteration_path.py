"""Read-only navigation across explicitly recorded prescreen versions.

This projection is for people reviewing history. Never pass it into model
context or use it for eligibility, since it includes later descendants.
"""
from collections import defaultdict
import math
import re


def obj(value):
    return value if isinstance(value, dict) else {}


def number(v):
    return v if type(v) in (int, float) and math.isfinite(v) else None


def relation(row):
    feedback = obj(row.get("branch_feedback"))
    branch = obj(obj(obj(row.get("factor")).get("params")).get("branch"))
    lineage = obj(row.get("lineage"))
    ids = [feedback.get("parent_id"), branch.get("parent_run_id"), lineage.get("parent_run_id")]
    ids = [i for i in ids if i]
    if (any(not isinstance(i, str) for i in ids) or len(set(ids)) > 1
            or feedback.get("child_id", row["runId"]) != row["runId"]):
        return None, "父版本记录冲突"
    return (ids[0] if ids else None), None


def describe(row, parent):
    from .branch_memory import window_edit
    if row.get("kind") == "revise":
        return "修订提案" if row.get("status") == "proposed" else "提案未完成"
    if parent and parent.get("kind") == "revise":
        return "提交修订提案进行预筛"
    if obj(row.get("lineage")).get("stage") == "source_migration_replay":
        return "数据源迁移重放"
    if not parent:
        return "未追溯到更早版本"
    try:
        edit = window_edit(parent["factor"]["expression"], row["factor"]["expression"])
        return f"{edit['operator']} 窗口 {edit['from']} → {edit['to']} 日"
    except (ValueError, KeyError, AttributeError, TypeError, SyntaxError, RecursionError):
        return "修订记录，未核实单一窗口变化"


def project(history, rid, registry):
    from .dual_track import verified_events
    grouped = defaultdict(list)
    for row in history:
        if (isinstance(row, dict) and row.get("kind") in ("prescreen", "revise")
                and isinstance(row.get("runId"), str)
                and re.fullmatch(r"[a-zA-Z0-9_-]{1,120}", row["runId"])
                and not row.get("demo") and not row.get("evaluation_only")):
            grouped[row["runId"]].append(row)
    if rid not in grouped:
        return None

    links, children, warnings, versions = {}, defaultdict(list), {}, {}
    for ident, duplicates in grouped.items():
        row = max(duplicates, key=lambda r: (bool(r.get("hyp_id")), bool(r.get("branch_feedback"))))
        versions[ident] = row
        parents = {relation(r) for r in duplicates}
        if len(parents) != 1:
            warnings[ident] = "重复记录的父版本不一致"
            continue
        parent, problem = parents.pop()
        if problem:
            warnings[ident] = problem
        elif parent and parent not in grouped:
            warnings[ident] = "父版本缺失或不属于可展示的探索记录"
        elif parent:
            links[ident] = parent
            children[parent].append(ident)

    root, seen = rid, set()
    while root in links:
        seen.add(root)
        if links[root] in seen:
            warnings[root] = "父子关系成环，已截断"
            links.pop(root)
            break
        root = links[root]

    events = defaultdict(list)
    notices = []
    try:
        for event in verified_events(registry):
            if event.get("kind") == "exploration_trial":
                events[event["run_id"]].append(event)
    except (ValueError, OSError, TypeError, KeyError):
        events.clear()
        notices.append("登记链不可核验，预算占用未知。")

    stack, seen, nodes = [root], set(), []
    while stack:
        ident = stack.pop()
        if ident in seen:
            continue
        seen.add(ident)
        row = versions[ident]
        factor = obj(row.get("factor"))
        parent = links.get(ident)
        feedback = obj(row.get("branch_feedback"))
        paired = obj(feedback.get("paired"))
        if ident in warnings:
            notices.append(f"{ident} · {warnings[ident]}")
        if len(grouped[ident]) > 1:
            notices.append(f"{ident} · 同一运行有 {len(grouped[ident])} 条历史，仅展示一次。")
        matches = events[ident]
        conflict = any(r.get("hyp_id") and r["hyp_id"] != row.get("hyp_id") for r in grouped[ident])
        if conflict:
            notices.append(f"{ident} · 重复记录的假设编号不一致，预算待核对。")
        debit = (row["kind"] == "prescreen" and not conflict
                 and len(matches) == 1 and bool(row.get("hyp_id"))
                 and matches[0].get("hyp_id") == row["hyp_id"])
        criteria = []
        for rule in feedback.get("rows") or []:
            if not isinstance(rule, dict):
                continue
            criteria.append({key:rule.get(key) for key in ("metric","op","threshold","status","delta","reason")})
        nodes.append(dict(id=ident, parent=parent, kind=row["kind"], name=factor.get("name") or ident,
                          expression=factor.get("expression") or "", status=row.get("status"),
                          edit=describe(row, versions.get(parent)), criteria=criteria,
                          reason=str(row.get("reason") or "")[:300],
                          rankic_delta=number(paired.get("rankic_delta")),
                          net_delta=number(paired.get("net_delta")) if paired.get("mode") == "replay" else None,
                          reservation=matches[0]["seq"] if debit else None,
                          trial_id=row.get("trial_id"), started=row.get("startedAt")))
        stack.extend(reversed(sorted(children[ident], key=lambda x: (versions[x].get("startedAt") or "", x))))
    reserved = sum(node["reservation"] is not None for node in nodes)
    trials = sum(node["kind"]=="prescreen" for node in nodes)
    return dict(nodes=nodes, notices=notices, reserved=reserved, unknown=trials-reserved)
