"""Evaluate a pre-registered single-window change on matched exploration evidence."""
import json
import math
import operator
import re
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

from .branch_memory import window_edit
from .evaluation_protocol import content_hash
from .kb_indexer import _scope, _snapshot, _feedback_eligible, history_records, record_denial

OPS = {"gt":operator.gt, "ge":operator.ge, "lt":operator.lt, "le":operator.le}
METRICS = {"rankic":"RankIC", "icir":"ICIR", "turnover":"日均单边换手"}
SCOPE = {"universe":"股票池", "data_source":"数据源", "metric_start":"指标起日",
         "metric_end":"指标止日", "data_start":"数据起日", "data_end":"数据止日",
         "protocol_hash":"评估协议", "code_version":"代码版本", "data_version":"数据版本"}

def finite(value):
    return type(value) in (int, float) and math.isfinite(value)

def criteria(plan):
    rows = plan.get("criteria", [])
    if not isinstance(rows, list) or len(rows) > 8:
        raise ValueError("请提供最多八条差值预期")
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"metric","op","threshold"}
                or not isinstance(row["metric"],str) or row["metric"] not in METRICS
                or not isinstance(row["op"],str) or row["op"] not in OPS or not finite(row["threshold"])):
            raise ValueError("差值预期需包含指标、比较符和有限的绝对差阈值")
    return deepcopy(rows)

def evidence(row, snap):
    if record_denial(row, snap):
        return None
    memory = row.get("research_memory") or snap.get("research_memory") or {}
    ctx, missing = _scope(row,snap)
    if not _feedback_eligible(ctx,missing):
        return None
    factor = row.get("factor") or {}
    params = factor.get("params") or {}
    metrics = row.get("metrics") or snap.get("metrics") or {}
    costs = ctx["cost_assumption"]
    if isinstance(costs,dict):
        costs = {k:v for k,v in costs.items() if k!="journal_sha256"}
    comparison = memory.get("comparison") or {}
    return dict(run_id=row["runId"], expression=factor.get("expression"), scope=ctx, costs=costs,
                comparison=comparison, design={k:params.get(k) for k in ("direction","trading_design")},
                metrics={k:metrics[k] for k in METRICS if k in memory.get("metric_keys",[]) and finite(metrics.get(k))},
                turnover=memory.get("branch_turnover"), panel=memory.get("sample"))

def prepare(history, factor):
    branch = (factor.get("params") or {}).get("branch")
    if not isinstance(branch,dict) or not branch.get("parent_run_id"):
        return None
    parent_id = branch["parent_run_id"]
    if not isinstance(parent_id, str):
        raise ValueError("无效父实验编号")
    rows, _, _ = history_records(history, {parent_id})
    row = rows.get(parent_id)
    return _plan(factor, evidence(row, _snapshot(row, history)) if row else None)


def _plan(factor, parent):
    branch = factor["params"]["branch"]
    plan = dict(parent_id=branch["parent_run_id"], expression=factor.get("expression"), criteria=criteria(branch),
                expected=branch.get("expected_metric"), falsifier=branch.get("falsifier"), baseline=parent, edit=None)
    if parent:
        try:
            plan["edit"] = window_edit(parent["expression"], plan["expression"])
        except (SyntaxError, ValueError, TypeError):
            pass
    return plan


def receipt(plan, snap, root=None):
    parent = plan["baseline"]
    child = evidence(snap,snap)
    issues = []
    if not child or not parent:
        issues.append("缺少可用的父实验或子实验探索记录，或数据源、股票池等范围不一致")
    else:
        if not plan["edit"] or snap["factor"]["expression"] != plan["expression"]:
            issues.append("无法确认仅修改一个窗口")
        for key, label in SCOPE.items():
            if (key in ("metric_start","metric_end") and root is not None
                    and parent.get("panel") and child.get("panel")
                    and parent["panel"].get("dates_hash") != child["panel"].get("dates_hash")):
                continue
            if str(parent["scope"].get(key) or "").lower() in {"","unknown","unverified"} or parent["scope"][key] != child["scope"].get(key):
                issues.append(label+"不同或缺失")
        if not parent["costs"] or str(parent["costs"]).lower() in {"unknown","unverified"} or parent["costs"] != child["costs"]:
            issues.append("成本口径不同或缺失")
        if (not all(parent["comparison"].get(k) for k in ("source","universe","protocol","policy","pool"))
                or parent["comparison"] != child["comparison"]):
            issues.append("预筛比较口径不同或缺失")
        if (parent["design"]["direction"] not in (-1,1) or not parent["design"]["trading_design"]
                or parent["design"] != child["design"]):
            issues.append("交易设计或方向不同或缺失")
    paired = {}
    pair_issue = ""
    if not issues and any(r["metric"] in ("rankic","icir") for r in plan["criteria"]):
        from .paired_evidence import compare
        samples=[item.get("panel") or {} for item in (parent,child)]
        if not all(isinstance(p,dict) and p.get("version")==1 and type(p.get("dates")) is int and p["dates"]>=20 and type(p.get("cells")) is int and p["cells"]>=200
                   and all(re.fullmatch("[0-9a-f]{64}",str(p.get(k,""))) for k in
                           ("dates_hash","securities_hash","sha256")) for p in samples):
            pair_issue="缺少有效日期与证券集合证据"
        else:
            try:
                paired=compare(root,parent,child)
            except OSError:
                pair_issue="无法读取配对面板文件"
            except (ValueError,KeyError,TypeError) as exc:
                pair_issue="无法核对共同样本，"+str(exc)[:160]
    rows = []
    for rule in plan["criteria"]:
        key = rule["metric"]
        a = (parent or {}).get("metrics",{}).get(key)
        b = (child or {}).get("metrics",{}).get(key)
        reasons = list(issues)
        raw=[a,b]
        if key in ("rankic","icir"):
            if pair_issue:
                reasons.append(pair_issue)
            elif key in paired and finite(a) and finite(b):
                a,b=paired[key]
            elif not reasons:
                reasons.append("缺少可重算的共同样本指标")
        if key == "turnover":
            t1,t2 = [(x or {}).get("turnover") or {} for x in (parent,child)]
            a,b = t1.get("value"),t2.get("value")
            raw = [a,b]
            d1,d2 = t1.get("definition"),t2.get("definition")
            if (not isinstance(d1,dict) or not all(d1.get(k) for k in ("method","unit","top_n","start","end","dates_hash"))
                    or d1 != d2):
                reasons.append("换手统计区间或计算口径不同或缺失")
        if not finite(a):
            reasons.append("缺少父实验指标")
        if not finite(b):
            reasons.append("缺少子实验指标")
        delta = None
        status = "证据不足"
        if not reasons:
            diff = Decimal(str(b)) - Decimal(str(a))
            delta = float(diff)
            # Judge the same delta that is serialized into the receipt.
            status = "成立" if OPS[rule["op"]](Decimal(str(delta)), Decimal(str(rule["threshold"]))) else "被否证"
        rows.append(dict(**rule,original=raw,parent=a if finite(a) else None,child=b if finite(b) else None,
                         delta=delta,status=status,reason="；".join(reasons)))
    result = dict(schema="branch-feedback/v1",paired=paired,parent_id=plan["parent_id"],child_id=snap["runId"],
                parent_expression=(parent or {}).get("expression"),child_expression=plan["expression"],
                expected=plan["expected"],falsifier=plan["falsifier"],edit=plan["edit"],rows=rows,
                note="" if rows else "证据不足：原预期没有登记可计算的差值判据。",
                plan_hash=content_hash(plan),prompt_allowed=bool(child and not snap.get("demo")),
                evidence={label:{**{k:item[k] for k in ("scope","comparison","costs","panel")},
                                 "turnover_definition":(item.get("turnover") or {}).get("definition")} if item else None
                          for label,item in (("parent",parent),("child",child))})

    result["binding"] = content_hash([result, child])
    return result


def _pair_intact(root, experiment):
    from hashlib import sha256
    from .paired_evidence import FILE

    folder = Path(root).resolve()
    path = (folder / experiment["run_id"] / FILE).resolve()
    if path.parent.parent != folder:
        return False
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == experiment["panel"]["sha256"]


def verified_comparison(root, row, snap, parent):
    """Check the registered plan, both endpoints and the saved decision as one unit."""
    if not parent or not row:
        return None
    r = snap.get("branch_feedback")
    if not isinstance(r, dict) or r.get("schema") != "branch-feedback/v1":
        return None
    try:
        child = evidence(row, snap)
        if (not child or parent["run_id"] == child["run_id"]
                or r.get("parent_id") != parent["run_id"] or r.get("child_id") != child["run_id"]
                or r.get("parent_expression") != parent["expression"] or r.get("child_expression") != child["expression"]
                or not parent["comparison"] or parent["comparison"] != child["comparison"]
                or r.get("prompt_allowed") is not True or r["paired"].get("identical")
                or row.get("branch_feedback", r) != r):
            return None
        plan = _plan(row["factor"], parent)
        if content_hash(plan) != r["plan_hash"]:
            return None
        if "binding" in r:
            payload = {k:v for k,v in r.items() if k != "binding"}
            if content_hash([payload, child]) != r["binding"]:
                return None
            if r["paired"] and not all(_pair_intact(root, e) for e in (parent, child)):
                return None
        else:
            # Old receipts can only be reused after reproducing their exact contents.
            replay = receipt(plan, snap, root)
            replay.pop("binding", None)
            if content_hash(replay) != content_hash(r):
                return None
        return compact(r)
    except (KeyError, OSError, TypeError, ValueError, AttributeError, OverflowError):
        return None


def read_receipt(root, ident, source, universe):
    if not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,120}", ident):
        raise ValueError("无效的迭代回执编号")
    history = Path(root) / "history.jsonl"
    snap = _snapshot({"runId": ident}, history)
    r = snap.get("branch_feedback")
    parent_id = r.get("parent_id") if isinstance(r, dict) else None
    if not isinstance(parent_id, str) or parent_id == ident:
        raise ValueError("缺少独立的父实验编号")
    rows, _, _ = history_records(history, {ident, parent_id})
    parent = rows.get(parent_id)
    baseline = evidence(parent, _snapshot(parent, history)) if parent else None
    result = verified_comparison(root, rows.get(ident), snap, baseline)
    pool = "hs300_snapshot" if source == "static" and universe == "hs300" else universe
    if (not result or baseline["scope"]["data_source"] != source or baseline["scope"]["universe"] != pool):
        raise ValueError("实验回执已失效或与研究范围不符，请按最新材料重新分析。")
    return result


def compact(r):
    return {k:r[k] for k in ("paired","parent_id","child_id","parent_expression","child_expression","expected","falsifier","edit","rows","note")}

def explain(r):
    lines = [f"父实验 {r['parent_id']} → 子实验 {r['child_id']}", f"运行前预期：{r['expected']}。否证条件：{r['falsifier']}。"]
    if r.get("paired"):
        pair=r["paired"]
        lines.append(f"配对样本共 {pair['dates']} 个交易日、{pair['cells']} 个证券日。")
        if pair.get("mode")=="replay":
            lines.append(f"本轮统一重算父子公式，指标区间为 {pair['start']} 至 {pair['end']}。")
        if "rankic_delta" in pair:
            lines.append(f"共同样本 RankIC 差值 {pair['rankic_delta']:+.6f}。")
        if "net_delta" in pair:
            lines.append(f"同交易设计模拟累计净收益差值 {pair['net_delta']*100:+.4f} 个百分点。")
    for row in r["rows"]:
        op = {"gt":">","ge":"≥","lt":"<","le":"≤"}[row["op"]]
        values = ["缺失" if row[k] is None else str(row[k]) for k in ("parent","child","delta")]
        lines.append(f"{METRICS[row['metric']]} 差值 {op} {row['threshold']}：{row['status']}。父值 {values[0]}，子值 {values[1]}，子减父 {values[2]}。{row['reason']}")
    if r["note"]:
        lines.append(r["note"])
    return "\n\n".join(lines)
