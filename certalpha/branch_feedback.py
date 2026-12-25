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
from .kb_indexer import _scope, _snapshot, _feedback_eligible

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
    memory = row.get("research_memory") or snap.get("research_memory") or {}
    ctx, missing = _scope(row,snap)
    if (row.get("kind") != "prescreen" or row.get("status") not in ("success","rejected")
            or row.get("demo") or snap.get("demo") or snap.get("evaluation_only") or row.get("evaluated") is False or snap.get("evaluated") is False
            or not _feedback_eligible(ctx,missing)
            or not ctx.get("label_available")):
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
    plan = dict(parent_id=parent_id, expression=factor.get("expression"), criteria=criteria(branch),
                expected=branch.get("expected_metric"), falsifier=branch.get("falsifier"), baseline=None, edit=None)
    if history.exists():
        for line in reversed(history.read_text(encoding="utf8").splitlines()):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row,dict) or row.get("runId") != parent_id:
                continue
            parent = evidence(row,_snapshot(row,history))
            if parent:
                plan["baseline"] = parent
                try:
                    plan["edit"] = window_edit(parent["expression"],plan["expression"])
                except (SyntaxError,ValueError,TypeError):
                    pass
            break
    return plan

def _valid_replay(plan, child, pair, root):
    """An old protocol is comparable only via a complete new paired evaluation."""
    from hashlib import sha256
    from .factor_window import SIGNAL_VERSION, SCORE_VERSION
    from .paired_evidence import FILE, verify_daily
    if not child or not isinstance(pair,dict) or root is None:
        return False
    panel = child.get("panel") or {}
    sign = child["design"].get("direction")
    if (pair.get("selection_sign", 1) != sign
            or (sign == -1 and pair.get("score_basis") != SCORE_VERSION)):
        return False
    daily = pair.get("daily") or {}
    if (not isinstance(panel,dict) or not isinstance(daily,dict)
            or any(type(panel.get(k)) is not int for k in ("dates","cells"))
            or any(not isinstance(row.get(k),str) for row in (panel,pair) for k in ("start","end"))
            or (panel["start"],panel["end"]) != (child["scope"]["metric_start"],child["scope"]["metric_end"])):
        return False
    if (pair.get("mode") != "replay" or pair.get("signal_version") != SIGNAL_VERSION
            or pair.get("plan_hash") != content_hash(plan)
            or not panel.get("sha256") or pair.get("child_panel_sha256") != panel["sha256"]
            or type(pair.get("dates")) is not int or not 20 <= pair["dates"] <= panel.get("dates",0)
            or type(pair.get("cells")) is not int or not 10*pair["dates"] <= pair["cells"] <= panel.get("cells",0)
            or not panel.get("start") or not panel.get("end")
            or not panel["start"] <= pair.get("start","") <= pair.get("end","") <= panel["end"]
            or not all(re.fullmatch("[a-f0-9]{64}",str(pair.get(k,""))) for k in ("dates_hash","securities_hash"))
            or daily.get("file") != "paired_daily_ic.csv"
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,120}",child["run_id"])):
        return False
    try:
        folder = Path(root)/child["run_id"]
        if (folder.resolve().parent != Path(root).resolve()
                or sha256((folder/FILE).read_bytes()).hexdigest() != panel["sha256"]
                or not verify_daily(folder, pair)):
            return False
    except (OSError, TypeError, ValueError, KeyError, IndexError, OverflowError, AttributeError):
        return False
    for key in ("rankic","icir","net_return"):
        if key == "net_return" and key not in pair and pair.get("net_reason"):
            continue
        values = pair.get(key)
        if not isinstance(values,list) or len(values)!=2:
            return False
        if key == "icir":
            if any(v is not None and not finite(v) for v in values):
                return False
            continue
        delta = pair.get("rankic_delta" if key=="rankic" else "net_delta")
        if (not all(map(finite,values)) or not finite(delta)
                or not math.isclose(values[1]-values[0],delta,abs_tol=1e-12)):
            return False
    return True


def assess(pair, rows, screen=None):
    """Explain trade-offs without changing the frozen tests or granting admission."""
    pair = pair if isinstance(pair, dict) else {}
    rank = pair.get("rankic_delta")
    net = pair.get("net_delta")
    values = pair.get("net_return")
    hashes = pair.get("journal_hashes")
    usable = (pair.get("mode") == "replay" and not pair.get("net_reason")
              and finite(net) and isinstance(values, list) and len(values) == 2
              and all(map(finite, values)) and math.isclose(values[1]-values[0], net, abs_tol=1e-12)
              and isinstance(hashes, list) and len(hashes) == 2
              and all(re.fullmatch("[0-9a-f]{64}", str(h)) for h in hashes)
              and bool(pair.get("net_start") and pair.get("net_end")))
    cautions = []
    if not finite(rank):
        key, title = "incomplete", "共同样本不足，无法判断预测能力变化"
    elif not usable:
        key, title = "missing_net", "缺少可比成交证据，无法判断净收益变化"
    elif rank > 0 and net < 0:
        key, title = "tradeoff", "RankIC 提高，但模拟净收益下降"
    elif rank < 0 and net > 0:
        key, title = "tradeoff", "模拟净收益提高，但 RankIC 下降"
    elif rank > 0 and net > 0:
        key, title = "both_up", "本区间 RankIC 和模拟净收益均提高"
    else:
        key, title = "not_both_up", "本区间两项指标未同时提高"
    if usable and values[0] > 0 > values[1]:
        cautions.append("模拟组合由盈利转为亏损。")
    if any(r["status"] == "被否证" for r in rows):
        cautions.append("有登记判据被否证。")
    if not rows or any(r["status"] == "证据不足" for r in rows):
        cautions.append("登记判据或可比证据不完整。")
    ci = pair.get("inference")
    ci = ci if isinstance(ci, dict) else {}
    lo, hi = ci.get("ci_lower"), ci.get("ci_upper")
    if finite(lo) and finite(hi) and lo <= 0 <= hi:
        cautions.append("RankIC 差值的置信区间包含零。")
    elif finite(rank) and not (finite(lo) and finite(hi) and lo <= hi):
        cautions.append("缺少可用的 RankIC 差值置信区间。")
    deltas = [s["rankic_delta"] for s in (pair.get("segments") or [])
              if isinstance(s, dict) and finite(s.get("rankic_delta"))]
    if deltas and min(deltas) < 0 < max(deltas):
        cautions.append("分段 RankIC 差值有正有负。")
    if screen == "rejected":
        cautions.append("子版本未通过预筛。")
    return dict(category=key, title=title, cautions=cautions, screen=screen,
                guidance="仅限本次探索，不据此推荐替换父版本或自动准入。")


def receipt(plan, snap, root=None, *, replay=None):
    parent = plan["baseline"]
    child = evidence(snap,snap)
    issues = []
    replay_valid = replay is not None and _valid_replay(plan, child, replay, root)
    if replay is not None and not replay_valid:
        error = replay.get("error") if isinstance(replay,dict) else None
        issues.append(error or "配对重算与冻结计划或样本证据不一致")
    if not child or not parent:
        issues.append("缺少可用的父实验或子实验探索记录")
    else:
        if not plan["edit"] or snap["factor"]["expression"] != plan["expression"]:
            issues.append("无法确认仅修改一个窗口")
        for key, label in SCOPE.items():
            if key in ("metric_start","metric_end") and (replay_valid or (
                    root is not None and parent.get("panel") and child.get("panel")
                    and parent["panel"].get("dates_hash") != child["panel"].get("dates_hash"))):
                continue
            # A new paired run evaluates both formulas under the current code. The
            # archived metrics remain reference values, never operands of the delta.
            if replay_valid and key in ("code_version","protocol_hash"):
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
    if not issues and replay_valid:
        paired = replay
    elif not issues and any(r["metric"] in ("rankic","icir") for r in plan["criteria"]):
        from .paired_evidence import compare
        samples=[item.get("panel") or {} for item in (parent,child)]
        if not all(isinstance(p,dict) and p.get("version")==1 and type(p.get("dates")) is int and p["dates"]>=20 and type(p.get("cells")) is int and p["cells"]>=200
                   and all(re.fullmatch("[0-9a-f]{64}",str(p.get(k,""))) for k in
                           ("dates_hash","securities_hash","sha256")) for p in samples):
            pair_issue="缺少有效日期与证券集合证据"
        elif root is None and not any(p.get("start") for p in samples) and all(samples[0][k]==samples[1][k] for k in ("dates_hash","securities_hash","dates","cells")):
            paired=dict(dates=samples[0]["dates"],cells=samples[0]["cells"],identical=True)
        else:
            try:
                paired=compare(root,parent,child)
            except (ValueError,KeyError,TypeError,OSError) as exc:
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
        if key == "turnover":
            t1,t2 = [(x or {}).get("turnover") or {} for x in (parent,child)]
            a,b = t1.get("value"),t2.get("value")
            raw = [a,b]
            d1,d2 = t1.get("definition"),t2.get("definition")
            if replay_valid:
                proof = paired.get("turnover") or {}
                a = b = None
                if not proof.get("values"):
                    reasons.append(proof.get("reason") or "缺少共同信号期的逐日换手证据")
                elif any(not isinstance(d,dict) or d.get("method") != proof["method"]
                         or d.get("unit") != "fraction" or d.get("top_n") != proof["top_n"]
                         for d in (d1,d2)):
                    reasons.append("日均单边换手定义或持股数量不同")
                else:
                    a,b = proof["values"]
            elif (not isinstance(d1,dict) or not all(d1.get(k) for k in ("method","unit","top_n","start","end","dates_hash"))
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
            status = "成立" if OPS[rule["op"]](diff, Decimal(str(rule["threshold"]))) else "被否证"
        rows.append(dict(**rule,original=raw,parent=a if finite(a) else None,child=b if finite(b) else None,
                         delta=delta,status=status,reason="；".join(reasons)))
    return dict(assessment=assess(paired, rows, snap.get("status")),
                schema="branch-feedback/v1",paired=paired,parent_id=plan["parent_id"],child_id=snap["runId"],
                parent_expression=(parent or {}).get("expression"),child_expression=plan["expression"],
                expected=plan["expected"],falsifier=plan["falsifier"],edit=plan["edit"],rows=rows,
                note="" if rows else "证据不足：原预期没有登记可计算的差值判据。",
                plan_hash=content_hash(plan),prompt_allowed=bool(child and not snap.get("demo")),
                evidence={label:{**{k:item[k] for k in ("scope","comparison","costs","panel")},
                                 "turnover_definition":(item.get("turnover") or {}).get("definition")} if item else None
                          for label,item in (("parent",parent),("child",child))})

def read_receipt(root, ident, source, universe):
    if not isinstance(ident,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,120}",ident):
        raise ValueError("无效的迭代回执编号")
    try:
        snap = json.loads((Path(root)/ident/"report_snapshot.json").read_text(encoding="utf8"))
    except (OSError,ValueError) as exc:
        raise ValueError("找不到该迭代回执") from exc
    r = snap.get("branch_feedback") or {}
    f = snap.get("factor") or {}
    if (snap.get("kind")!="prescreen" or snap.get("runId")!=ident or r.get("child_id")!=ident
            or "paired" not in r or not r.get("prompt_allowed") or (f.get("data_source"),f.get("universe"))!=(source,universe)):
        raise ValueError("该回执与当前研究范围不匹配，或缺少探索授权")
    return compact(r)

def compact(r):
    out = {k:r[k] for k in ("paired","parent_id","child_id","parent_expression","child_expression","expected","falsifier","edit","rows","note")}
    out["assessment"] = assess(r["paired"], r["rows"], (r.get("assessment") or {}).get("screen"))
    return out

def explain(r):
    lines = [f"父实验 {r['parent_id']} → 子实验 {r['child_id']}", f"运行前预期：{r['expected']}。否证条件：{r['falsifier']}。"]
    assessment = compact(r)["assessment"]
    lines.extend([assessment["title"], *assessment["cautions"], assessment["guidance"]])
    if r.get("paired"):
        pair=r["paired"]
        lines.append(f"配对样本共 {pair['dates']} 个交易日、{pair['cells']} 个证券日。")
        if pair.get("mode")=="replay":
            lines.append(f"本轮统一重算父子公式，指标区间为 {pair['start']} 至 {pair['end']}。")
        if "rankic_delta" in pair:
            lines.append(f"共同样本 RankIC 差值 {pair['rankic_delta']:+.6f}。")
            ci = pair.get("inference") or {}
            if finite(ci.get("ci_lower")) and finite(ci.get("ci_upper")):
                lines.append(f"差值的 HAC 95% 置信区间 [{ci['ci_lower']:.6f}, {ci['ci_upper']:.6f}]。")
            lines.append("差值条件仅用于探索，不代表统计显著或样本外有效。")
        style=pair.get("style") or {}
        if style.get("status")=="computed":
            lines.append(f"风格归因共同样本 {style['start']} 至 {style['end']}，{style['dates']} 日、{style['cells']} 个证券日。")
            for key,title in (("rankic","RankIC"),("net","模拟累计净收益")):
                if key in style:
                    desc=[]
                    for k,label in (("raw","原始"),("industry","行业中心化"),("size","流通市值中性化"),("joint","联合中性化")):
                        v=style[key+"_delta"][k]
                        desc.append(label+(f"{v:+.6f}" if key=="rankic" else f"{v*100:+.3f} 个百分点"))
                    lines.append(title+" 子减父，"+"，".join(desc)+"。")
            if style.get("net_reason"):
                lines.append(style["net_reason"])
            lines.append("中性化前后差异仅用于暴露诊断，不能据此认定因果关系。")
        elif style.get("reason"):
            lines.append(style["reason"])
        if "sample_effect" in pair:
            lines.append(f"各自样本的 RankIC 差值 {pair['original_rankic_delta']:+.6f}，减去共同样本差值后为 {pair['sample_effect']:+.6f}，仅描述样本变化。")
        if (pair.get("turnover") or {}).get("values"):
            a,b = pair["turnover"]["values"]
            lines.append(f"共同信号期日均单边换手变化 {(b-a)*100:+.3f} 个百分点。")
        if assessment["category"] not in ("incomplete", "missing_net"):
            lines.append(f"同交易设计模拟累计净收益差值 {pair['net_delta']*100:+.4f} 个百分点。")
    for row in r["rows"]:
        op = {"gt":">","ge":"≥","lt":"<","le":"≤"}[row["op"]]
        values = ["缺失" if row[k] is None else str(row[k]) for k in ("parent","child","delta")]
        lines.append(f"{METRICS[row['metric']]} 差值 {op} {row['threshold']}：{row['status']}。父值 {values[0]}，子值 {values[1]}，子减父 {values[2]}。{row['reason']}")
    if r["note"]:
        lines.append(r["note"])
    return "\n\n".join(lines)
