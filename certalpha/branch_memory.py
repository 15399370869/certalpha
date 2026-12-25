"""Scope matching and auditable single-window research branches."""
from __future__ import annotations
import ast
import math
from collections import Counter
from datetime import date
from .evaluation_protocol import content_hash, default_protocol_ref, get_protocol
from .prescreen_options import resolve_options

def scope_key(source, universe, selection=None):
    return {'source':source, 'universe':universe,'protocol':content_hash(get_protocol(default_protocol_ref('prescreen'))),
            'policy':(selection or resolve_options({'preset':'default'}))['policy_hash'],
            'pool':'standalone_prescreen'}

def select_cases(profile, key, asof, family='', limit=8):
    from .kb_indexer import _current_profile, _feedback_eligible
    if not _current_profile(profile):
        return []
    asof=date.fromisoformat(str(asof)[:10]).isoformat()
    rows=[]
    for r in profile.get('experiment_observations',[]):
        ctx=dict(r['context'])
        ctx.setdefault("label_available", r.get("label_available"))
        if (r.get('comparison')==key and _feedback_eligible(ctx,[],asof) and
            ctx["label_available"] == r.get("label_available") and
            r['status'] in ('success','rejected') and r.get('run_id')):
            if r.get("parent_label_available", "") > asof:
                r = {k:v for k,v in r.items() if k != "branch_feedback"}
            rows.append(r)
    rows.sort(key=lambda r:(r["attribution_ready"],r['finished_at'],r['run_id']), reverse=True)
    # Repeated ingestion of one run is distinct from sampling comparable runs.
    distinct = {}
    for row in rows:
        distinct.setdefault(row['run_id'], row)
    # A rerun supersedes the same research design only in the automatic
    # shortlist. Do not let a predecessor win because it passed a threshold.
    rows = []
    retained = set()
    for r in sorted(distinct.values(), key=lambda r:(r['finished_at'],r['run_id']), reverse=True):
        c,d = r["context"], r.get("design") or {}
        cost = (c.get("cost_assumption") or {})
        if (isinstance(cost,dict) and cost.get("cost_hash") and c.get("data_version")
                and c.get("data_start") and c.get("data_end") and c.get("protocol_hash")
                and d.get("direction") in (-1,1) and d.get("trading_design")):
            identity = (r["expression"],content_hash(d),c["data_start"],c["data_end"],
                        c["data_version"],c["protocol_hash"],cost["cost_hash"])
            if identity in retained:
                continue
            retained.add(identity)
        rows.append(r)
    rows.sort(key=lambda r:r["attribution_ready"],reverse=True)
    selected = []
    seen = set()
    def add(r):
        ctx, design = r['context'], r.get('design') or {}
        if design.get('direction') in (-1, 1) and design.get('trading_design'):
            identity = (r['expression'], content_hash(design), ctx.get('metric_start'),
                        ctx.get('metric_end'), ctx.get('data_version'), ctx.get('code_version'),
                        content_hash(ctx.get('cost_assumption')), r['status'])
        else:
            identity = (r['run_id'],)
        if len(selected) < limit and identity not in seen:
            selected.append(r)
            seen.add(identity)
    main=[r for r in rows if not family or r['family']==family]
    for status in ('rejected','success'):
        for r in main:
            if r['status']==status:
                add(r); break
    counts=Counter(r['family'] for r in rows)
    for r in sorted(rows,key=lambda r:counts[r['family']]):
        if not family or r['family']!=family:
            add(r); break
    for r in main+rows: add(r)
    return selected

def current_case(history, run_id):
    """Check an explicitly requested run without the automatic shortlist limit."""
    from .kb_indexer import build_profile
    profile = build_profile(history_path=str(history))
    return next((r for r in profile["experiment_observations"]
                 if r["run_id"] == run_id and r["attribution_ready"]), None)


def iteration_references(history, source, universe, family='', asof=None):
    from .holdout import MINING_END
    from .kb_indexer import build_profile
    cutoff = min(date.fromisoformat(asof or MINING_END).isoformat(), MINING_END)
    key = scope_key(source, universe if source == 'csmar' else 'hs300_snapshot')
    profile = build_profile(history_path=str(history))
    rows = select_cases(profile, key, cutoff, family)
    parents = [r for r in rows if (not family or r['family'] == family)
               and r["attribution_ready"] and r.get('design', {}).get('direction') in (-1, 1)
               and r['design'].get('trading_design') and editable_window(r['expression'])]
    excluded = Counter(r["reason"] for r in profile["quarantined_observations"]
                       if r.get("comparison") == key and r["label_available"] <= cutoff)
    notices = []
    if excluded:
        reasons = "、".join(f"{reason} {count} 条" for reason,count in sorted(excluded.items()))
        notices.append(f"已排除 {sum(excluded.values())} 条历史实验（{reasons}）。原报告仍可查阅，按当前口径重新预筛后再评估资格。")
    incomplete = sum(not r["attribution_ready"] for r in rows)
    if incomplete:
        notices.append(f"{incomplete} 条当前实验的行业与市值归因不完整，仅引用选股 IC，不能作为父实验。")
    preview = dict(scope=key, cutoff=cutoff, policy=profile["reference_policy"],
                   excluded=dict(excluded), notice="".join(notices), cases=[
        dict(run_id=r['run_id'], name=r.get('name') or r.get('factor_id') or r['family'],
             family=r['family'], expression=r['expression'], status=r['status'],
             direction=r.get('design', {}).get('direction'),
             trading_design=r.get('design', {}).get('trading_design'),
             rankic=r['metrics'].get('rankic'), icir=r['metrics'].get('icir'),
             metric_start=r['context'].get('metric_start'), metric_end=r['context'].get('metric_end'),
             snapshot_sha256=r["snapshot_sha256"], attribution_ready=r["attribution_ready"],
             eligible_parent=r in parents, **({"branch_feedback":r["branch_feedback"]} if r.get("branch_feedback") else {})) for r in rows])
    from .parent_sample import compare_candidates
    preview["common_sample"] = compare_candidates(history, rows)
    # An unrelated archived row must not invalidate a current selection receipt.
    preview['version'] = content_hash({k:preview[k] for k in ("scope","cutoff","policy","cases","common_sample")})
    return rows, parents, preview


def editable_window(expression):
    try:
        root = ast.parse(expression, mode='eval')
    except (SyntaxError, ValueError):
        return False
    return any(window_argument(call) is not None for call in ast.walk(root))


def window_argument(call):
    from .orchestrator import DSL_WINDOW_ARGS
    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in DSL_WINDOW_ARGS:
        indices, _ = DSL_WINDOW_ARGS[call.func.id]
        if len(call.args) <= indices[0]:
            return None
        arg = call.args[indices[0]]
        if isinstance(arg, ast.Constant) and type(arg.value) is int and arg.value > 0:
            return arg


def window_edit(parent, child):
    """Exactly one positive integral lookback argument may differ."""
    a,b=[ast.parse(s,mode='eval') for s in (parent,child)]
    for call in ast.walk(a):
        n = window_argument(call)
        if n is None: continue
        old=n.value
        for v in ast.walk(b):
            if isinstance(v,ast.Constant) and type(v.value)==int and v.value>0 and v.value!=old:
                n.value=v.value
                if ast.dump(a)==ast.dump(b): return {'operator':call.func.id,'from':old,'to':v.value}
                n.value=old
    raise ValueError('Branch requires exactly one changed lookback and otherwise identical expression')

def branch_prompt(rows):
    if not rows: return ''
    return ('\n研究分支：从下列父候选中选一个，只改一个窗口，保持其方向与交易设计。'
            '在 params.branch 内填写 parent_run_id、expected_metric、falsifier 以及逐项 criteria。'
            'criteria 是数组，每项为 {metric,op,threshold}，比较子值减父值。metric 为 rankic/icir/turnover，'
            'op 为 gt/ge/lt/le，threshold 为有限数。RankIC 提高用 gt 0；换手增幅最多两个百分点用 le 0.02。'
            '只登记本轮预期，保留用户指定的阈值，不猜测未指定的换手上限。'
            +str([(r['run_id'],r['expression'],r.get('design',{})) for r in rows]))

def bind_branch(rows, expression, params):
    plan=params.get('branch') or {}
    parent=next((r for r in rows if r['run_id']==plan.get('parent_run_id')),None)
    expected=plan.get('expected_metric')
    quantitative=(isinstance(expected,dict) and bool(expected) and
        all(k in {'ic','rankic','icir','net_return','turnover','coverage'} and type(v) in (int,float)
            and math.isfinite(v) for k,v in expected.items()))
    if not parent or not (quantitative or isinstance(expected,str) and expected.strip()) or not (isinstance(plan.get('falsifier'),str) and plan['falsifier'].strip()):
        raise ValueError('Missing cited parent or falsifiable prediction')
    for k,v in parent.get('design',{}).items():
        if params.get(k)!=v: raise ValueError('Branch changed '+k)
    from .branch_feedback import criteria
    rules = criteria(plan)
    return dict(criteria=rules, parent_run_id=parent['run_id'], comparison=parent['comparison'],edit=window_edit(parent['expression'],expression),
                expected_metric=plan['expected_metric'],falsifier=plan['falsifier'],status='unevaluated')

def feedback_record(pr, panel_dates, horizon, comparison):
    """Caller supplies evaluation dates after clipping and rebuilding next-open labels."""
    from .holdout import MINING_END
    dates=panel_dates
    if not pr.icir_valid or not len(dates) or not dates.is_monotonic_increasing or not dates.is_unique: return None
    start,end=pr.rankic_interval
    maturity=dates.get_loc(end)+horizon
    if maturity>=len(dates) or str(dates[-1])[:10]>MINING_END: raise ValueError('Label maturity exceeds exploration')
    return dict(phase='exploration',feedback_allowed=True,holdout_touched=False,exploration_cutoff=MINING_END,
                metric_interval=dict(start=str(start)[:10],end=str(end)[:10]),label_available=str(dates[maturity])[:10],
                comparison=comparison, metric_keys=['rankic','icir'],cost_assumption=None)
