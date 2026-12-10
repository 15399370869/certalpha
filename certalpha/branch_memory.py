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
    from .kb_indexer import _feedback_eligible
    asof=date.fromisoformat(str(asof)[:10]).isoformat()
    rows=[]
    for r in profile.get('experiment_observations',[]):
        ctx=r['context']
        if (r.get('comparison')==key and _feedback_eligible(ctx,[]) and
            ctx['metric_end'] <= r.get('label_available','') <= asof and
            r['status'] in ('success','rejected') and r.get('run_id')):
            rows.append(r)
    rows.sort(key=lambda r:(r['finished_at'],r['run_id']), reverse=True)
    selected=[]; seen=set()
    def add(r):
        if len(selected)<limit and r['expression'] not in seen:
            seen.add(r['expression']); selected.append(r)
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

def iteration_references(history, source, universe, family='', asof=None):
    from .holdout import MINING_END
    from .kb_indexer import build_profile
    cutoff = min(date.fromisoformat(asof or MINING_END).isoformat(), MINING_END)
    key = scope_key(source, universe if source == 'csmar' else 'hs300_snapshot')
    rows = select_cases(build_profile(history_path=str(history)), key, cutoff, family)
    parents = [r for r in rows if (not family or r['family'] == family)
               and r.get('design', {}).get('direction') in (-1, 1)
               and r['design'].get('trading_design') and editable_window(r['expression'])]
    preview = dict(scope=key, cutoff=cutoff, cases=[
        dict(run_id=r['run_id'], name=r.get('name') or r.get('factor_id') or r['family'],
             family=r['family'], expression=r['expression'], status=r['status'],
             rankic=r['metrics'].get('rankic'), icir=r['metrics'].get('icir'),
             metric_start=r['context'].get('metric_start'), metric_end=r['context'].get('metric_end'),
             eligible_parent=r in parents) for r in rows])
    preview['version'] = content_hash(preview)
    return rows, parents, preview


def editable_window(expression):
    try:
        root = ast.parse(expression, mode='eval')
    except (SyntaxError, ValueError):
        return False
    return any(window_argument(call) is not None for call in ast.walk(root))


def window_argument(call):
    if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id in {'delay','ts_mean','ts_std','ts_delta','ts_sum','ts_min','ts_max','ema','ts_rank'}
            and len(call.args) == 2):
        arg = call.args[1]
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
            '在 params.branch 内填写 parent_run_id、expected_metric、falsifier（可检验的预期与否证条件）。'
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
    return dict(parent_run_id=parent['run_id'], comparison=parent['comparison'],edit=window_edit(parent['expression'],expression),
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
