"""Verified paired exploration journals -> bounded decision feedback."""
from __future__ import annotations
import math
from .evaluation_protocol import content_hash

FAILURE_CATEGORIES = {'technical_error', 'data_insufficient', 'statistical_insufficient', 'economic_increment_insufficient'}
DELTA_FIELDS = {'delta_net_utility', 'delta_turnover', 'delta_cost', 'delta_risk',
                'delta_explicit_fee', 'delta_executed_turnover'}
FORBIDDEN = {'holdout', 'final', 'confirm', 'confirmation', 'forward', 'forward_final', 'independent_history', 'mixed', 'unknown'}

def finite(v):
    return type(v) in (int, float) and math.isfinite(v)

def reject_sealed(value):
    """Reject the whole record, including free-text channels, on sealed provenance."""
    if isinstance(value, dict):
        for k, v in value.items():
            key = str(k).lower()
            if key in {'partition', 'phase', 'evidence_track', 'source_partition'} and str(v).lower() in FORBIDDEN:
                raise ValueError('Sealed or unknown feedback provenance')
            if key in {'holdout_touched', 'final_touched', 'forward_touched'} and v is not False:
                raise ValueError('Sealed observations touched')
            if any(key.startswith(p) for p in ('holdout_', 'final_', 'forward_', 'confirm_')) and key not in {'holdout_touched','final_touched','forward_touched','holdout_start'}:
                raise ValueError('Sealed nested result')
            reject_sealed(v)
    elif isinstance(value, (list, tuple)):
        for v in value: reject_sealed(v)

def interval_record(raw, metric):
    if not isinstance(raw, dict): return {'status':'not_estimated', 'metric':metric}
    reject_sealed(raw)
    if raw.get('status') != 'estimated':
        return {'status':'not_estimated', 'metric':metric}
    required = ('low','high','level','n_days','block_days','draws','seed')
    if not all(finite(raw.get(k)) for k in required) or raw['low'] > raw['high'] or not 0 < raw['level'] < 1:
        raise ValueError('Invalid confidence interval')
    if any(type(raw[k]) is not int or raw[k] < 1 for k in ('n_days','block_days','draws')) or type(raw['seed']) is not int:
        raise ValueError('Invalid resampling metadata')
    if raw.get('metric') != metric or raw.get('method') != 'paired moving block bootstrap':
        raise ValueError('Interval metric/method mismatch')
    return {k:raw[k] for k in (*required,'metric','method','status')} | {'boundary':'descriptive exploration; not adjusted for adaptive search'}

def paired_feedback(candidate_id, *, baseline, augmented, scope, pool, expression='',
                    block=5, seed=20261103, risk_metric=None):
    """No search/LLM calls. Require intact journals and explicitly permitted scope."""
    from .research_feedback import ResearchFeedback
    from .contribution_loop import paired_journal_delta, allowed
    from .incremental_value import _block_bootstrap_ci
    from .trade_journal import validate_journal
    import numpy as np
    import pandas as pd
    import copy
    scope, pool = copy.deepcopy(scope), copy.deepcopy(pool)
    reject_sealed(scope); reject_sealed(pool); allowed(scope)
    if type(block) is not int or block < 1 or type(seed) is not int: raise ValueError('Invalid bootstrap config')
    if not pool or any(not all(k in f for k in ('factor_id','expression','params','weight','version')) for f in pool):
        raise ValueError('Pool requires factor expression, params, weight and version')
    if any(not f['expression'] or not f['version'] or not isinstance(f['params'],dict) or not finite(f['weight']) for f in pool):raise ValueError('Invalid pool formula/params/weight/version')
    if len({f['factor_id'] for f in pool})!=len(pool): raise ValueError('Duplicate pool factors')
    if risk_metric not in (None,'max_drawdown'): raise ValueError('Unsupported preselected risk metric')
    dates=baseline['dates']
    if not dates or dates[0]!=scope['metric_start'] or dates[-1]!=scope['metric_end']:
        raise ValueError('Journal dates do not match declared scope')
    for j in (baseline,augmented): reject_sealed(j.get('identity',{})); validate_journal(j)
    value=paired_journal_delta(baseline,augmented,dates,block=block,seed=seed)
    if scope['protocol_hash'] != baseline['identity']['protocol_hash']:
        raise ValueError('Declared protocol differs from journal protocol')
    scope['rebalance_days'] = baseline['identity']['rebalance_days']
    scope['cost_model'] = baseline['identity']['effective_policy']
    pool_hash=content_hash(pool)
    b,a=baseline['daily'],augmented['daily']
    dd=lambda j: float(np.max(1-(x:=np.array([j['initial_cash_cents']]+[r['equity_cents'] for r in j['daily']],dtype=float))/np.maximum.accumulate(x)))
    risk=dd(augmented)-dd(baseline) if risk_metric else None
    ci=value['ci95']
    intervals={'delta_net_utility':{'status':'not_estimated','metric':'delta_net_utility'}}
    if ci is not None:
        intervals['delta_net_utility']=dict(status='estimated',metric='delta_net_utility',low=ci[0],high=ci[1],level=.95,
            method='paired moving block bootstrap',n_days=len(dates),block_days=block,draws=2000,seed=seed)
    category='statistical_insufficient' if ci is None or ci[0]<=0<=ci[1] else ('economic_increment_insufficient' if ci[1]<0 else '')
    definition={'utility':'mean paired daily net return','utility_unit':'return_fraction_per_session',
        'turnover':'sum(buy_notional+sell_notional)/initial_capital','turnover_unit':'capital_multiple_over_window',
        'cost':'commission+stamp_tax only; spread/slippage embedded in fill prices; not total trading friction',
        'cost_unit':'fraction_of_initial_capital_over_window','risk':risk_metric or 'not_preselected',
        'risk_unit':'drawdown_fraction; positive means worse','difference':'augmented_minus_baseline'}
    delta={'delta_net_utility':value['delta_net_utility'],'delta_turnover':value['delta_executed_turnover'],
        'delta_cost':value['delta_explicit_fee'],'delta_risk':risk,
        'delta_explicit_fee':value['delta_explicit_fee'],'delta_executed_turnover':value['delta_executed_turnover']}
    reason='当前探索条件下，净增量尚未建立；不能外推其他持有周期或股票池。'
    if category=='economic_increment_insufficient':reason='当前探索条件下净增量为负；费用差仅包括显式费用，尚不能据此断言全部下降由换手造成。'
    if not category:reason='当前探索条件下净增量区间为正；属于自适应探索观察，不代表独立确证。'
    suggestion='样本或统计证据不足时，优先在获准探索范围补充观测。'
    if value['delta_net_utility']<0 and value['delta_executed_turnover']>0 and value['delta_explicit_fee']>0:
        suggestion='可将信号平滑或交易缓冲登记为待检验假设；费用归因尚未确证，不自动修改参数。'
    from .cost_evidence import ledger_cost
    cost_sources={"baseline":ledger_cost(baseline),"augmented":ledger_cost(augmented)}
    return ResearchFeedback(candidate_id,cost_evidence=cost_sources,expression=expression,stage='paired_net_increment',partition='exploration',
        scope=scope,baseline_id=pool_hash,baseline_pool_hash=pool_hash,delta_metrics=delta,
        metric_definitions=definition,confidence_interval=intervals,failure_category=category,
        evidence_ids=[content_hash({'scope':scope,'pool_hash':pool_hash,'definition':definition,'block':block,'seed':seed}),baseline['sha256'],augmented['sha256']],
        metrics={'n_days':len(dates),'net_return':augmented['daily'][-1]['equity_cents']/augmented['initial_cash_cents']-1},
        reason=reason,suggested_next_action=suggestion,research_status=value['verdict'])
