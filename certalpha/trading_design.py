"""Generated trading design and append-only configuration trial identity."""
import json,os,uuid
from datetime import datetime,timezone
from pathlib import Path
from .evaluation_protocol import content_hash

VERSION='trading-design/v2'
PROMPT='''
[生成期交易设计 v2]
params.trading_design 必填：schema=trading-design/v2，label_horizon_days（预测期限），
expected_holding_days（计划持有/再平衡周期，不保证实际退出），rebalance_days，
signal_update_days（信号更新间隔），smoothing={method:none或sma,window:正整数}，
buffer={method:none}，cost_assumption_ref（本轮给定成本假设引用）。
selection={method:top_k,top_n:1至100的整数,weighting:equal} 必填，明确该因子的选股数量。
params.direction 必填且只能为 1 或 -1，表示原公式高分或低分买入。
持股数量和周期必须结合该因子的经济机制设定，并在 economic_rationale 中说明。
当前执行器要求 expected_holding_days=rebalance_days；不支持的退出/缓冲规则不得声称已执行。
none 的 window=1；sma 仅使用当时及之前信号。成本来源由账本校验器决定，模型不能填写为已核实。
同公式不同周期/平滑/缓冲均为独立试验，不允许只保留最优配置。
'''

def validate_design(value):
    d=json.loads(json.dumps(value,allow_nan=False))
    keys={'schema','label_horizon_days','expected_holding_days','rebalance_days','signal_update_days','smoothing','buffer','cost_assumption_ref'}
    if not isinstance(d,dict):raise ValueError('Incomplete trading design contract')
    if d.get('schema') == VERSION:
        keys.add('selection')
        selection = d.get('selection')
        if (not isinstance(selection,dict) or set(selection) != {'method','top_n','weighting'}
                or selection['method'] != 'top_k' or selection['weighting'] != 'equal'
                or type(selection['top_n']) is not int or not 1 <= selection['top_n'] <= 100):
            raise ValueError('Invalid factor selection strategy')
    if set(d)!=keys or d['schema'] not in {VERSION,'trading-design/v1'}:raise ValueError('Incomplete trading design contract')
    for k in ('label_horizon_days','expected_holding_days','rebalance_days','signal_update_days'):
        if type(d[k]) is not int or not 1<=d[k]<=252:raise ValueError('Invalid trading period: '+k)
    if d['expected_holding_days']!=d['rebalance_days']:raise ValueError('Unsupported independent holding/exit schedule')
    s=d['smoothing']
    if not isinstance(s,dict) or set(s)!={'method','window'} or s['method'] not in {'none','sma'} or type(s['window']) is not int or not 1<=s['window']<=252:raise ValueError('Unsupported smoothing rule')
    if s['method']=='none' and s['window']!=1:raise ValueError('No smoothing requires window=1')
    if d['buffer']!={'method':'none'}:raise ValueError('Buffer execution is not supported; cannot silently ignore it')
    if not isinstance(d['cost_assumption_ref'],str) or not d['cost_assumption_ref'].strip():raise ValueError('Missing cost assumption reference')
    return d

def chat_parameters(direction, design=None):
    """Expand the chat default before approval. Execution uses the approved object."""
    from .evaluation_protocol import default_protocol_ref, get_protocol
    if type(direction) is not int or direction not in (-1, 1):
        raise ValueError('预筛计划须事前指定 direction 为 1（高分买入）或 -1（低分买入）')
    cost = default_protocol_ref('portfolio')
    horizon = int(get_protocol(default_protocol_ref('prescreen'))['label']['horizon_trading_days'])
    if design is None:
        design = dict(schema=VERSION, label_horizon_days=horizon, expected_holding_days=horizon,
                      rebalance_days=horizon, signal_update_days=1, smoothing=dict(method='none', window=1),
                      buffer=dict(method='none'), selection=dict(method='top_k', top_n=30, weighting='equal'),
                      cost_assumption_ref=cost)
    d = validate_design(design)
    if d['schema'] != VERSION or d['label_horizon_days'] != horizon or d['cost_assumption_ref'] != cost:
        raise ValueError(f'交易设计须使用 {VERSION}、{horizon} 日标签和成本协议 {cost}')
    return dict(direction=direction, trading_design=d)


def identity(expression,design):
    from .factor_search.canonicalize import canonicalize
    formula=canonicalize(expression);d=validate_design(design)
    return dict(formula_family_hash=content_hash(formula),configuration_hash=content_hash({'formula':formula,'trading_design':d}),trading_design=d)

def apply_design(scores,design):
    d=validate_design(design);out=scores.copy()
    if d['smoothing']['method']=='sma':out=out.rolling(d['smoothing']['window'],min_periods=d['smoothing']['window']).mean()
    # Copy the last scheduled update including its NaNs; do not fill a missing update.
    for i in range(len(out)):
        if i % d['signal_update_days']:out.iloc[i]=out.iloc[i-i%d['signal_update_days']]
    return out

def register_trial(directory,expression,design, *, existing_trial_id=None):
    from . import trial_ledger
    meta=identity(expression,design)
    trial_id=existing_trial_id if existing_trial_id is not None else trial_ledger.increment(label='trading configuration',event_type='trading_configuration',
        family_id=meta['formula_family_hash'],ast_hash=meta['configuration_hash'],trial_kind='exploration')
    path=Path(directory)/'configuration_trials.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
    row=dict(event='registered',trial_id=trial_id,registered_at=datetime.now(timezone.utc).isoformat(),**meta)
    with path.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
    return row

def finish_trial(directory,registration,status,**details):
    row=dict(event='finished',trial_id=registration['trial_id'],configuration_hash=registration['configuration_hash'],status=status,details=details,at=datetime.now(timezone.utc).isoformat())
    with (Path(directory)/'configuration_trials.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
