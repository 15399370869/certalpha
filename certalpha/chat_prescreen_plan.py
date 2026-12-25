"""Build a single, reviewable chat prescreen without an LLM or a trial."""
from datetime import date

from .chat_workflow import WorkflowError, canonical_command
from .evaluation_protocol import (CHAT_HISTORY_NOTE, CHAT_HISTORY_REF, chat_history_window,
                                  default_protocol_ref, get_protocol)
from .trading_design import chat_parameters


DELIVERABLES = '一次预筛回执、分层诊断及可用的组合与基准证据'


def validation_text(horizon):
    return (f"按 {horizon} 日标签检验方向调整后的 RankIC、ICIR、覆盖率与换手，"
            "检查前视和五组等权分层的单调性、首尾组收益差。分层价差不代表可交易多空收益。"
            "预筛按注册协议判定，组合另看扣费后表现，信号更新与平滑仅用于组合。"
            "在「不足之处」列出样本差异、时点滞后和未核验证据。")


def complete_prescreen_text(plan):
    """Only supply descriptive fields for one prescreen. Never infer an execution input."""
    steps = plan.get('steps') if isinstance(plan, dict) else None
    if not isinstance(steps, list) or len(steps) != 1 or not isinstance(steps[0], dict):
        return plan
    cmd = steps[0].get('command')
    if not isinstance(cmd, dict) or cmd.get('action') != 'mine_factor' or cmd.get('mode', 'prescreen') != 'prescreen':
        return plan
    result = dict(plan)
    for key in ('validation', 'deliverables'):
        value = result.get(key)
        if isinstance(value, str) and value.strip():
            continue
        if isinstance(value, (list, dict)) and value:
            import json
            result[key] = json.dumps(value, ensure_ascii=False, allow_nan=False)
        elif key == 'deliverables':
            result[key] = DELIVERABLES
        else:
            protocol = get_protocol(default_protocol_ref('prescreen'))
            result[key] = validation_text(protocol['label']['horizon_trading_days'])
    return result


def prescreen_plan(form):
    if not isinstance(form, dict):
        raise WorkflowError('请填写预筛参数')

    def field(key, limit):
        value = form.get(key)
        if not isinstance(value, str) or not value.strip() or len(value.strip()) > limit:
            raise WorkflowError(f'{key} 不能为空或超过 {limit} 字符')
        return value.strip()

    name = field('name', 60)
    hypothesis = field('hypothesis', 200)
    expression = field('expression', 8000)
    family = field('family', 40)
    pool = field('universe', 20)
    from .index_pit_v1 import POOLS
    if pool != 'all' and pool not in POOLS:
        raise WorkflowError('请选择支持的预筛股票池')
    benchmark = '全市场无默认指数' if pool == 'all' else f'{POOLS[pool][1]}（{POOLS[pool][0]}）'
    ref = default_protocol_ref('prescreen')
    from .csmar_loader import _UNIVERSE_LIVE_START
    requested_start = date.fromisoformat(field('start_date', 10))
    live = _UNIVERSE_LIVE_START.get(pool)
    start = max(requested_start, live.date()) if live is not None else requested_start
    requested = date.fromisoformat(field('end_date', 10))
    historical = chat_history_window('csmar', pool, requested.isoformat())
    end = requested
    if historical:
        ref = CHAT_HISTORY_REF
        if pool != 'all':
            from .chat_index_scope import history_start
            start = date.fromisoformat(history_start(pool, requested_start.isoformat(), end.isoformat()))
    if start >= end:
        raise WorkflowError(f'有效起点 {start} 须早于结束日 {end}，请核对股票池和预筛区间')

    params = chat_parameters(form.get('direction'))
    design = params['trading_design']
    rebalance = form.get('rebalance_days')
    design.update(expected_holding_days=rebalance, rebalance_days=rebalance,
                  signal_update_days=form.get('signal_update_days'))
    design['selection']['top_n'] = form.get('top_n')
    window = form.get('smoothing_window')
    design['smoothing'] = {'method': 'none' if window == 1 else 'sma', 'window': window}
    command = canonical_command(dict(action='mine_factor', name=name, hypothesis=hypothesis,
        family=family, expression=expression, data_source='csmar', universe=pool,
        start_date=start.isoformat(), end_date=end.isoformat(), **params))
    cost = get_protocol(design['cost_assumption_ref'])['cost_model']
    scope = dict(interval=f'{start}..{end}', universe=pool, protocol=ref,
                 costs=design['cost_assumption_ref'], data_version='待运行时核验 CSMAR 数据快照',
                 code_version='待运行时核验代码版本')
    scope['申请区间'] = f'{requested_start} 至 {requested}' + (
        '（超出部分不执行）' if requested > end or requested_start < start else '')
    scope['组合费用'] = (f"佣金 {cost['commission_bps']} bp，最低 {cost['minimum_commission_cny']:g} 元，"
                       '另计价差、滑点、冲击和卖出印花税')
    scope['基准'] = benchmark + ('，数据完整时报告对照' if pool != 'all' else '')
    if historical:
        scope['结果用途'] = CHAT_HISTORY_NOTE
    if form.get('comparison'):
        scope['补充对照（本次不执行）'] = field('comparison', 400)
    title = '运行一次全区间历史研究' if historical else '运行一次开发期因子预筛'
    return dict(goal=f'预筛 {name}', hypothesis=hypothesis, scope=scope,
                validation=validation_text(design['label_horizon_days']), deliverables=DELIVERABLES,
                steps=[dict(title=title, command=command)])
