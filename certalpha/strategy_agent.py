"""Read-only strategy observations with explicit scope and arrival provenance."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


CATALOG = {
    'reversal_20': {'name': '20 日反转', 'window': 21,
        'hypothesis': '短期价格压力可能回归；下跌本身不能证明未来反弹。',
        'formula': '-(close / close.shift(20) - 1)'},
    'low_volatility_60': {'name': '60 日低波动', 'window': 61,
        'hypothesis': '较低的已实现波动可能改善长期持仓的风险表现；需横截面和成本后验证。',
        'formula': '-std(close.pct_change(), 60, ddof=1)'},
    'trend_ma20': {'name': '20 日趋势观察', 'window': 20,
        'hypothesis': '价格相对均线的位置描述趋势状态，不能单独证明可交易收益。',
        'formula': 'close / mean(close, 20) - 1'},
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def timestamp(value):
    try:
        parsed = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    except (ValueError, TypeError):
        raise ValueError('分析时点须为带时区的 ISO 时间') from None
    if parsed.tzinfo is None:
        raise ValueError('分析时点必须包含时区')
    return parsed.astimezone(timezone.utc)


def validate_task(value):
    if not isinstance(value, dict) or set(value) != {'stocks', 'as_of', 'signal_date', 'horizon_sessions', 'strategies'}:
        raise ValueError('策略任务字段必须明确：标的、分析时点、信号交易日、持有期和策略')
    stocks = value['stocks']
    if (not isinstance(stocks, list) or not 1 <= len(stocks) <= 4
            or any(not isinstance(c, str) or re.fullmatch(r'[036]\d{5}', c) is None for c in stocks)
            or len(set(stocks)) != len(stocks)):
        raise ValueError('请选择 1–4 个不重复的六位 A 股代码；其他市场暂不支持')
    selected = value['strategies']
    if (not isinstance(selected, list) or not 1 <= len(selected) <= 3
            or any(not isinstance(k, str) or k not in CATALOG for k in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError('请选择有效且不重复的策略')
    horizon = value['horizon_sessions']
    if type(horizon) is not int or not 1 <= horizon <= 252:
        raise ValueError('持有期须为 1–252 个交易日')
    day = value['signal_date']
    try:
        if not isinstance(day, str) or datetime.strptime(day, '%Y-%m-%d').strftime('%Y-%m-%d') != day:
            raise ValueError()
    except ValueError:
        raise ValueError('信号交易日格式须为 YYYY-MM-DD') from None
    at = timestamp(value['as_of'])
    if at > datetime.now(timezone.utc):
        raise ValueError('分析时点不能晚于当前实际时间')
    if day > at.astimezone(ZoneInfo('Asia/Shanghai')).date().isoformat():
        raise ValueError('信号交易日不能晚于分析时点')
    task = {'stocks': stocks, 'as_of': at.isoformat(), 'signal_date': day,
            'horizon_sessions': horizon, 'strategies': selected}
    return deepcopy(task)


def bind_task(value, previous=None):
    if value is None:
        if previous:
            return bind_task(previous['parameters'], previous)
        return deepcopy(previous)
    clean = validate_task(value)
    bound = {'schema': 'strategy-task/v1', 'parameters': clean,
             'task_hash': digest(clean), 'strategy_hash': digest({k: CATALOG[k] for k in clean['strategies']})}
    if previous and previous != bound:
        raise ValueError('本会话策略范围已固定；更换标的、时点、策略或持有期请新建会话')
    return bound


def guard_command(task, command):
    """No model command can widen scope or acquire effect authority."""
    if not task:
        return
    from .chat_workflow import EFFECT_ACTIONS, CONTROL_ACTIONS
    action = command.get('action')
    if action in EFFECT_ACTIONS | CONTROL_ACTIONS:
        raise ValueError('策略问股为只读分析；预筛请新建研究计划，严格确认请使用独立确认队列')
    if action not in {'reply','assess_strategy'}:
        raise ValueError('策略问股仅能使用当前时点行情凭证；外部检索和历史实验查询不在本任务允许范围')
    if action == 'assess_strategy' and set(command) != {'action'}:
        raise ValueError('策略评估只能使用服务器已固定的任务范围，不能由模型覆盖参数')


def guard_question(task, text):
    if task:
        mentioned = set(re.findall(r'(?<!\d)[036]\d{5}(?!\d)', text))
        if mentioned - set(task['parameters']['stocks']):
            raise ValueError('消息涉及任务范围外的股票。请新建会话并明确选择全部比较标的，当前任务未执行。')


def load_market_bundle(stocks=None):
    """Only an operator-selected bundle can supply data; no model paths/URLs."""
    location = os.environ.get('CERTALPHA_AGENT_DATA_BUNDLE', '').strip()
    if not location:
        raise ValueError('尚未接入带来源、版本和到达凭证的行情数据，请先同步已授权行情。')
    path = Path(location).resolve()
    raw = path.read_bytes()
    doc = json.loads(raw)
    if not isinstance(doc,dict):raise ValueError('策略行情包必须是对象')
    required = {'schema', 'source', 'data_version', 'price_basis', 'panel'}
    if doc.get('schema')=='strategy-market-bundle/v2':required.add('source_files')
    if set(doc) != required or doc['schema'] not in {'strategy-market-bundle/v1','strategy-market-bundle/v2'}:
        raise ValueError('策略行情包格式无效')
    if not all(isinstance(doc[k], str) and doc[k].strip() for k in ('source','data_version','price_basis')):
        raise ValueError('行情包缺少来源、版本或价格口径')
    ref = doc['panel']
    if not isinstance(ref, dict) or set(ref) != {'path','sha256'}:
        raise ValueError('行情面板须绑定路径和 SHA-256')
    panel_path = (path.parent / ref['path']).resolve()
    if not panel_path.is_relative_to(path.parent):
        raise ValueError('行情路径超出凭证目录')
    panel_bytes = panel_path.read_bytes()
    if hashlib.sha256(panel_bytes).hexdigest() != ref['sha256']:
        raise ValueError('行情面板指纹不符')
    source_files=doc.get('source_files',[])
    if doc['schema'].endswith('/v2') and (not isinstance(source_files,list) or not source_files):
        raise ValueError('转换行情缺少原始凭证')
    for source in source_files:
        location=(path.parent/source['path']).resolve()
        if not location.is_relative_to(path.parent) or hashlib.sha256(location.read_bytes()).hexdigest()!=source['sha256']:
            raise ValueError('原始来源凭证缺失或变化')
    import io
    # Fingerprint all source bytes, deserialize only the requested securities.
    columns = None
    if stocks:
        import pyarrow.parquet as pq
        names = pq.ParquetFile(io.BytesIO(panel_bytes)).schema_arrow.names
        required_fields = ("close", "available_at", "is_suspended", "has_market_row")
        wanted = {str((field, code)) for field in required_fields for code in stocks}
        columns = [name for name in names if name in wanted]
        if not columns:
            raise ValueError("标的未在行情覆盖范围内")
    panel = pd.read_parquet(io.BytesIO(panel_bytes), columns=columns)
    if (not isinstance(panel.index, pd.DatetimeIndex) or panel.index.tz is not None or panel.index.hasnans
            or panel.index.has_duplicates or not panel.index.is_monotonic_increasing
            or not panel.index.equals(panel.index.normalize())):
        raise ValueError('行情日期必须唯一递增')
    if not isinstance(panel.columns, pd.MultiIndex) or panel.columns.nlevels != 2 or panel.columns.has_duplicates:
        raise ValueError('行情须使用字段、六位代码两级列')
    if not {'close','available_at','is_suspended','has_market_row'} <= set(panel.columns.get_level_values(0)):
        raise ValueError('行情缺少收盘价、逐条实际到达时间或停牌状态')
    return panel, {'source':doc['source'], 'data_version':doc['data_version'],
                   'price_basis':doc['price_basis'], 'bundle_sha256':hashlib.sha256(raw).hexdigest(),
                   'panel_sha256':ref['sha256']}


def assess(task, loader=None, expected_evidence=None):
    p = validate_task(task['parameters'])
    if task.get('task_hash') != digest(p) or task.get('strategy_hash') != digest({k:CATALOG[k] for k in p['strategies']}):
        raise ValueError('任务或策略版本指纹变化，请建立新任务')
    result = {'schema':'strategy-observation/v1', 'task_hash':task['task_hash'],
              'parameters':p, 'status':'data_insufficient', 'observations':[], 'missing':[],
              'evidence':{}, 'formal_confirmation':'not_assessed', 'trade_authority':False}
    try:
        panel, evidence = loader() if loader else load_market_bundle(p["stocks"])
        from .strategy_calendar import expected_sessions
        calendars, calendar_errors, hashes = {}, {}, {}
        for key in p['strategies']:
            try:
                dates, used = expected_sessions(p['signal_date'], CATALOG[key]['window'])
                calendars[key] = pd.DatetimeIndex(dates)
                hashes.update(used)
            except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
                calendar_errors[key] = str(exc)
        evidence = {**evidence, 'calendar_sha256':hashes}
        result['evidence'] = evidence
        if expected_evidence and evidence != expected_evidence:
            raise ValueError('行情来源、版本或内容已变化，请新建任务；当前任务不静默接受修订数据')
        day = pd.Timestamp(p['signal_date'])
        prefix = panel.loc[:day]
        for code in p['stocks']:
            for key in p['strategies']:
                spec = CATALOG[key]
                row = {'stock':code, 'strategy':key, 'name':spec['name'], 'status':'data_insufficient',
                       'hypothesis':spec['hypothesis'], 'formula':spec['formula'], 'conditions_met':[],
                       'conditions_missed':[], 'value':None, 'direction':'undetermined',
                       'invalidation':'行情修订、价格口径改变或新风险事件须重新评估；此观察不构成买卖许可'}
                try:
                    if key in calendar_errors:
                        raise ValueError(calendar_errors[key])
                    required = calendars[key]
                    if code not in prefix['close'].columns:
                        raise ValueError('标的未在行情覆盖范围内')
                    history = prefix.reindex(required)
                    earliest = required.tz_localize('Asia/Shanghai').tz_convert('UTC') + pd.Timedelta(hours=15)
                    def received(value):
                        try:
                            return timestamp(value)
                        except ValueError:
                            return pd.NaT
                    arrivals = pd.to_datetime(history['available_at'][code].map(received),utc=True)
                    on_time = arrivals.le(pd.Timestamp(p['as_of'])) & arrivals.ge(earliest)
                    states = history['is_suspended'][code]
                    suspended = states.map(lambda v: isinstance(v,(bool,np.bool_)) and bool(v)) & on_time
                    observed = history['has_market_row'][code].eq(True).fillna(False)
                    row['missing_sessions'] = required[~observed & ~suspended].strftime('%Y-%m-%d').tolist()
                    row['suspended_sessions'] = required[suspended].strftime('%Y-%m-%d').tolist()
                    if suspended.at[day]:
                        row['status'] = 'trade_blocked'
                        row['conditions_missed'].append('信号日明确停牌；不计算交易方向')
                        result['observations'].append(row)
                        continue
                    issues = []
                    if row['missing_sessions']:
                        issues.append('缺少交易日行情：'+'、'.join(row['missing_sessions']))
                    if row['suspended_sessions']:
                        issues.append('历史窗口含明确停牌日：'+'、'.join(row['suspended_sessions']))
                    inside = prefix.loc[required[0]:day]
                    unexpected = inside.index.difference(required)
                    extra = inside.loc[unexpected, ('has_market_row',code)].eq(True).fillna(False)
                    if extra.any():
                        issues.append('休市日出现行情记录：'+'、'.join(extra.index[extra].strftime('%Y-%m-%d')))
                    if issues:
                        raise ValueError('；'.join(issues))
                    if not isinstance(states.at[day], (bool,np.bool_)):
                        raise ValueError('信号日停牌状态未知')
                    close = history['close'][code].astype(float)
                    invalid = ~np.isfinite(close) | (close <= 0)
                    if invalid.any():
                        raise ValueError('价格缺失或非法：'+'、'.join(required[invalid].strftime('%Y-%m-%d')))
                    if arrivals.isna().any() or (arrivals > pd.Timestamp(p['as_of'])).any():
                        raise ValueError('到达凭证缺失或晚于分析时点')
                    if (arrivals.array < earliest).any():
                        raise ValueError('日线到达凭证早于当日收盘，不能用于决策')
                    row['conditions_met'] = ['历史价格窗口完整', '全部依赖数据在分析时点已到达']
                    row['status'] = 'observation_only'
                    if key == 'reversal_20':
                        value = -(close.iloc[-1]/close.iloc[0]-1)
                        row['direction'] = 'reversal_setup' if value > 0 else 'not_triggered'
                    elif key == 'low_volatility_60':
                        value = -close.pct_change(fill_method=None).dropna().std(ddof=1)
                        row['direction'] = 'requires_cross_section_comparison'
                    else:
                        value = close.iloc[-1]/close.mean()-1
                        row['direction'] = 'above_ma20' if value > 0 else 'at_or_below_ma20'
                    row['value'] = float(value)
                    row['last_price'] = float(close.iloc[-1])
                    row['data_available_at'] = arrivals.max().isoformat()
                except (ValueError,KeyError,TypeError) as exc:
                    row['conditions_missed'].append(str(exc))
                result['observations'].append(row)
        if all(r['status'] != 'data_insufficient' for r in result['observations']):
            result['status'] = 'observed'
        else:result['missing'] = ['部分策略数据不足，不能合成为方向性共识']
    except (OSError,ValueError,KeyError,TypeError) as exc:
        result['missing'] = [str(exc)]
    result['evidence_hash'] = digest(result)
    return result


def render_observation(result):
    p = result['parameters']
    text = [f"策略观察：{', '.join(p['stocks'])}；信号日 {p['signal_date']}；持有期 {p['horizon_sessions']} 个交易日。"]
    states = {'trade_blocked':'明确停牌，交易受阻', 'observation_only':'已完成条件观察', 'data_insufficient':'数据不足'}
    directions = {'reversal_setup':'出现历史下跌条件', 'not_triggered':'反转条件未触发',
                  'requires_cross_section_comparison':'需要横截面比较', 'above_ma20':'高于20日均线',
                  'at_or_below_ma20':'不高于20日均线', 'undetermined':'无法判断方向'}
    for row in result['observations']:
        text.append(f"{row['stock']} · {row['name']}：{states[row['status']]}；{directions[row['direction']]}。"
                    + '；'.join(row['conditions_missed']))
    text.extend(result['missing'])
    text.append('当前为数据与条件观察，尚未完成成本后回测、账户可交易检查或严格确认。')
    return '\n\n'.join(text)
