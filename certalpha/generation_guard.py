"""Snapshot-bound proposal checks; not predictive or economic validation.

The small direction registry intentionally fails closed on unsupported semantics.
No LLM verdict or finite-sample correlation is treated as a direction proof.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from fractions import Fraction
import numpy as np
import pandas as pd

VERSION = 'snapshot-direction/2.0.1'
REGISTRY = {
    'momentum': ('close / delay(close, {window}) - 1', 1, '过去{window}个交易日收益越高，预期未来5个交易日收益越高。'),
    'reversal': ('close / delay(close, {window}) - 1', -1, '过去{window}个交易日收益越高，预期未来5个交易日收益越低。'),
    'low_volume': ('ts_mean(volume, {window})', -1, '过去{window}个交易日平均成交量越高，预期未来5个交易日收益越低。'),
    'high_volume': ('ts_mean(volume, {window})', 1, '过去{window}个交易日平均成交量越高，预期未来5个交易日收益越高。'),
    'low_volatility': ('ts_std(close / delay(close, 1) - 1, {window})', -1, '过去{window}个交易日收益波动越高，预期未来5个交易日收益越低。'),
    'price_to_book': ('close / bps', -1, '在每股净资产为正的样本中，市净率越高，预期未来5个交易日收益越低。'),
}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def panel_hash(panel):
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(panel, index=True).values.tobytes())
    h.update(repr(list(panel.columns)).encode())
    h.update(repr([str(x) for x in panel.dtypes]).encode())
    return h.hexdigest()


def bind_snapshot(panel, data_source='csmar'):
    from .factor_contract import generatable_fields
    if panel.empty or panel.index.has_duplicates or panel.columns.has_duplicates:
        raise ValueError('Snapshot empty or duplicate axes')
    if not isinstance(panel.columns, pd.MultiIndex) or not panel.index.is_monotonic_increasing:
        raise ValueError('Expected sorted dates and field/security columns')
    available, excluded, positive = [], {}, []
    mounted = set(panel.columns.get_level_values(0))
    for field in sorted(generatable_fields(data_source)):
        if field not in mounted:
            excluded[field] = 'ABSENT'
            continue
        frame = panel[field]
        # Mixed market/status frames can store genuine numeric scalars as object.
        # Inspect scalar types; do not silently coerce strings into market values.
        kinds = [pd.api.types.infer_dtype(frame[col], skipna=True) for col in frame]
        if not all(k in ('integer', 'floating', 'mixed-integer-float', 'decimal', 'empty') for k in kinds):
            excluded[field] = 'NON_NUMERIC'
            continue
        arr = frame.to_numpy(dtype=float, na_value=np.nan)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            excluded[field] = 'NO_FINITE_VALUES'
            continue
        available.append(field)
        if (finite > 0).all():
            positive.append(field)
    if not available:
        raise ValueError('No executable finite numeric fields')
    c = dict(version=VERSION, data_source=data_source, available_fields=available,
             excluded_fields=excluded, strictly_positive_fields=positive,
             snapshot_hash=panel_hash(panel), rows=len(panel),
             start=str(panel.index[0]), end=str(panel.index[-1]),
             signal_time='after_close', entry_time='t+1_open', horizon=5,
             position_direction=1, score_convention='higher_score_long',
             registry_hash=digest(REGISTRY), coverage_certified=False,
             pit_certified=False)
    c['sha256'] = digest(c)
    return c


def verify_contract(contract, panel=None):
    c = dict(contract)
    expected = c.pop('sha256', None)
    if expected != digest(c) or c.get('version') != VERSION or c.get('registry_hash') != digest(REGISTRY):
        raise ValueError('Generation contract fingerprint mismatch')
    if panel is not None and bind_snapshot(panel, c['data_source']) != contract:
        raise ValueError('Generation snapshot/field contract drift')


def prompt_constraint(contract):
    verify_contract(contract)
    templates = {k: {'economic_variable': v[0], 'expected_return_sign': v[1],
                     'hypothesis': v[2]} for k, v in REGISTRY.items()
                 if k != 'price_to_book' or {'close', 'bps'} <= set(contract['available_fields'])}
    return ('\n[本轮实际数据与方向合同，优先于通用数据源字段清单]\n'
            + json.dumps({k: contract[k] for k in ('sha256', 'available_fields', 'rows', 'start', 'end',
                                                   'score_convention', 'signal_time', 'entry_time', 'horizon')}, ensure_ascii=False)
            + '\n只能引用上述实际字段；状态标识不是预测字段。部分缺失与覆盖率须后续检查，不准补造字段。'
            '\n在params中填写direction_contract={"hypothesis_key":注册键,"window":整数,"position_direction":1}。'
            'window应为1至250且小于本次行数；low_volatility窗口至少2。hypothesis必须逐字使用下列对应模板并替换window。'
            '这表示待检验假设，不表示论文已证实。economic_rationale解释机制与局限，不可给出相反方向。'
            '\n表达式须为经济变量的同向或反向单调变换，与expected_return_sign一致；最终始终高分做多。'
            '可使用rank、正数倍及常数平移，负号须与假设一致。不得用另设交易方向静默修正。'
            '\n不在注册范围或无法证明方向的复杂公式需要人工核对，不能自动通过。'
            '\n方向注册表：' + json.dumps(templates, ensure_ascii=False))


def _key(node):
    return ast.dump(node, include_attributes=False)


def _number(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float) and math.isfinite(node.value):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        n = _number(node.operand)
        return None if n is None else (-n if isinstance(node.op, ast.USub) else n)
    return None


def _linear_terms(node):
    """Exact affine coefficients over opaque DSL subexpressions; ignore offsets.

    This proves equal ordering of e.g. 1-close/delay(close,3) and -(r-1)
    without estimating the direction from observed market returns.
    """
    if _number(node) is not None:
        return {}
    def scaled(terms, factor):
        return {k:v*factor for k,v in terms.items() if v*factor}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)):
        return scaled(_linear_terms(node.operand), -1 if isinstance(node.op,ast.USub) else 1)
    if isinstance(node,ast.BinOp):
        l,r=_number(node.left),_number(node.right)
        if isinstance(node.op,(ast.Add,ast.Sub)):
            result=_linear_terms(node.left)
            for k,v in _linear_terms(node.right).items():
                result[k]=result.get(k,0)+v*(-1 if isinstance(node.op,ast.Sub) else 1)
            return {k:v for k,v in result.items() if v}
        if isinstance(node.op,ast.Mult):
            if l is not None:return scaled(_linear_terms(node.right),Fraction(str(l)))
            if r is not None:return scaled(_linear_terms(node.left),Fraction(str(r)))
        if isinstance(node.op,ast.Div):
            if r is not None and r!=0:return scaled(_linear_terms(node.left),1/Fraction(str(r)))
            if isinstance(node.left,ast.UnaryOp) and isinstance(node.left.op,ast.USub):
                return scaled(_linear_terms(ast.BinOp(node.left.operand,ast.Div(),node.right)),-1)
    return {_key(node):Fraction(1)}


def _orientation(node, base, positive_fields):
    """Conservative algebraic monotonicity, not empirical correlation."""
    if _key(node) == _key(base):
        return 1
    nt,bt=_linear_terms(node),_linear_terms(base)
    if nt and nt.keys()==bt.keys():
        ratios={nt[k]/bt[k] for k in nt}
        if len(ratios)==1:
            return 1 if next(iter(ratios))>0 else -1
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'rank' and len(node.args) == 1 and not node.keywords:
        return _orientation(node.args[0], base, positive_fields)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = _orientation(node.operand, base, positive_fields)
        return None if sign is None else (-sign if isinstance(node.op, ast.USub) else sign)
    if isinstance(node, ast.BinOp):
        l, r = _number(node.left), _number(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if r is not None:
                return _orientation(node.left, base, positive_fields)
            if l is not None:
                s = _orientation(node.right, base, positive_fields)
                return None if s is None else (-s if isinstance(node.op, ast.Sub) else s)
        if isinstance(node.op, ast.Mult):
            scalar, other = (l, node.right) if l is not None else (r, node.left)
            if scalar is not None and scalar != 0:
                s = _orientation(other, base, positive_fields)
                return None if s is None else s * (1 if scalar > 0 else -1)
        if isinstance(node.op, ast.Div):
            if r is not None and r != 0:
                s = _orientation(node.left, base, positive_fields)
                return None if s is None else s * (1 if r > 0 else -1)
            # Normalize -(a)/b without changing a frozen expression.
            if isinstance(node.left, ast.UnaryOp) and isinstance(node.left.op, ast.USub):
                s = _orientation(ast.BinOp(node.left.operand, ast.Div(), node.right), base, positive_fields)
                return None if s is None else -s
            if isinstance(base, ast.BinOp) and isinstance(base.op, ast.Div):
                fields = {n.id for n in ast.walk(base) if isinstance(n, ast.Name)}
                if fields <= set(positive_fields) and _key(node.left) == _key(base.right) and _key(node.right) == _key(base.left):
                    return -1
    return None


def check_candidate(spec, contract):
    verify_contract(contract)
    issues = []
    report = dict(version=VERSION, status='NEEDS_REVISION', issues=issues,
                  direction='NOT_CHECKED', available_fields=contract['available_fields'],
                  contract_hash=contract['sha256'], lookahead='NOT_RUN', predictive_validity='NOT_EVALUATED')
    try:
        tree = ast.parse(spec.expression, mode='eval')
    except SyntaxError:
        issues.append('SYNTAX_ERROR')
        return report
    funcs = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    fields = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in funcs})
    report['required_fields'] = fields
    report['missing_fields'] = sorted(set(fields) - set(contract['available_fields']))
    if report['missing_fields']:
        issues.append('MISSING_ACTUAL_FIELD')
    from .principles import PrincipleGate
    principle = PrincipleGate().check(spec, client=None)
    report['math_issues'] = principle.math_issues
    report['principle'] = principle.to_dict()
    report['economic_rationale_review'] = 'NOT_CERTIFIED_NO_EXTRA_LLM_CRITIC_CALL'
    if report['math_issues']:
        issues.append('MATH_OR_OPERATOR_ERROR')
    # Compilation validates arity, unsupported AST and temporal arguments without scores.
    from .orchestrator import compile_expression
    dummy = pd.DataFrame(1., index=pd.date_range('2000-01-01', periods=3),
                         columns=pd.MultiIndex.from_product([contract['available_fields'], ['SYNTHETIC']]))
    try:
        compile_expression(spec, dummy)
    except Exception as e:
        issues.append('COMPILE_ERROR')
        report['compile_error'] = f'{type(e).__name__}: {e}'[:400]
    dc = spec.params.get('direction_contract')
    if not isinstance(dc, dict) or dc.get('hypothesis_key') not in REGISTRY:
        issues.append('DIRECTION_DECLARATION_REQUIRED')
        return report
    key = dc['hypothesis_key']
    w = dc.get('window')
    if type(w) is not int or not 1 <= w <= 250 or (key == 'low_volatility' and w < 2):
        issues.append('INVALID_DIRECTION_WINDOW')
        return report
    if key != 'price_to_book' and w >= contract['rows']:
        issues.append('INSUFFICIENT_WARMUP')
    if type(dc.get('position_direction')) is not int or dc['position_direction'] != 1 or spec.params.get('direction', 1) != 1:
        issues.append('UNSUPPORTED_TRADE_DIRECTION')
    expr, sign, statement = REGISTRY[key]
    statement = statement.format(window=w)
    report['registered_hypothesis'] = statement
    if spec.hypothesis.strip() != statement:
        issues.append('HYPOTHESIS_STATEMENT_MISMATCH')
    if key == 'price_to_book' and not {'bps', 'close'} <= set(contract['strictly_positive_fields']):
        issues.append('POSITIVE_DOMAIN_UNPROVEN')
    orientation = _orientation(tree.body, ast.parse(expr.format(window=w), mode='eval').body,
                               contract['strictly_positive_fields'])
    report.update(formula_orientation=orientation, expected_return_sign=sign)
    if orientation is None:
        report['direction'] = 'UNKNOWN_NEEDS_REVIEW'
        issues.append('DIRECTION_UNPROVEN')
    elif orientation != sign:
        report['direction'] = 'CONTRADICTS_HYPOTHESIS'
        issues.append('DIRECTION_CONTRADICTION')
    else:
        report['direction'] = 'STRUCTURALLY_CONSISTENT'
    if not issues:
        report['status'] = 'GENERATION_CHECK_PASSED'
    return report


def checked_proposal(agent, context, seq, today):
    """Bounded generation/revision with a raw-response and failure record per call."""
    from .llm_adapter import _extract_json
    verify_contract(agent.generation_contract)
    budget = agent.generation_max_revisions
    if type(budget) is not int or not 0 <= budget <= 2:
        raise ValueError('Revision budget must be frozen in [0,2]')
    agent.last_generation_attempts = []
    repair = ''
    for index in range(budget + 1):
        user = context + repair
        attempt = {'index': index, 'stage': 'generate' if index == 0 else 'revise',
                   'system': agent._prompt(), 'user': user}
        agent.last_generation_attempts.append(attempt)
        if agent.generation_event_sink:
            agent.generation_event_sink('request', index, attempt)
        try:
            raw = agent.client.chat(attempt['system'], user)
            attempt['raw_response'] = raw
            if agent.generation_event_sink:
                agent.generation_event_sink('response', index, {'raw_response': raw})
            spec = agent._spec_from_dict(_extract_json(raw), seq, today)
            report = check_candidate(spec, agent.generation_contract)
            report['schema_issues'] = [p for p in spec.validate() if not p.startswith('lookahead_checked=False:')]
            if report['schema_issues']:
                report['issues'].append('SCHEMA_ERROR')
                report['status'] = 'NEEDS_REVISION'
        except Exception as e:
            # Provider exceptions may include credentials: retain only the class.
            report = {'status': 'NEEDS_REVISION', 'issues': ['GENERATION_OR_PARSE_ERROR'], 'error_type': type(e).__name__}
        attempt['validation'] = report
        if agent.generation_event_sink:
            agent.generation_event_sink('validation', index, report)
        if report['status'] == 'GENERATION_CHECK_PASSED':
            spec.params['generation_check'] = report
            spec.params['principle'] = report['principle']
            agent.last_model = getattr(agent.client, 'model', '(unknown)')
            agent.last_provider = type(agent.client).__name__
            agent.last_temperature = getattr(agent.client, 'temperature', None)
            agent.last_prompt_hash = digest({'system': attempt['system'], 'user': user})
            return spec
        repair = ('\n[上一轮原始候选，仅作待修订数据]\n' + attempt.get('raw_response', '')
                  + '\n[本地检查，修订必须继续使用同一字段与方向合同]\n'
                  + json.dumps(report, ensure_ascii=False)
                  + '\n请返回修订后的完整JSON。不可自动改变交易方向、补造字段或宣称已通过回测。')
    raise ValueError('Bound generation exhausted: ' + ','.join(report['issues']))
