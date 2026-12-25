"""Static candidate checks; never execute expressions or claim economic validity."""
from __future__ import annotations

import ast
import re

ARITIES = {name: (n,) for name, n in {
    'rank': 1, 'abs': 1, 'sign': 1, 'delay': 2, 'ts_mean': 2,
    'ts_std': 2, 'ts_delta': 2, 'corr': 3, 'ts_sum': 2, 'ts_max': 2,
    'ts_min': 2, 'ts_quantile': 3, 'ts_count': 2, 'ema': 2,
    'ts_rank': 2, 'idx_max': 2, 'idx_min': 2, 'resi': 2,
    'rsquare': 2, 'wma': 2, 'clip': 3,
}.items()}
ARITIES['slp'] = (1, 2)  # delta_p has a genuine implementation default.


def check_call_arity(node: ast.Call) -> None:
    name = node.func.id if isinstance(node.func, ast.Name) else ''
    allowed = ARITIES.get(name)
    if allowed and (len(node.args) not in allowed or node.keywords):
        hint = ('；rank(x) 是横截面排序，ts_rank(x, window) 是时序排序。'
                '须根据经济假设选择，不得自动删除窗口或替换算子。') if name == 'rank' else ''
        raise ValueError(f'算子 {name} 参数个数应为 {"/".join(map(str, allowed))}, '
                         f'实际 {len(node.args)}（不支持关键字参数）{hint}')


def _constant(node):
    return node[0] == 'const'


def _simplify(node):
    """Limited identities on the defined domain, not a general CAS or data test."""
    if isinstance(node, ast.Constant):
        return ('const', node.value)
    if isinstance(node, ast.Name):
        return ('field', node.id)
    if isinstance(node, ast.UnaryOp):
        x = _simplify(node.operand)
        if isinstance(node.op, ast.UAdd):
            return x
        if _constant(x):
            return ('const', -x[1] if x[1] is not None else None)
        return x[1] if x[0] == 'neg' else ('neg', x)
    if isinstance(node, ast.BinOp):
        a, b = _simplify(node.left), _simplify(node.right)
        op = type(node.op).__name__
        if op in ('Div', 'Mod') and b == ('const', 0):
            raise ValueError('公式存在可静态确定的除零分母')
        if op == 'Sub' and a == b:
            return ('const', 0)
        if op == 'Sub' and a[0] == 'Add' and a[2] == b:
            return a[1]
        if op == 'Div' and a == b:
            return ('const', 1)
        if op == 'Div' and a == ('neg', b):
            return ('const', -1)
        if op == 'Mult' and ('const', 0) in (a, b):
            return ('const', 0)
        if op in ('Add', 'Sub') and b == ('const', 0):
            return a
        if op == 'Add' and a == ('const', 0):
            return b
        if _constant(a) and _constant(b):
            # Value None denotes constant ranks with universe-dependent magnitude.
            if a[1] is None or b[1] is None:
                return ('const', None)
            operations = {'Add': lambda: a[1]+b[1], 'Sub': lambda: a[1]-b[1],
                          'Mult': lambda: a[1]*b[1], 'Div': lambda: a[1]/b[1],
                          'Mod': lambda: a[1]%b[1]}
            if op in operations:
                return ('const', operations[op]())
            return ('const', None)  # Do not evaluate powers.
        return (op, a, b)
    if isinstance(node, ast.Call):
        name = node.func.id
        args = tuple(_simplify(a) for a in node.args)
        if len(args) > 1 and args[1] == ('const', 1):
            if name in ('ts_mean', 'ts_sum', 'ts_min', 'ts_max', 'wma', 'ema'):
                return args[0]
            if name in ('ts_rank', 'idx_max', 'idx_min'):
                return ('const', 1)
            if name in ('ts_std', 'resi', 'rsquare'):
                raise ValueError(f'{name} 的单点窗口无法产生有效统计因子')
        if name == 'corr' and args[2] == ('const', 1):
            raise ValueError('corr 的单点窗口无法产生有效统计因子')
        if name in ('rank', 'abs', 'sign') and _constant(args[0]):
            return ('const', None)
        return (name, *args)
    return ('unknown', ast.dump(node))


def _dependencies(node):
    """Only fields surviving the limited identities in _simplify."""
    if node[0] == 'field':
        yield node[1]
    else:
        for child in node[1:]:
            if isinstance(child, tuple):
                yield from _dependencies(child)


def validate_formula(expression: str, *, required_fields=None) -> dict:
    from .export_jq import normalize_expression
    from .orchestrator import _validate_expression_ast
    expr = normalize_expression(expression)
    if not expr or len(expr) > 8000:
        raise ValueError('公式为空或超过 8000 字符限制')
    _validate_expression_ast(expr)
    tree = ast.parse(expr, mode='eval')
    fields = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)
                     and n.id not in ARITIES})
    simplified = _simplify(tree.body)
    if _constant(simplified):
        raise ValueError('公式在有效值域退化为常数或无截面区分度；缺失/零值不会使其成为有效信号。'
                         '请重新核对经济假设与可观测变量，不能仅删除 rank 的多余参数。')
    if required_fields is not None:
        if (not isinstance(required_fields, list) or not required_fields
                or any(not isinstance(f, str) for f in required_fields)):
            raise ValueError('observable_fields 必须是非空字段名列表')
        absent = sorted(set(required_fields) - set(fields))
        if absent:
            raise ValueError('公式未引用经济假设声明的可观测字段: ' + ', '.join(absent))
        cancelled = sorted(set(required_fields) - set(_dependencies(simplified)))
        if cancelled:
            raise ValueError('公式中声明的字段在化简后没有影响: ' + ', '.join(cancelled))
    return {'ok': True, 'expression': expr, 'fields': fields,
            'economic_validation': 'NOT_PROVEN', 'data_availability': 'NOT_CHECKED'}


def reply_expressions(text: str) -> list[str]:
    """Read code-delimited DSL candidates and standalone DSL lines, not prose."""
    candidates = re.findall(r'```(?:\w+)?\s*\n(.*?)```|`([^`\n]+)`', text, re.S)
    raw = [a or b for a, b in candidates]
    raw += re.sub(r'```.*?```', '', text, flags=re.S).splitlines()
    found = []
    for item in raw:
        item = re.sub(r'^(?:expression|expr|factor|alpha|表达式|公式)\s*[:=：]\s*', '', item.strip())
        if (re.match(r'^[A-Za-z0-9_+*/%().,\s\-]+$', item)
                and re.search(r'\b(?:' + '|'.join(ARITIES) + r')\s*\(', item)
                and '...' not in item and item not in found):
            found.append(item)
    return found


def check_visible_candidate(text: str, expression: str) -> None:
    """Compare DSL syntax trees, without treating variable definitions as candidates."""
    from .export_jq import normalize_expression
    sections = re.split(r'(?m)^\s*[#*\s]*(?:4[.、．)]\s*)?因子表达式[：:*\s]*', text, maxsplit=1)
    if len(sections) == 2:
        block = re.split(r'(?m)^\s*[#*\s]*(?:5[.、．)]|已知失效场景|原理)', sections[1], maxsplit=1)[0]
        visible = reply_expressions(block)
    else:
        visible = reply_expressions(text)
        if len(visible) != 1:
            return
    def tree(expr):
        return ast.dump(ast.parse(normalize_expression(expr), mode='eval'))
    if visible and tree(expression) not in {tree(expr) for expr in visible}:
        raise ValueError('正文因子表达式与 contract.expression 不一致，请同步主候选。')
