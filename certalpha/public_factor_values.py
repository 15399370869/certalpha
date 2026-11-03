"""Local, causal Qlib-style operators for research feature inputs (not Qlib certification)."""
from __future__ import annotations

import ast
import re
from functools import lru_cache

import numpy as np
import pandas as pd

SUPPORTED = {'Ref', 'Mean', 'Std', 'Sum', 'Max', 'Min', 'Quantile', 'Rank', 'Corr',
             'Abs', 'Log', 'Greater', 'Less', 'IdxMax', 'IdxMin', 'Slope', 'Rsquare', 'Resi'}
ARITY = {'Ref': 2, 'Mean': 2, 'Std': 2, 'Sum': 2, 'Max': 2, 'Min': 2,
         'Quantile': 3, 'Rank': 2, 'Corr': 3, 'Abs': 1, 'Log': 1,
         'Greater': 2, 'Less': 2, 'IdxMax': 2, 'IdxMin': 2, 'Slope': 2, 'Rsquare': 2, 'Resi': 2}


def parse_expression(expression):
    tree = ast.parse(re.sub(r'\$([a-zA-Z_][a-zA-Z_0-9]*)', r'field_\1', expression), mode='eval')
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.Name,
               ast.Constant, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub,
               ast.UAdd, ast.Gt, ast.Lt)
    fields = set()
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(f'unsupported expression node: {type(node).__name__}')
        if isinstance(node, ast.Name):
            if node.id.startswith('field_'):
                fields.add(node.id[6:])
            elif node.id not in SUPPORTED:
                raise ValueError(f'unsupported operator: {node.id}')
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in SUPPORTED or node.keywords:
                raise ValueError('invalid function call')
            if len(node.args) != ARITY[node.func.id]:
                raise ValueError('invalid operator arity')
            if node.func.id not in {'Abs', 'Log', 'Greater', 'Less'}:
                window = node.args[2] if node.func.id == 'Corr' else node.args[1]
                if not isinstance(window, ast.Constant) or type(window.value) is not int or not 1 <= window.value <= 252:
                    raise ValueError('future reference or invalid literal window')
    return tree, fields


def rolling_index(frame, window, maximum):
    """Qlib's one-based first extremum position, including its first-NaN behavior."""
    values = frame.to_numpy(dtype=float)
    t, n = values.shape
    best = np.full((t, n), -np.inf if maximum else np.inf)
    positions = np.full((t, n), np.nan)
    missing_seen = np.zeros((t, n), dtype=bool)
    finite_seen = np.zeros((t, n), dtype=bool)
    days = np.arange(t)[:, None]
    for lag in range(window - 1, -1, -1):
        if lag >= t:
            continue
        value = values[:t-lag] if lag else values
        section = slice(lag, t)
        missing = np.isnan(value)
        update = (~missing_seen[section]) & (missing | ((value > best[section]) if maximum else (value < best[section])) | np.isnan(positions[section]))
        ordinal = np.minimum(days[section] + 1, window) - lag
        positions[section] = np.where(update, ordinal, positions[section])
        best[section] = np.where(update, value, best[section])
        missing_seen[section] |= missing
        finite_seen[section] |= ~missing
    positions[~finite_seen] = np.nan
    return pd.DataFrame(positions, index=frame.index, columns=frame.columns)


def rolling_regression(frame, window, kind):
    # OLS against session positions, preserving gaps in x when y is missing.
    # This is our implementation; scalar OLS and prefix tests validate it locally.
    y = frame.astype(float)
    x = pd.DataFrame(np.broadcast_to(np.arange(len(y), dtype=float)[:, None], y.shape), index=y.index, columns=y.columns).where(y.notna())
    def total(value):
        return value.rolling(window, min_periods=1).sum()
    count = y.rolling(window, min_periods=1).count()
    sx, sy = total(x), total(y)
    sxx, sxy, syy = total(x*x), total(x*y), total(y*y)
    vx, vy, cov = sxx - sx*sx/count, syy - sy*sy/count, sxy - sx*sy/count
    slope = cov / vx.where(vx > 0)
    if kind == 'Slope':
        result = slope
    elif kind == 'Resi':
        result = y - sy/count - slope*(x - sx/count)
    else:
        result = (cov*cov/(vx*vy)).clip(0, 1)
        result = result.mask(np.isclose(y.rolling(window, min_periods=1).std(), 0, atol=2e-5))
    return result.where(count >= 2)


class PublicFactorEvaluator:
    def __init__(self, panels):
        self.panels = panels
        self._cached = lru_cache(maxsize=4)(self._evaluate)

    def evaluate(self, expression):
        tree, fields = parse_expression(expression)
        missing = fields - set(self.panels)
        if missing:
            raise ValueError('missing fields: ' + ','.join(sorted(missing)))
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            result = self._cached(ast.unparse(tree.body))
        if not isinstance(result, pd.DataFrame):
            raise ValueError('feature is not a panel')
        return result.where(np.isfinite(result))

    def _evaluate(self, expression):
        node = ast.parse(expression, mode='eval').body
        def get(value):
            return self._cached(ast.unparse(value))
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name) and node.id.startswith('field_'):
            return self.panels[node.id[6:]]
        if isinstance(node, ast.UnaryOp):
            return -get(node.operand) if isinstance(node.op, ast.USub) else get(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = get(node.left), get(node.right)
            if isinstance(node.op, ast.Add): return left + right
            if isinstance(node.op, ast.Sub): return left - right
            if isinstance(node.op, ast.Mult): return left * right
            if isinstance(node.op, ast.Div): return left / right
        if isinstance(node, ast.Compare):
            left, right = get(node.left), get(node.comparators[0])
            return left > right if isinstance(node.ops[0], ast.Gt) else left < right
        if isinstance(node, ast.Call):
            name = node.func.id
            args = [get(value) for value in node.args]
            x = args[0]
            if name == 'Abs': return abs(x)
            if name == 'Log': return np.log(x)
            if name == 'Greater': return np.maximum(x, args[1])
            if name == 'Less': return np.minimum(x, args[1])
            if name == 'Ref': return x.shift(args[1])
            if name == 'Corr':
                window = args[2]
                result = x.rolling(window, min_periods=1).corr(args[1])
                return result.mask(np.isclose(x.rolling(window, min_periods=1).std(), 0, atol=2e-5) | np.isclose(args[1].rolling(window, min_periods=1).std(), 0, atol=2e-5))
            window = args[1]
            rolling = x.rolling(window, min_periods=1)
            if name == 'Mean': return rolling.mean()
            if name == 'Std': return rolling.std(ddof=1)
            if name == 'Sum': return rolling.sum()
            if name == 'Max': return rolling.max()
            if name == 'Min': return rolling.min()
            if name == 'Quantile': return rolling.quantile(args[2])
            if name == 'Rank': return rolling.rank(pct=True, method='average')
            if name in {'IdxMax', 'IdxMin'}: return rolling_index(x, window, name == 'IdxMax')
            if name in {'Slope', 'Rsquare', 'Resi'}: return rolling_regression(x, window, name)
        raise ValueError('unsupported evaluated expression')
