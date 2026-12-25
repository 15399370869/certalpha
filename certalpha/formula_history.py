"""Formula lookback requirements used before registering a history window.

Extracted from the retired D2 input assembly so that forward-account registration
and prospective-window selection no longer depend on a removed research module.
Only the causal lookback arithmetic is kept: no data assembly, no model input.
"""
from __future__ import annotations

import ast

SHIFTS = {'Ref', 'delay', 'ts_delta'}
ROLLING = {'Mean', 'Std', 'Sum', 'Max', 'Min', 'Quantile', 'Rank', 'Corr', 'IdxMax', 'IdxMin',
           'Slope', 'Rsquare', 'Resi',
           'ts_mean', 'ts_std', 'ts_sum', 'ts_max', 'ts_min', 'ts_rank', 'corr', 'covariance',
           'ts_argmax', 'ts_argmin'}
PAIRWISE = {'Corr', 'corr', 'covariance'}


def _depth(node):
    """Conservative nested lookback: the deepest branch accumulates its windows."""
    base = max((_depth(child) for child in ast.iter_child_nodes(node)), default=1)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        if name in SHIFTS | ROLLING:
            position = 2 if name in PAIRWISE else 1
            if len(node.args) <= position or not isinstance(node.args[position], ast.Constant):
                raise ValueError('nonconstant lookback')
            window = node.args[position].value
            if not isinstance(window, int) or window <= 0:
                raise ValueError('invalid lookback')
            return base + window - (0 if name in SHIFTS else 1)
    return base


def history_requirement(manifest, buffer_sessions=20, strict=True):
    """Return the sessions needed to evaluate every feature in ``manifest``.

    ``strict`` is accepted for call-site compatibility and never relaxes the
    lookback rule: a window that is not a positive integer literal is rejected.
    """
    if not isinstance(manifest, dict) or not manifest.get('features'):
        raise ValueError('manifest has no features')
    per_feature = {}
    for feature in manifest['features']:
        expression = str(feature['expression']).replace('$', '')
        per_feature[feature['feature_id']] = _depth(ast.parse(expression, mode='eval'))
    required = max(per_feature.values())
    return dict(formula_sessions=required, buffer_sessions=buffer_sessions,
                warmup_sessions=required + buffer_sessions, per_feature=per_feature)
