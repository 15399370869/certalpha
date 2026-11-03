"""Development-only prescreen choices; formal criteria and data gates stay frozen."""
from __future__ import annotations
import hashlib
import json
import math
from numbers import Real

RANGES = {'min_abs_rankic': (0.0, 0.2), 'min_icir': (0.0, 3.0),
          'min_coverage': (0.5, 1.0), 'max_turnover': (0.0, 3.0)}

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def defaults():
    from .evaluation_protocol import get_protocol, default_protocol_ref
    th = get_protocol(default_protocol_ref('prescreen'))['thresholds']
    return {k: float(th['max_mean_daily_turnover' if k == 'max_turnover' else k]) for k in RANGES}

def catalog():
    base = defaults()
    return {'presets': {'default': base, 'explore': {**base, 'min_abs_rankic': .01, 'min_icir': .05}},
            'ranges': RANGES, 'min_valid_days': 20, 'scope': 'development_only'}

def resolve_options(raw=None):
    if raw is None:
        raw = {'preset': 'default'}
    if not isinstance(raw, dict) or set(raw) - {'preset', 'thresholds', 'rationale'}:
        raise ValueError('初筛参数格式错误；仅允许 preset、thresholds、rationale')
    preset = raw.get('preset', 'default')
    if preset not in ('default', 'explore', 'custom'):
        raise ValueError('初筛预设须为 default、explore 或 custom')
    reason = raw.get('rationale', '')
    if not isinstance(reason, str) or len(reason) > 1000:
        raise ValueError('初筛调整理由须为不超过 1000 字的文本')
    if preset != 'default' and not reason.strip():
        raise ValueError('请填写初筛调整理由；新设置会作为独立探索口径留痕')
    if preset == 'custom':
        th = raw.get('thresholds')
        if not isinstance(th, dict) or set(th) != set(RANGES):
            raise ValueError('自定义初筛须完整指定四个参数')
    else:
        if 'thresholds' in raw:
            raise ValueError('预设模式不接受阈值覆盖，请选择自定义')
        th = catalog()['presets'][preset]
    normalized = {}
    for key, (lo, hi) in RANGES.items():
        v = th[key]
        if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f'{key} 须为 {lo} 至 {hi} 的有限数值')
        normalized[key] = float(v)
    policy = {'schema': 'prescreen-policy-v1', 'thresholds': normalized,
              'scope': 'development_only', 'formal_acceptance': False}
    receipt = {**policy, 'preset': preset, 'rationale': reason.strip(),
               'policy_hash': digest(policy), 'is_default_policy': normalized == defaults()}
    return {**receipt, 'receipt_hash': digest(receipt)}

def validate_selection(selection):
    if not isinstance(selection, dict):
        raise ValueError('缺少初筛设置快照')
    raw = {'preset': selection.get('preset'), 'rationale': selection.get('rationale')}
    if raw['preset'] == 'custom':
        raw['thresholds'] = selection.get('thresholds')
    if resolve_options(raw) != selection:
        raise ValueError('初筛设置快照与指纹不一致')
    return selection
