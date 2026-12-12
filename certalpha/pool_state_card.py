"""Evidence-bound pool inventory. Missing metadata is never a mechanism gap."""
from __future__ import annotations

import ast
import copy
from datetime import date
from .evaluation_protocol import content_hash
from .decision_feedback import reject_sealed

VERSION = 'pool-state-card/v1'
ALIASES = {
    'momentum': 'momentum', '动量': 'momentum',
    'reversal': 'reversal', '反转': 'reversal',
    'low_volatility': 'low_volatility', '低波动': 'low_volatility',
    'liquidity': 'liquidity', '流动性': 'liquidity',
    'low_volume': 'volume', 'high_volume': 'volume', 'volume': 'volume',
    'price_to_book': 'value', 'value': 'value', '价值': 'value',
    'profitability_quality': 'profitability_quality', '盈利质量': 'profitability_quality',
}
WINDOW_ARGUMENTS = {'delay': 1, 'ts_mean': 1, 'ts_std': 1, 'ts_sum': 1,
                    'ts_delta': 1, 'ts_rank': 1, 'ts_min': 1, 'ts_max': 1,
                    'ema': 1, 'wma': 1, 'corr': 2}
SCOPE_KEYS = ('data_start', 'data_end', 'metric_start', 'metric_end', 'universe',
              'protocol_name', 'protocol_version', 'protocol_hash', 'code_version',
              'data_version', 'phase', 'exploration_cutoff')


def iso(value):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError('Expected ISO date')
    return value


def check_scope(scope, asof):
    from .kb_indexer import feedback_denial
    reject_sealed(scope)
    if feedback_denial(scope,as_of=asof) or not scope.get("data_source"):
        raise ValueError("Unverified observation source or label maturity")
    if any(not scope.get(k) for k in SCOPE_KEYS):
        raise ValueError('Incomplete exploration scope')
    if scope['phase'] != 'exploration' or scope.get('feedback_allowed') is not True or scope.get('holdout_touched') is not False:
        raise ValueError('Exploration feedback permission required')
    start, end, lo, hi, cutoff = [iso(scope[k]) for k in
                                ('data_start', 'data_end', 'metric_start', 'metric_end', 'exploration_cutoff')]
    if not start <= lo <= hi <= end <= iso(asof) or hi > cutoff:
        raise ValueError('Future or invalid observation interval')


def formula_keys(expression):
    """Only registered window arguments are masked; economic constants stay intact."""
    try:
        tree = ast.parse(expression, mode='eval')
        exact = ast.dump(tree, include_attributes=False)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                position = WINDOW_ARGUMENTS.get(node.func.id)
                if position is not None and len(node.args) > position:
                    arg = node.args[position]
                    if isinstance(arg, ast.Constant) and type(arg.value) is int and arg.value > 0:
                        node.args[position] = ast.Name(id='WINDOW', ctx=ast.Load())
        return exact, ast.dump(tree, include_attributes=False)
    except (SyntaxError, TypeError, ValueError):
        return None, None


def mechanism(member):
    params = member.get('params') or {}
    key = (params.get('direction_contract') or {}).get('hypothesis_key')
    if key in ALIASES:
        return ALIASES[key], 'declared_direction_contract'
    label = member.get('mechanism') or params.get('mechanism')
    if label in ALIASES:
        return ALIASES[label], 'declared_mechanism'
    # A wide family such as price_volume is not a known economic mechanism.
    label = member.get('family') or params.get('family')
    return (ALIASES[label], 'controlled_family_alias') if label in ALIASES else (None, 'unknown')


def budget_state(budget):
    result = {}
    for key in ('calls', 'candidates', 'evaluations'):
        row = (budget or {}).get(key)
        if row is None:
            result[key] = dict(status='UNKNOWN', remaining=None)
            continue
        if not all(type(row.get(k)) is int and row[k] >= 0 for k in ('limit', 'used', 'reserved')):
            raise ValueError('Invalid budget: ' + key)
        remaining = row['limit'] - row['used'] - row['reserved']
        if remaining < 0:
            raise ValueError('Overdrawn budget: ' + key)
        if not row.get('evidence_id'):
            raise ValueError('Budget needs an activity contract')
        result[key] = dict(row, remaining=remaining, status='AVAILABLE' if remaining else 'EXHAUSTED')
    return result


def build_pool_state(pool, *, scope, asof, capabilities, budget=None, observations=(), overlaps=(), candidates=()):
    """Pure function: callers supply frozen identities, capability facts and evidence.

    No certificate outcomes are copied. Metadata labels are declarations, not proofs.
    Missing observation scope is quarantined without carrying its outcome text.
    """
    reject_sealed(pool); reject_sealed(capabilities); reject_sealed(candidates)
    check_scope(scope, asof)
    factors = pool.get('factors', [])
    if content_hash(factors) != pool.get('pool_hash'):
        raise ValueError('Pool context fingerprint mismatch')
    kind = pool.get('kind', 'exploration')
    if kind not in ('formal_identity_only', 'exploration', 'd2_research'):
        raise ValueError('Explicit supported pool kind required')
    names = [f.get('factor_id') for f in factors]
    if any(not isinstance(n, str) or not n for n in names) or len(names) != len(set(names)):
        raise ValueError('Missing or duplicate pool identities')
    candidate_names = [f.get('factor_id') for f in candidates]
    if any(not isinstance(n, str) or not n for n in candidate_names) or len(set(names + candidate_names)) != len(names + candidate_names):
        raise ValueError('Candidates must have distinct identities outside the baseline pool')
    if capabilities.get('asof') != asof or not capabilities.get('evidence_ids'):
        raise ValueError('Capabilities require an as-of binding and evidence')
    inventory, groups, unknown, relations = [], {}, [], []
    for f in factors:
        m, origin = mechanism(f)
        row = dict(factor_id=f['factor_id'], expression=f.get('expression', ''),
                   direction=f.get('direction'), mechanism=m, classification_source=origin)
        inventory.append(row)
        (groups.setdefault(m, []) if m else unknown).append(f['factor_id'])
    candidate_inventory = [dict(factor_id=f['factor_id'], expression=f.get('expression', ''),
        direction=f.get('direction'), mechanism=mechanism(f)[0], classification_source=mechanism(f)[1]) for f in candidates]
    compared = inventory + candidate_inventory
    for i, left in enumerate(compared):
        a, aw = formula_keys(left['expression'])
        for right in compared[:i]:
            b, bw = formula_keys(right['expression'])
            if a and b and (a == b or aw == bw):
                relations.append(dict(factors=[right['factor_id'], left['factor_id']],
                    kind='exact_formula' if a == b else 'window_variant',
                    same_direction=left['direction'] == right['direction'],
                    evidence_ids=[pool['pool_hash']], predictive_redundancy_proven=False))
    accepted, quarantine = [], []
    for index, original in enumerate(observations):
        try:
            reject_sealed(original)
            row = copy.deepcopy(original)
            check_scope(row['scope'], asof)
            if row.get('pool_hash') != pool['pool_hash']:
                raise ValueError('Different pool')
            if not row.get('evidence_ids') or not row['scope']['metric_end'] <= iso(row['label_available']) <= asof:
                raise ValueError('Missing evidence or immature label')
            if not isinstance(row.get('n_days'), int) or row['n_days'] <= 0 or not row.get('cost_policy'):
                raise ValueError('Missing sample or cost conditions')
            # A state card only combines observations under its exact protocol/data/universe.
            keys = ('protocol_hash', 'data_version', 'code_version', 'universe')
            if any(row['scope'][k] != scope[k] for k in keys):
                raise ValueError('Different scope')
            accepted.append(row)
        except (ValueError, TypeError, KeyError):
            quarantine.append(dict(index=index, status='CONTEXT_INCOMPLETE_OR_PROHIBITED', detail='待补全；未进入导航'))
    for original in overlaps:
        try:
            reject_sealed(original); row = copy.deepcopy(original)
            check_scope(row['scope'], asof)
            if row.get('kind') not in ('factor_output_rank_correlation', 'ic_series_correlation'):
                raise ValueError('Unknown correlation definition')
            if row.get('pool_hash') != pool['pool_hash'] or len(set(row['factors'])) != 2 or not set(row['factors']) <= set(names + candidate_names):
                raise ValueError('Different pool')
            import math
            if type(row.get('value')) not in (int, float) or not math.isfinite(row['value']) or abs(row['value']) > 1:
                raise ValueError('Invalid correlation')
            if not row.get('evidence_ids') or row.get('n_days', 0) < 30 or row.get('n_stocks', 0) < 2:
                raise ValueError('Incomplete shared sample evidence')
            if not row['scope']['metric_end'] <= iso(row['available_at']) <= asof or any(row['scope'][k] != scope[k] for k in ('protocol_hash','data_version','code_version','universe')):
                raise ValueError('Future or incompatible correlation')
            relations.append(row)
        except (ValueError, TypeError, KeyError):
            quarantine.append(dict(status='OVERLAP_UNAVAILABLE', detail='相关性待补全'))
    body = dict(schema=VERSION, pool_hash=pool['pool_hash'], pool_kind=kind, asof=asof,
        scope=copy.deepcopy(scope), mechanisms=groups, unknown_mechanism_ids=unknown,
        inventory=inventory, candidate_inventory=candidate_inventory, candidates_hash=content_hash(list(candidates)),
        output_overlap=relations, observations=accepted,
        trading_features=[r for r in accepted if r.get('kind') == 'trading'],
        limitations=copy.deepcopy(capabilities), budget=budget_state(budget), quarantined=quarantine,
        unknowns=['未记录的输出相关、换手归因、信号衰减与成本敏感度均待补全'],
        automatic_promotion=False, economic_complementarity_proven=False)
    return dict(body, card_hash=content_hash(body))


def verify_card(card):
    if card.get('schema') != VERSION or content_hash({k:v for k,v in card.items() if k != 'card_hash'}) != card.get('card_hash'):
        raise ValueError('Pool state card changed')
    reject_sealed(card); check_scope(card['scope'], card['asof'])


def snapshot_capabilities(contract, asof):
    from .generation_guard import verify_contract, REGISTRY
    from .orchestrator import _OPERATOR_FUNCS
    verify_contract(contract)
    if str(contract['end'])[:10] > iso(asof):
        raise ValueError('Future generation snapshot')
    return dict(asof=asof, evidence_ids=[contract['sha256']],
        available_fields=contract['available_fields'], excluded_fields=contract['excluded_fields'],
        operators=sorted(_OPERATOR_FUNCS), direction_keys=sorted(REGISTRY),
        publication_verified=False, publication_status='待补全',
        snapshot_hash=contract['snapshot_hash'], data_source=contract['data_source'])
