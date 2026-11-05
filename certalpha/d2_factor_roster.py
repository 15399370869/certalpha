"""Versioned factor membership for a future, data-gated D2 recomputation."""
from __future__ import annotations

from .public_factor_catalog import json_sha

SCHEMA = 'd2-factor-roster/v1'


def create(catalog_ids, input_manifest_sha256):
    ids = list(catalog_ids)
    if not ids or len(ids) != len(set(ids)) or not input_manifest_sha256:
        raise ValueError('factor catalog or input manifest is invalid')
    roster = dict(schema=SCHEMA, version=1, input_manifest_sha256=input_manifest_sha256,
                  catalog_sha256=json_sha(ids), active_factor_ids=ids, events=[])
    roster['sha256'] = json_sha(roster)
    return roster


def validate(roster, catalog_ids, input_manifest_sha256):
    ids = list(catalog_ids)
    body = {k: v for k, v in roster.items() if k != 'sha256'}
    if (set(body) != {'schema', 'version', 'input_manifest_sha256', 'catalog_sha256',
                      'active_factor_ids', 'events'} or body['schema'] != SCHEMA
            or body['input_manifest_sha256'] != input_manifest_sha256
            or body['catalog_sha256'] != json_sha(ids)
            or roster.get('sha256') != json_sha(body)):
        raise ValueError('factor roster provenance or hash mismatch')
    active = list(ids)
    for sequence, event in enumerate(body['events'], 2):
        prior = dict(schema=SCHEMA, version=sequence-1,
                     input_manifest_sha256=input_manifest_sha256,
                     catalog_sha256=json_sha(ids), active_factor_ids=active.copy(),
                     events=body['events'][:sequence-2])
        if (set(event) != {'version', 'action', 'factor_id', 'reason', 'previous_sha256'}
                or event['version'] != sequence or event['factor_id'] not in ids
                or event['action'] not in ('include', 'exclude')
                or event['previous_sha256'] != json_sha(prior)
                or not isinstance(event['reason'], str) or not event['reason'].strip()):
            raise ValueError('factor roster event invalid')
        factor = event['factor_id']
        if event['action'] == 'exclude' and factor in active:
            active.remove(factor)
        elif event['action'] == 'include' and factor not in active:
            active = [name for name in ids if name in set(active) | {factor}]
        else:
            raise ValueError('factor roster transition invalid')
    if body['version'] != len(body['events']) + 1 or body['active_factor_ids'] != active or not active:
        raise ValueError('factor roster active membership invalid')
    return active


def change(roster, catalog_ids, input_manifest_sha256, action, factor_id, reason):
    active = validate(roster, catalog_ids, input_manifest_sha256)
    if factor_id not in catalog_ids or action not in ('include', 'exclude') or not reason.strip():
        raise ValueError('unknown factor, action or empty reason')
    if (action == 'exclude') != (factor_id in active):
        raise ValueError('factor already in requested membership state')
    next_active = set(active)
    if action == 'exclude': next_active.remove(factor_id)
    else: next_active.add(factor_id)
    updated = {key: value for key, value in roster.items() if key != 'sha256'}
    updated['version'] += 1
    updated['active_factor_ids'] = [name for name in catalog_ids if name in next_active]
    updated['events'] = [*roster['events'], dict(version=updated['version'], action=action,
                        factor_id=factor_id, reason=reason, previous_sha256=roster['sha256'])]
    updated['sha256'] = json_sha(updated)
    validate(updated, catalog_ids, input_manifest_sha256)
    return updated


def require_data_gate(gate, input_manifest_sha256, panel_sha256):
    if (gate.get('schema') != 'd2-stock-data-validation/v1' or gate.get('status') != 'PASSED'
            or gate.get('input_manifest_sha256') != input_manifest_sha256
            or gate.get('panel_sha256') != panel_sha256
            or not gate.get('point_in_time_verified')
            or not gate.get('corporate_actions_verified')
            or not gate.get('stock_lifecycle_verified')):
        raise ValueError('stock data gate has not passed for this exact D2 input')
