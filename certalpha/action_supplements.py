"""Event-bound, source-verified amendments; never blanket null filling."""
import hashlib
import json
from pathlib import Path
import pandas as pd
from .evaluation_protocol import content_hash

REGISTRY_REL = 'docs/evidence/action_supplements_20261103_v2/registry.json'


def apply_action_supplements(rows, *, root):
    from .csmar_settlement import _identity, _clean, AUDIT_FIELDS
    path = Path(root) / REGISTRY_REL
    rows = [dict(r) for r in rows]
    if not path.exists():
        return rows, {'applied_fields': 0, 'applied_events': 0, 'source_files_sha256': {}}
    raw = path.read_bytes()
    registry = json.loads(raw)
    if registry.get('schema') != 'certalpha.event-supplements/v1':
        raise ValueError('unknown action supplement schema')
    if registry.get('sha256') != content_hash({k:v for k,v in registry.items() if k != 'sha256'}):
        raise ValueError('action supplement registry modified')
    files = dict(registry['source_files_sha256'])
    for ref, digest in files.items():
        if hashlib.sha256(Path(ref).read_bytes()).hexdigest() != digest:
            raise ValueError('action supplement source changed: ' + ref)
    files[str(path.resolve())] = hashlib.sha256(raw).hexdigest()
    entries = {}
    for e in registry['events']:
        key = tuple(e['event_key'])
        if key in entries:
            raise ValueError('duplicate supplement event identity')
        if not e['review'].get('plan_reviewed') or not e['review'].get('quote'):
            raise ValueError('unreviewed supplement')
        if e['review']['pdf_path'] not in files:
            raise ValueError('unbound announcement')
        if e['review']['pdf_sha256'] != files[e['review']['pdf_path']]:
            raise ValueError('announcement hash mismatch')
        if not set(e['changes']) <= {'Perspt', 'Pertran'}:
            raise ValueError('unsupported supplement field')
        entries[key] = e
    def equivalent(a, b):
        from decimal import Decimal, InvalidOperation
        a, b = _clean(a), _clean(b)
        if a is None or b is None:
            return a == b
        try:
            return Decimal(a) == Decimal(b)
        except InvalidOperation:
            return a == b
    applied, field_count = [], 0
    for row in rows:
        e = entries.get(_identity(row))
        if e is None:
            continue
        # Match the full observed source snapshot, not merely a code/date pair.
        for field in AUDIT_FIELDS:
            if not equivalent(row.get(field), e['expected_source_fields'].get(field)):
                raise ValueError('supplement source row mismatch: ' + field)
        for field, value in e['changes'].items():
            if _clean(row.get(field)) is not None or value != '0':
                raise ValueError('supplement only permits source-backed missing-leg zero')
            row[field] = value
            field_count += 1
        row['supplement_provenance'] = {'event_key': e['event_key'],
            'changes': e['changes'], 'original_fields': e['expected_source_fields'],
            'review': e['review'], 'registry_sha256': files[str(path.resolve())]}
        applied.append(e['event_key'])
    return rows, {'applied_fields': field_count, 'applied_events': len(applied),
        'event_keys': applied, 'source_files_sha256': files,
        'registry_sha256': files[str(path.resolve())],
        'scope': 'event-bound entitlement supplements; not tax, PIT or feed certification'}
