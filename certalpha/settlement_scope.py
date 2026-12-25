"""Explicit research-scope exclusions; retain rejected history unchanged."""
import hashlib
import json
from pathlib import Path
from .evaluation_protocol import content_hash

POLICY_REL = 'profiles/pku_certalpha/settlement_scope_2015_v1.json'


def apply_settlement_scope(rows, *, root, start):
    from .csmar_settlement import _identity, _clean, AUDIT_FIELDS
    path = Path(root)/POLICY_REL
    rows = [dict(r) for r in rows]
    audit = {'applied':False,'excluded_events':[],'source_files_sha256':{}}
    if not path.exists():
        return rows, audit
    raw = path.read_bytes()
    policy = json.loads(raw)
    if policy.get('schema') != 'certalpha.settlement-scope/v1' or policy.get('sha256') != content_hash(
            {k:v for k,v in policy.items() if k != 'sha256'}):
        raise ValueError('invalid settlement scope policy')
    # Older research queries retain their original strict behavior.
    if start < policy['scope_start']:
        return rows, audit
    if policy['scope_start'] != '2015-01-01':
        raise ValueError('unexpected settlement scope boundary')
    excluded = {}
    for e in policy['explicit_exclusions']:
        key = tuple(e['event_key'])
        if key in excluded:
            raise ValueError('duplicate scope exclusion')
        excluded[key] = e
    kept = []
    for row in rows:
        e = excluded.get(_identity(row))
        if e is None:
            kept.append(row)
            continue
        # The user excluded one exact 1995 event, not every old financial year.
        if row.get('source_sha256') != e['source_sha256']:
            raise ValueError('excluded event source changed')
        if any(_clean(row.get(f)) != e['source_fields'].get(f) for f in AUDIT_FIELDS):
            raise ValueError('excluded event fields changed')
        if _clean(row.get('Exdistdt')) is not None and _clean(row['Exdistdt']) >= policy['scope_start']:
            raise ValueError('post-2015 event cannot use old-event exclusion')
        audit['excluded_events'].append({'event_key':e['event_key'],
            'classification':'USER_EXCLUDED_OUT_OF_SCOPE', 'reason':e['reason'],
            'source_ref':row.get('source_ref'),'source_sha256':row['source_sha256'],
            'source_fields':e['source_fields']})
    audit.update(applied=True, scope_start=policy['scope_start'],
        authorization=policy['authorization'],
        source_files_sha256={str(path.resolve()):hashlib.sha256(raw).hexdigest()},
        unknown_post_2015_events_excluded=False,
        full_settlement_certified=False)
    return kept, audit
