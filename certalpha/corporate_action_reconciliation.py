"""Frozen gross total-return identity; missing evidence is never a zero leg."""
from collections import Counter
from decimal import Decimal, InvalidOperation
from .evaluation_protocol import content_hash


def reconcile_actions(rows, *, tolerance='0.00001'):
    tol = Decimal(tolerance)
    if not tol.is_finite() or tol < 0: raise ValueError('invalid tolerance')
    out = []
    for row in rows:
        required = ('raw_previous_close','raw_close','adjusted_previous_close','adjusted_close',
                    'split_numerator','split_denominator','gross_cash_per_old_share')
        vals, missing = {}, []
        for f in required:
            try:
                v = Decimal(str(row.get(f)))
                if not v.is_finite() or v < 0 or (f != 'gross_cash_per_old_share' and v == 0):
                    raise ValueError()
                vals[f] = v
            except (InvalidOperation, ValueError): missing.append(f)
        if row.get('event_scope_complete') is not True: missing.append('event_scope_complete')
        if not row.get('source_ref'): missing.append('source_ref')
        item = {'event_id': row.get('event_id'), 'source_ref': row.get('source_ref')}
        if missing:
            out.append({**item,'status':'missing_evidence','missing':missing})
            continue
        ratio = vals['split_numerator']/vals['split_denominator']
        gross = (vals['raw_close']*ratio+vals['gross_cash_per_old_share'])/vals['raw_previous_close']-1
        adjusted = vals['adjusted_close']/vals['adjusted_previous_close']-1
        difference = adjusted-gross
        out.append({**item,'status':'confirmed_identity_mismatch' if abs(difference)>tol else 'consistent',
                    'raw_total_return':str(gross),'adjusted_return':str(adjusted),'difference':str(difference)})
    body = {'schema':'certalpha.action-identity-audit/v1',
        'contract':{'cash':'gross CNY per pre-event share','shares':'same-event additive bonus and capitalization',
            'identity':'(raw_close * share_ratio + gross_cash_per_old_share) / raw_previous_close - 1',
            'scope':'one event interval; no rights offering or interposed actions; not investor after-tax cashflow',
            'absolute_return_tolerance':str(tol)},
        'counts':dict(Counter(r['status'] for r in out)), 'rows':out,
        'claim_boundary':'Mismatch confirms failure of this declared identity; source correction requires original evidence.'}
    body['sha256']=content_hash(body)
    return body
