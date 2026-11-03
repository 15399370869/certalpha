"""Strict raw-bar normalization for Hithink MCP; adjusted volumes never enter raw inputs."""
from __future__ import annotations
import math
import pandas as pd


def envelope(result):
    import json
    if result.get('isError'):
        raise ValueError('MCP tool error')
    body = result.get('structuredContent')
    if body is None:
        parts = [c['text'] for c in result.get('content', []) if c.get('type') == 'text']
        if len(parts) != 1:
            raise ValueError('ambiguous MCP payload')
        body = json.loads(parts[0])
    if body.get('code') != 0 or not isinstance(body.get('data'), dict):
        raise ValueError('MCP business request failed: ' + str(body.get('code')))
    return body


def normalize_raw(body, code, start, end):
    if body.get('code') != 0:
        raise ValueError('business failure')
    data = body['data']
    if not isinstance(data.get('thscode'), str) or data['thscode'].split('.')[0] != code:
        raise ValueError('response security identity mismatch')
    if data.get('adjust') != 'none' or data.get('interval') != '1d':
        raise ValueError('raw daily adjustment identity required')
    rows = []
    seen = set()
    fields = dict(open='open_price', high='high_price', low='low_price', close='close_price', volume='volume', amount='turnover')
    for row in data['item']:
        day = pd.Timestamp(row['date_ms'], unit='ms', tz='UTC').tz_convert('Asia/Shanghai').date().isoformat()
        if not start <= day <= end:
            raise ValueError('response outside requested date window')
        if day in seen:
            raise ValueError('duplicate price date')
        seen.add(day)
        parsed = {k: float(row[v]) for k, v in fields.items()}
        if not all(math.isfinite(v) for v in parsed.values()):
            raise ValueError('nonfinite price/volume/amount')
        if min(parsed[k] for k in ('open','high','low','close')) <= 0 or min(parsed['volume'], parsed['amount']) < 0:
            raise ValueError('invalid price/volume/amount')
        if not parsed['low'] <= min(parsed['open'],parsed['close']) <= max(parsed['open'],parsed['close']) <= parsed['high']:
            raise ValueError('inverted OHLC')
        rows.append(dict(date=day, instrument=code, **parsed))
    return pd.DataFrame(rows, columns=['date','instrument',*fields]).sort_values('date')


def compare_raw(candidate, reference, tolerances):
    keys = ['date', 'instrument']
    if candidate[keys].isna().any().any() or reference[keys].isna().any().any():
        raise ValueError('missing comparison identity')
    if any(not math.isfinite(float(t)) or float(t) < 0 for t in tolerances.values()):
        raise ValueError('invalid comparison tolerance')
    if candidate.duplicated(keys).any() or reference.duplicated(keys).any():
        raise ValueError('duplicate comparison identity')
    joined = candidate.merge(reference, on=keys, suffixes=('_new','_ref'), how='inner', validate='one_to_one')
    result = {}
    for field, tolerance in tolerances.items():
        values = joined[[field+'_new', field+'_ref']]
        invalid = ~values.map(lambda v: pd.notna(v) and math.isfinite(float(v))).all(axis=1)
        delta = (joined[field+'_new']-joined[field+'_ref']).abs()
        result[field] = {'compared':len(delta),'outside_tolerance':int(((delta>tolerance) | invalid).sum()), 'invalid_pairs':int(invalid.sum()),
            'max_abs_error':float(delta.max()) if len(delta) else None,'absolute_tolerance':tolerance}
    return {'candidate_rows':len(candidate),'reference_rows':len(reference),'paired_rows':len(joined),
        'candidate_unpaired':len(candidate)-len(joined),'reference_unpaired':len(reference)-len(joined),'fields':result}
