"""Supply observed CSMAR historical raw fields without inventing halt marks."""
from pathlib import Path
import hashlib
import json
import math
import pandas as pd
from .forward_mcp_priority import verified_receipt

FIELDS = {'open': 'Opnprc', 'high': 'Hiprc', 'low': 'Loprc', 'close': 'Clsprc',
          'volume': 'Dnshrtrd', 'amount': 'Dnvaltrd', 'preclose': 'PreClosePrice'}


def load_history(directory, codes, start, day):
    result = {}; sources = {}; seen = set()
    for path in sorted((Path(directory) / 'TRD_Dalyr').glob('*.parquet')):
        if not path.name[:4].isdigit() or not int(start[:4]) <= int(path.name[:4]) <= int(day[:4]):
            continue
        frame = pd.read_parquet(path, columns=['Stkcd', 'Trddt', *FIELDS.values()],
                                filters=[('Stkcd', 'in', sorted(codes)), ('Trddt', '>=', start), ('Trddt', '<=', day)])
        if frame.empty:
            continue
        source = str(path.resolve())
        with path.open('rb') as stream:
            sources[source] = hashlib.file_digest(stream, 'sha256').hexdigest()
        for values in frame.itertuples(index=False, name=None):
            code, date, *numbers = values
            key = (str(code), str(date))
            if key in seen:
                raise ValueError('duplicate CSMAR historical code/date: ' + str(key))
            seen.add(key)
            row = dict(date=str(date), instrument=str(code), source_ref=source + '#Stkcd=' + str(code) + ';Trddt=' + str(date))
            for field, value in zip(FIELDS, numbers):
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    value = None
                row[field] = value if value is not None and math.isfinite(value) else None
            result.setdefault(str(code), []).append(row)
    registry = Path(directory) / 'forward_history_supplements.json'
    if registry.exists():
        sources[str(registry.resolve())] = _sha(registry)
        index = json.loads(registry.read_text(encoding='utf8'))
        if index.get('schema') != 'observed-halt-history-registry/v1':
            raise ValueError('unknown historical supplement registry')
        cache = {}
        for reference in index['packages']:
            package = Path(reference['path'])
            if _sha(package) != reference['sha256']:
                raise ValueError('historical supplement package changed')
            sources[str(package.resolve())] = reference['sha256']
            body = json.loads(package.read_text(encoding='utf8'))
            for item in body['observations']:
                code,date = item['code'],item['date']
                if code not in codes or not start <= date <= day:
                    continue
                path = Path(item['source']).resolve()
                if path not in cache:
                    receipt = verified_receipt(path.parent)
                    raw = json.loads(path.read_text(encoding='utf8'))
                    job = receipt['job']; params=raw['parameters']
                    if (job['kind']!='bars' or raw.get('error_code')!='0'
                            or raw['endpoint']!='query_history_k_data_plus'
                            or params.get('adjustflag')!='3' or params.get('frequency')!='d'
                            or params['start_date']!=job['start'] or params['end_date']!=receipt['day']):
                        raise ValueError('historical supplement source scope mismatch')
                    rows = [dict(zip(raw['fields'],v)) for v in raw['rows']]
                    lookup={r['date']:r for r in rows}
                    if len(lookup)!=len(rows):raise ValueError('duplicate supplement source dates')
                    cache[path]=(job,params,lookup)
                    sources[str(path)]=receipt['files'][path.name]
                    sources[str(path.parent/'success.json')]=_sha(path.parent/'success.json')
                job,params,lookup=cache[path]
                raw=lookup.get(date)
                if (job['code']!=code or raw is None or raw.get('code')!=params['code']
                        or params['code'] not in ('sz.'+code,'sh.'+code)
                        or not params['start_date']<=date<=params['end_date']
                        or raw.get('tradestatus')!='0'):
                    raise ValueError('historical supplement is not an observed halt mark')
                row=dict(date=date,instrument=code,source_ref=str(path),tradestatus='0',isST=raw.get('isST'))
                derived=[]
                for field in FIELDS:
                    if field in ('volume','amount') and raw.get(field) in ('',None):
                        # A dated, explicit full-day halt proves no trades.
                        # Prices still require the supplier's observed values.
                        value=0.;derived.append(field)
                    else:
                        value=float(raw[field])
                    if not math.isfinite(value):raise ValueError('nonfinite historical halt mark')
                    row[field]=value
                if derived:
                    row['normalization_evidence']=dict(derived_zero_fields=derived,
                        basis='explicit dated tradestatus=0; raw prices retained',source=str(path))
                if row['close']<=0 or row['preclose']<=0 or row['volume']!=0 or row['amount']!=0:
                    raise ValueError('invalid observed halt valuation')
                key=(code,date)
                if key in seen:
                    original=next(r for r in result[code] if r['date']==date)
                    if any(original.get(k) is None or abs(original[k]-row[k])>1e-7 for k in FIELDS):
                        raise ValueError('historical supplement conflicts with CSMAR')
                    continue
                seen.add(key);result.setdefault(code,[]).append(row)
    return result, sources


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def missing_reference_dates(rows, sessions, listed_date):
    lookup = {row['date']: row for row in rows}
    return [date for date in sessions if date >= listed_date and
            (date not in lookup or lookup[date].get('preclose') is None)]
