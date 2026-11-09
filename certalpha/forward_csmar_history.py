"""Supply observed CSMAR historical raw fields without inventing halt marks."""
from pathlib import Path
import hashlib
import math
import pandas as pd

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
    return result, sources


def missing_reference_dates(rows, sessions, listed_date):
    lookup = {row['date']: row for row in rows}
    return [date for date in sessions if date >= listed_date and
            (date not in lookup or lookup[date].get('preclose') is None)]
