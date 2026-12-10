"""Verify historical halt and volume receipts against the original source rows."""
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
import math
from pathlib import Path

import pandas as pd

from .forward_financial_snapshots import sha
from .forward_market_inputs import load_csmar, records
from .forward_mcp_priority import read, verified_receipt


def load_history_evidence(campaign, csmar_dir, roster, sessions, history_path, recent_path, primary_index,
                          *, dated_marks=None):
    history_path, recent_path = Path(history_path).resolve(), Path(recent_path).resolve()
    history, recent = read(history_path), read(recent_path)
    bindings = {str(path): sha(path) for path in (history_path, recent_path)}
    historical_sources = {str(Path(r['path']).resolve()): r['sha256'] for r in history['summary']['source_files']}
    symbols = {r['code']: r['code']+'.'+r['exchange'] for r in roster}
    listing = {r['code']: r['listed_date'] for r in roster}
    valid_dates = set(sessions[:-1])
    halts, volume = defaultdict(dict), defaultdict(dict)

    def bind(path, expected):
        path = str(Path(path).resolve())
        if sha(path) != expected:
            raise ValueError('historical evidence source changed: '+path)
        bindings[path] = expected
        return path

    def in_scope(code, day):
        return code in symbols and day in valid_dates and day >= listing[code]

    halt_files = [Path(p) for p in historical_sources if Path(p).parent.name == 'LIQ_SUSPENSION']
    observed = defaultdict(set)
    for path in halt_files:
        source = bind(path, historical_sources[str(path)])
        frame = pd.read_parquet(path, columns=['Stkcd', 'Suspdate', 'AllDay'])
        for row in frame.itertuples(index=False):
            if in_scope(row.Stkcd, row.Suspdate):
                observed[row.Stkcd, row.Suspdate].add((str(row.AllDay), source))
    for item in history['historical_status']:
        code, day = item['code'], item['date']
        rows = observed[code, day]
        if item['status'] == 'VERIFIED_FULL_DAY_HALT' and {flag for flag, _ in rows} == {'Y'}:
            halts[code][day] = sorted(source for _, source in rows)

    recent_rows = {}; primary_rows = {}
    for item in recent['rows']:
        code, day = item['code'], item['date']
        exact_interval = item['status'] == 'EXPLICIT_INTERVAL_COVERS_SESSION'
        if not in_scope(code, day) or (not exact_interval and not dated_marks):
            continue
        if day not in recent_rows:
            receipt = recent['sources'][day]
            source = bind(receipt['path'], receipt['sha256'])
            raw = read(source)
            if raw.get('success') is not True or raw['result']['pages'] != 1:
                raise ValueError('incomplete suspension response')
            recent_rows[day] = source, raw['result']['data']
        source, rows = recent_rows[day]
        for row in rows:
            if row['SECUCODE'] != symbols[code] or row['SECURITY_CODE'] != code:
                continue
            if not row.get('SUSPEND_START_TIME'):
                continue
            begin = datetime.fromisoformat(row['SUSPEND_START_TIME'])
            if begin > datetime.fromisoformat(day+' 09:30:00'):
                continue
            if exact_interval and row.get('SUSPEND_END_TIME'):
                end = datetime.fromisoformat(row['SUSPEND_END_TIME'])
                if datetime.fromisoformat(day+' 15:00:00') <= end:
                    halts[code][day] = [source]
            elif dated_marks and row.get('SUSPEND_EXPIRE')=='连续停牌' and not row.get('SUSPEND_END_TIME'):
                if code not in primary_rows:
                    candidate = dated_marks.get((code,'bars',''))
                    if candidate and (candidate[0].parent/'success.json').is_file():
                        path,_ = candidate
                        receipt = verified_receipt(path.parent)
                        proof = bind(path, receipt['files'][path.name])
                        primary_rows[code] = proof, {r['date']:r for r in records(path)}
                    else:
                        primary_rows[code] = None, {}
                proof, trading_rows = primary_rows[code]
                mark = trading_rows.get(day)
                if mark and mark['code']==symbols[code][-2:].lower()+'.'+code and mark['tradestatus']=='0':
                    halts[code][day] = [source,proof]

    basis_day = history['summary']['basis_day']
    if basis_day > sessions[-1]:
        raise ValueError('volume evidence is later than assembly date')
    old = primary_index(campaign, basis_day)
    assembled = read(campaign/'mcp_assembled'/basis_day/'latest.json')
    old_report_path = Path(assembled['stocks']).parent/'canonical_report.json'
    old_bindings = {r['path']:r['sha256'] for r in read(old_report_path)['source_files']}
    candidates = [r for r in history['volume'] if in_scope(r['code'], r['day']) and r['field']=='volume']
    if not candidates:
        return halts, volume, bindings
    dates = [r['day'] for r in candidates]
    anchors, files = load_csmar(csmar_dir, {r['code'] for r in candidates}, min(dates), max(dates))
    for path in files:
        key = str(path.resolve())
        bind(path, historical_sources[key])
    bars = {}
    for item in candidates:
        code, day = item['code'], item['day']
        if code not in bars:
            path, _ = old[code, 'bars', '']
            source = bind(path, old_bindings[str(path.resolve())])
            bars[code] = source, {r['date']:r for r in records(path)}
        source, rows = bars[code]
        row = rows.get(day)
        anchor = anchors.get(code)
        if not row or anchor is None or day not in anchor.index or row['code'] != symbols[code][-2:].lower()+'.'+code:
            continue
        confirmed = float(anchor.at[day,'Dnshrtrd'])
        if confirmed == float(row['volume']) == item['complement'] == item['csmar_volume']:
            volume[code][day] = dict(mcp=item['preferred'], confirmed=confirmed, baostock_source=source,
                                     csmar_sources=[str(p.resolve()) for p in files])
    return halts, volume, bindings


def adjudicate_volume(rows, conflicts, verified):
    """Apply exact historical matches; preserve any new or different disagreement."""
    resolved = []
    conflicts_by_day = defaultdict(list)
    for item in conflicts:
        if item['field']=='volume':
            conflicts_by_day[item['day']].append(item)
    resolved_days = set()
    for row in rows:
        day = row['date']
        evidence = verified.get(day)
        if not evidence or row.get('volume') != evidence['mcp']:
            continue
        if any(r['complement'] != evidence['confirmed'] for r in conflicts_by_day[day]):
            continue
        source = row['field_sources']['volume']
        row['volume'] = evidence['confirmed']
        row['field_sources']['volume'] = evidence['baostock_source']
        resolved.append(dict(date=day, previous_source=source, **evidence))
        resolved_days.add(day)
    return resolved, [r for r in conflicts if r['field']!='volume' or r['day'] not in resolved_days]


def accept_volume_tolerance(rows, conflicts, anchor, *, before, limit, primary_source, anchor_sources):
    """Compare positive share volumes only, selecting an observed CSMAR anchor when present."""
    by_date = {row['date']:row for row in rows}
    accepted, remaining = [], []

    def relative_error(value, benchmark):
        return abs(Decimal(str(value))-Decimal(str(benchmark)))/Decimal(str(benchmark))

    for conflict in conflicts:
        day = conflict['day']
        original, primary = conflict['preferred'], conflict['complement']
        if day>=before or conflict['field']!='volume' or not all(math.isfinite(v) and v>0 for v in (original,primary)):
            remaining.append(conflict)
            continue
        relative = relative_error(original,primary)
        row = by_date[day]
        if relative>limit or row.get('tradestatus')!='1' or row.get('volume')!=original:
            remaining.append(conflict)
            continue
        chosen = original
        basis = 'MCP_WITHIN_TOLERANCE_OF_BAOSTOCK'
        if anchor is not None and day in anchor.index:
            chosen = float(anchor.at[day,'Dnshrtrd'])
            if not math.isfinite(chosen) or chosen<=0 or any(relative_error(v,chosen)>limit for v in (original,primary)):
                remaining.append(conflict)
                continue
            basis = 'CSMAR_ANCHOR_CONFIRMED_WITHIN_TOLERANCE'
        preferred_source = row['field_sources']['volume']
        if basis=='CSMAR_ANCHOR_CONFIRMED_WITHIN_TOLERANCE':
            row['volume']=chosen
            row['field_sources']['volume']=primary_source if chosen==primary else 'CSMAR:'+','.join(anchor_sources)
        accepted.append(dict(**conflict,accepted_value=chosen,relative_error=float(relative),limit=float(limit),
                             basis=basis,preferred_source=preferred_source,primary_source=primary_source,
                             csmar_sources=anchor_sources if basis=='CSMAR_ANCHOR_CONFIRMED_WITHIN_TOLERANCE' else []))
    return accepted, remaining
