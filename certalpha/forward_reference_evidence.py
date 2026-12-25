"""Apply dated reference prices and observed halt marks from bounded receipts."""
from decimal import Decimal, InvalidOperation
from pathlib import Path
import csv

from .forward_financial_snapshots import sha
from .forward_market_inputs import records
from .forward_mcp_priority import read


def load_reference_report(path, day, roster_path):
    path = Path(path).resolve()
    report = read(path)
    if report['day'] != day or report['roster_sha256'] != sha(roster_path):
        raise ValueError('reference evidence scope mismatch')
    return report, {str(path):sha(path)}


def load_batched_preclose(path, day, roster_path, roster):
    """Read only named gaps from date-bound unadjusted CSV files."""
    report, bindings = load_reference_report(path,day,roster_path)
    if report['schema']!='forward-dated-reference-csv/v1':
        raise ValueError('unknown batched pre-close format')
    plan_path = Path(report['plan_path']).resolve()
    plan_sha = sha(plan_path)
    if plan_sha!=report['plan_sha256']:
        raise ValueError('targeted reference plan changed')
    bindings[str(plan_path)] = plan_sha
    plan = read(plan_path)
    if plan['day']!=day or plan['roster_sha256']!=sha(roster_path):
        raise ValueError('targeted reference plan scope mismatch')
    symbols = {r['code']:r['code']+'.'+r['exchange'] for r in roster}
    targets = {}
    for job in plan['jobs']:
        if job['kind']!='bars':
            raise ValueError('non-reference job in targeted reference plan')
        for reason in job['reasons']:
            if not reason.startswith('Missing dated reference prices: '):
                raise ValueError('unrecognized targeted reference reason')
            for date in reason.split(': ',1)[1].split(','):
                if not plan['start']<=date<day:
                    raise ValueError('batched pre-close date outside historical scope')
                targets.setdefault(date,{})[symbols[job['code']]]=job['code']
    found = {}
    for date, symbols_for_day in targets.items():
        receipt = report['sources'].get(date)
        if not receipt:
            continue
        expected_url = 'https://money-tree.eyunzhu.com/daily_kline/date/'+date.replace('-','')+'.csv'
        if receipt['url']!=expected_url:
            raise ValueError('batched pre-close source endpoint or date mismatch')
        source = Path(receipt['path']).resolve()
        if sha(source)!=receipt['sha256']:
            raise ValueError('batched pre-close raw response changed')
        bindings[str(source)]=receipt['sha256']
        with source.open(encoding='utf-8-sig',newline='') as stream:
            seen=set(); row_count=0
            for row in csv.DictReader(stream):
                symbol=row['symbol'];row_count+=1
                if row['trade_date']!=date.replace('-','') or symbol in seen:
                    raise ValueError('batched pre-close CSV date or identity mismatch')
                seen.add(symbol)
                if symbol not in symbols_for_day:
                    continue
                try:
                    values={k:Decimal(row[k]) for k in ('open','high','low','close')}
                    values.update(volume=Decimal(row['vol'])*100,amount=Decimal(row['amount'])*1000,
                                  preclose=Decimal(row['pre_close']))
                    if not all(v.is_finite() and v>0 for v in values.values()):
                        continue
                    if abs(values['close']-values['preclose']-Decimal(row['change']))>Decimal('.011'):
                        continue
                    if abs((values['close']/values['preclose']-1)*100-Decimal(row['pct_chg']))>Decimal('.011'):
                        continue
                except InvalidOperation:
                    continue
                found.setdefault(symbols_for_day[symbol],{})[date]=({k:float(v) for k,v in values.items()},str(source))
            if row_count!=receipt['rows']:
                raise ValueError('batched pre-close row count changed')
    return found, bindings


def dated_reference_rows(receipt, code, exchange, day):
    """Use the supplier's absolute change, retaining its unadjusted price basis."""
    market = {'SZ':0, 'SH':1}[exchange]
    params = receipt['params']
    if (receipt['code'],receipt['exchange'],params['secid'],params['klt'],params['fqt'],params['end']) != (
        code,exchange,f'{market}.{code}',101,0,day.replace('-','')
    ):
        raise ValueError('reference receipt identity or date mismatch')
    path = Path(receipt['response_path']).resolve()
    if sha(path) != receipt['sha256']:
        raise ValueError('reference response changed')
    body = read(path)
    data = body['data']
    if body.get('rc')!=0 or data['code']!=code or data['market']!=market:
        raise ValueError('reference response identity mismatch')
    found = {}
    seen = set()
    start = params['beg']
    for line in data['klines']:
        date, opn, close, high, low, lots, amount, _, pct, change, *_ = line.split(',')
        if date in seen or date.replace('-','')<start or date>day:
            raise ValueError('reference response date scope mismatch')
        seen.add(date)
        try:
            fields = dict(open=Decimal(opn),high=Decimal(high),low=Decimal(low),close=Decimal(close),
                          volume=Decimal(lots)*100,amount=Decimal(amount))
            reference = fields['close']-Decimal(change)
            if min(fields.values()) <= 0 or reference <= 0:
                continue
            # Exchange tick is one cent. An inconsistent change field cannot be reused.
            if abs((fields['close']/reference-1)*100-Decimal(pct)) > Decimal('.011'):
                continue
        except InvalidOperation:
            continue
        found[date] = dict(preclose=float(reference), **{k:float(v) for k,v in fields.items()})
    return found, str(path)


def apply_references(rows, observed, source, *, today=None, current_quotes=None):
    receipts, conflicts = [], []
    for row in rows:
        date = row['date']
        evidence = observed.get(date)
        if not evidence or row.get('tradestatus')!='1':
            continue
        if date==today and (not current_quotes or any(
            value is None or abs(value-evidence['preclose'])>.011 for value in current_quotes
        )):
            continue
        tolerances = dict(open=.011,high=.011,low=.011,close=.011,volume=100,
                          amount=max(1,abs(evidence['amount'])*1e-6))
        if any(row.get(k) is None or abs(row[k]-evidence[k])>tol for k,tol in tolerances.items()):
            continue
        current = row.get('preclose')
        if current is not None:
            if abs(current-evidence['preclose'])>.011:
                conflicts.append(dict(day=date,field='preclose',preferred=current,complement=evidence['preclose']))
            continue
        row['preclose'] = evidence['preclose']
        row['field_sources']['preclose'] = source
        receipts.append(dict(date=date,preclose=row['preclose'],source=source))
    return receipts, conflicts


def archived_halt_marks(archive, bindings, code, exchange, verified_days, end):
    """Use archived vendor prices only on independently confirmed full-day halts."""
    if archive is None or not verified_days:
        return [], None
    source, _ = archive
    source = str(Path(source).resolve())
    if bindings.get(source)!=sha(source):
        raise ValueError('archived halt-mark source not bound to prior assembly')
    expected = exchange.lower()+'.'+code
    output = []
    for row in records(source):
        day = row['date']
        if day not in verified_days or day >= end or row.get('tradestatus')!='0':
            continue
        if row.get('code')!=expected:
            raise ValueError('archived halt-mark security mismatch')
        try:
            prices = {k:float(Decimal(row[k])) for k in ('open','high','low','close','preclose')}
            if not all(0<v<float('inf') for v in prices.values()):
                continue
            # The separate halt receipt and the vendor both establish no trading.
            activity = {k:float(Decimal(row[k])) if row.get(k) not in (None,'') else 0.
                        for k in ('volume','amount')}
            if any(v!=0 for v in activity.values()):
                continue
        except (InvalidOperation,TypeError,ValueError):
            continue
        output.append(dict(date=day,instrument=code,source_ref=source,tradestatus='0',
                           isST=row.get('isST'),**prices,**activity))
    return output, source


def archived_references(archive, bindings, code, exchange, start, end):
    if archive is None:
        return {}, None
    source, _ = archive
    source = str(Path(source).resolve())
    if bindings.get(source)!=sha(source):
        raise ValueError('archived reference source not bound to prior assembly')
    expected = exchange.lower()+'.'+code
    found = {}
    for row in records(source):
        day = row['date']
        if not start<=day<end or row.get('tradestatus')!='1':
            continue
        if row['code']!=expected or day in found:
            raise ValueError('archived reference row identity or date mismatch')
        try:
            values = {k:float(Decimal(row[k])) for k in ('open','high','low','close','volume','amount','preclose')}
        except (InvalidOperation,TypeError,ValueError):
            continue
        if all(0<v<float('inf') for v in values.values()):
            found[day] = values
    return found, source
