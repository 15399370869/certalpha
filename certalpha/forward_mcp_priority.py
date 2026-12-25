"""MCP-first observations and field-level complements, with explicit unknowns."""
from datetime import date
from pathlib import Path
import json
import math

import pandas as pd

from .forward_financial_snapshots import sha
from .hithink_increment import envelope


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def action_observation(response,symbol,start,end):
    """A no-data business response is observed, never certified as zero events."""
    try:body=envelope(response)
    except ValueError:
        body=response.get('structuredContent')
        if body is None:
            parts=[x['text'] for x in response.get('content',[]) if x.get('type')=='text']
            if len(parts)==1:body=json.loads(parts[0])
        if not response.get('isError') and body and body.get('code')==3002:
            return dict(status='EMPTY_NOT_COVERAGE_PROOF',events=[],needs_complement=True)
        raise
    data=body['data'];code=symbol.split('.')[0]
    if data.get('thscode')!=symbol or data.get('ticker')!=code:raise ValueError('action security identity mismatch')
    events=[];seen=set()
    for item in data['item']:
        ex=pd.Timestamp(item['ex_date_ms'],unit='ms',tz='UTC').tz_convert('Asia/Shanghai').date().isoformat()
        if item.get('ticker')!=code or not start<=ex<=end or ex in seen:raise ValueError('action identity/date/duplicate')
        seen.add(ex);cash=float(item['dividend_per_share']);bonus=float(item['per_share_bonus'])
        if not all(math.isfinite(x) and x>=0 for x in (cash,bonus)):raise ValueError('invalid action entitlement')
        events.append(dict(code=code,ex_date=ex,cash_dividend_per_share=cash,per_share_bonus=bonus,
            record_date=None,pay_date=None,share_available_date=None,
            entitlement_boundary='No event type, reserve-conversion breakdown or rights price supplied'))
    return dict(status='EVENTS_OBSERVED' if events else 'EMPTY_NOT_COVERAGE_PROOF',events=events,needs_complement=True)


def verified_receipt(folder):
    folder=Path(folder);r=read(folder/'success.json')
    if not r.get('files'):raise ValueError('empty receipt')
    for name,digest in r['files'].items():
        path=(folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or sha(path)!=digest:raise ValueError('source bytes changed')
    return r


def merge_bars(preferred,complement,code):
    """Prefer MCP values; complement only absent dates/fields and retain conflicts."""
    merged={};conflicts=[];fills=[]
    for row in preferred:
        day=row['date']
        if day in merged:raise ValueError('duplicate preferred bar')
        merged[day]={**row,'field_sources':{k:row['source_ref'] for k,v in row.items()
            if k not in ('date','instrument','source_ref') and v is not None}}
    for row in complement:
        day=row['date'];target=merged.setdefault(day,dict(date=day,instrument=code,field_sources={}))
        for field,value in row.items():
            if field in ('date','instrument','source_ref') or value is None:continue
            current=target.get(field)
            if current is None:
                target[field]=value;target['field_sources'][field]=row['source_ref'];fills.append(dict(code=code,day=day,field=field))
            elif field in ('open','high','low','close','volume','amount','preclose'):
                tolerance=1 if field=='volume' else max(1,abs(float(current))*1e-6) if field=='amount' else .011
                if abs(float(current)-float(value))>tolerance:
                    conflicts.append(dict(code=code,day=day,field=field,preferred=current,complement=value))
            elif current!=value:conflicts.append(dict(code=code,day=day,field=field,preferred=current,complement=value))
    return [merged[d] for d in sorted(merged)],fills,conflicts
