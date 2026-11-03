"""Exact-day status corrections with unchanged observed bounds and dual OHLC evidence."""
from pathlib import Path
from decimal import Decimal
import hashlib,json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
REGISTRY=ROOT/'profiles/pku_certalpha/limit_status_rulings_2012_2014_v1.json'

def registry_hash():return hashlib.sha256(REGISTRY.read_bytes()).hexdigest()

def apply_limit_status_rulings(raw, registry=REGISTRY, root=ROOT):
    if raw.empty or not {'Stkcd','Trddt','LimitStatus'}<=set(raw):return raw
    policy=json.loads(Path(registry).read_text(encoding='utf-8'))
    out=raw.copy();codes=out.Stkcd.astype(str).str.zfill(6);dates=pd.to_datetime(out.Trddt).dt.strftime('%Y-%m-%d')
    verified={};seen=set();applied=[]
    for rule in policy['rows']:
        key=(rule['code'],rule['date'])
        if key in seen:raise ValueError('duplicate limit status ruling')
        seen.add(key);mask=codes.eq(key[0])&dates.eq(key[1])
        if not mask.any():continue
        if mask.sum()!=1:raise ValueError('ambiguous market source row')
        if not rule.get('sources'):raise ValueError('missing limit ruling sources')
        for binding in rule['sources']:
            rel=Path(binding['path'])
            if rel.is_absolute() or '..' in rel.parts:raise ValueError('source path escape')
            p=(Path(root)/rel).resolve()
            # The existing data_csmar mount is a workspace-owned junction.
            allowed=Path(root)/'data_csmar'/'TRD_Dalyr' if rel.parts[:2]==('data_csmar','TRD_Dalyr') else Path(root)
            if not p.is_relative_to(allowed.resolve()):raise ValueError('source path escape')
            if p not in verified:verified[p]=hashlib.sha256(p.read_bytes()).hexdigest()
            if verified[p]!=binding['sha256']:raise ValueError('limit ruling source hash mismatch')
        row=out.loc[mask].iloc[0]
        for field,expected in rule['original'].items():
            if expected is None or pd.isna(row[field]) or Decimal(str(row[field]))!=Decimal(expected):
                raise ValueError('limit ruling raw values changed')
        close,upper,lower=(Decimal(str(row[k])) for k in ('Clsprc','LimitUp','LimitDown'))
        expected=1 if close==upper else -1 if close==lower else 0
        if expected not in (-1,1) or expected!=rule['corrected_status'] or upper<=lower:
            raise ValueError('status correction is not exact closing-bound equality')
        if not all(lower<=Decimal(str(row[k]))<=upper for k in ('Opnprc','Hiprc','Loprc','Clsprc')):
            raise ValueError('status-only ruling cannot repair inconsistent bounds')
        out.loc[mask,'LimitStatus']=float(expected) if pd.api.types.is_numeric_dtype(out.LimitStatus) else str(float(expected))
        applied.append(rule['anomaly_id'])
    out.attrs['limit_status_rulings_applied']=applied
    return out
