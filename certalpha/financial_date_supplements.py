"""Exact-value, original-balance-sheet date recovery across proven code changes."""
import hashlib,json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
REGISTRY=ROOT/'profiles/pku_certalpha/financial_date_supplements_20261103_v1.json'


def registry_hash():return hashlib.sha256(REGISTRY.read_bytes()).hexdigest()


def apply_date_supplements(table, frame, disclosures):
    out=frame.copy();out['_first_disclosure_supplement']=pd.NaT
    if table!='FS_Combas':return out
    policy=json.loads(REGISTRY.read_text(encoding='utf-8'))
    verified=set()
    for rule in policy['rows']:
        mask=(out.Stkcd.eq(rule['code']) & out.Accper.eq(rule['source_Accper']) & out.Typrep.eq('A') &
              pd.to_numeric(out.IfCorrect,errors='coerce').eq(0))
        if not mask.any():continue
        if mask.sum()!=1:raise ValueError('ambiguous financial date supplement')
        row=out.loc[mask].iloc[0]
        values={k:None if pd.isna(row[k]) else float(row[k]) for k in policy['numeric_fields']}
        digest=hashlib.sha256(json.dumps(values,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if digest!=rule['numeric_sha256']:raise ValueError('financial supplement values changed')
        actual=disclosures.loc[disclosures.Stkcd.eq(rule['old_code']) & disclosures.Accper.eq(rule['report_period']),'Actudt']
        actual=pd.to_datetime(actual,errors='coerce').dropna()
        if actual.empty or actual.min()!=pd.Timestamp(rule['actual_publication_date']):
            raise ValueError('financial supplement source disclosure changed')
        source=(ROOT/rule['source_pdf_path']).resolve()
        if source not in verified:
            if not source.is_relative_to(ROOT.resolve()) or hashlib.sha256(source.read_bytes()).hexdigest()!=rule['source_pdf_sha256']:
                raise ValueError('financial supplement source PDF changed')
            verified.add(source)
        available=max(pd.Timestamp(rule['actual_publication_date']),pd.Timestamp(rule['alias_effective_date']))
        if available!=pd.Timestamp(rule['new_code_available_from']):raise ValueError('financial availability bound changed')
        out.loc[mask,'_first_disclosure_supplement']=available
    return out
