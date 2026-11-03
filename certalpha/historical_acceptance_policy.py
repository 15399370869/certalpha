"""User-adjudicated source precedence and scoped exclusions; raw data stays immutable."""
from decimal import Decimal,InvalidOperation
from pathlib import Path
import hashlib,json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
POLICY=ROOT/'profiles/pku_certalpha/historical_acceptance_ruling_v3.json'
KEYS=['Indexcd','Chgsmp01','Chgsmp02','Chgsmp04','Chgsmp06']

def policy_hash():return hashlib.sha256(POLICY.read_bytes()).hexdigest()

def event_signature(frame):
    rows=frame[KEYS].fillna('').astype(str).to_dict(orient='records')
    return hashlib.sha256(json.dumps(sorted(rows,key=lambda r:tuple(r[k] for k in KEYS)),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def compare_ohlc(observed,reference,threshold='0.03'):
    """Relative error uses the raw Tencent reference price, per field, inclusive."""
    threshold=Decimal(threshold)
    if not threshold.is_finite() or threshold<0:raise ValueError('invalid threshold')
    fields={}
    for field in ['open','high','low','close']:
        try:
            a,b=Decimal(str(observed.get(field))),Decimal(str(reference.get(field)))
            if not a.is_finite() or not b.is_finite() or a<=0 or b<=0:raise ValueError('nonpositive/nonfinite')
            error=abs(a-b)/abs(b)
            fields[field]={'relative_error':str(error),'accepted':error<=threshold,'reason':None}
        except (InvalidOperation,ValueError,TypeError):
            fields[field]={'relative_error':None,'accepted':False,'reason':'MISSING_OR_NONPOSITIVE_OR_NONFINITE_PRICE'}
    return {'accepted':all(x['accepted'] for x in fields.values()),'fields':fields,'threshold':str(threshold),
        'formula':'abs(observed-reference)/abs(reference)','scope':'cross-source raw OHLC only; does not certify limit prices, returns or settlement'}

def listing_dates(master):
    rows=master[['Stkcd','Listdt']].copy();rows['code']=rows.Stkcd.astype(str).str.zfill(6)
    rows['date']=pd.to_datetime(rows.Listdt,errors='coerce');result={};ambiguous=[]
    for code,g in rows.groupby('code'):
        dates=g.date.dropna().unique()
        if len(dates)==1:result[code]=pd.Timestamp(dates[0])
        elif len(dates)>1:ambiguous.append(code)
    return result,ambiguous

def exclude_out_of_scope(events,master,launch_dates,*,exclude_prelisting_announcement=False):
    """Keep reason flags separate; initial notices can precede index launch."""
    frame=events.copy();known,ambiguous=listing_dates(master)
    idx=frame.Indexcd.astype(str).str.zfill(6);code=frame.Chgsmp02.astype(str).str.zfill(6)
    effective=pd.to_datetime(frame.Chgsmp01,errors='coerce');publication=pd.to_datetime(frame.Chgsmp06,errors='coerce')
    listed=pd.to_datetime(code.map(known),errors='coerce');launch=pd.to_datetime(idx.map(launch_dates),errors='coerce')
    prelaunch=effective.lt(launch);pre_eff=effective.lt(listed);pre_pub=publication.lt(listed)
    # A prelisting announcement may schedule an addition ON the listing day.
    # Preserve its flag for provenance, but exclude by effective eligibility.
    security_excluded=pre_eff|(pre_pub if exclude_prelisting_announcement else False)
    excluded=prelaunch|security_excluded
    detail=frame[KEYS].copy()
    detail['pre_index_launch']=prelaunch
    detail['pre_security_listing_effective']=pre_eff
    detail['pre_security_listing_announcement']=pre_pub
    detail['listing_date_unknown']=listed.isna()
    detail['event_or_announcement_date_unknown']=effective.isna()|publication.isna()
    detail['excluded']=excluded
    detail['listing_date']=listed.dt.strftime('%Y-%m-%d').where(listed.notna(),None)
    summary={'input_rows':len(frame),'pre_index_launch':int(prelaunch.sum()),'pre_security_listing_effective':int(pre_eff.sum()),
        'pre_security_listing_announcement':int(pre_pub.sum()),'pre_security_listing_union':int(security_excluded.sum()),
        'prelisting_announcement_is_exclusion':bool(exclude_prelisting_announcement),
        'prelisting_announcements_retained':int((pre_pub&~excluded).sum()),
        'overlap_index_and_security':int((prelaunch&security_excluded).sum()),'excluded_union':int(excluded.sum()),
        'retained_rows':int((~excluded).sum()),'unknown_listing_rows_retained':int((listed.isna()&~excluded).sum()),
        'ambiguous_listing_codes':sorted(set(code)&set(ambiguous)),
        'unknown_dates_rows_retained':int(((effective.isna()|publication.isna())&~excluded).sum())}
    return frame.loc[~excluded].copy(),summary,detail

def _verify(bindings,root):
    if not bindings:raise ValueError('official source missing')
    root=Path(root).resolve()
    for b in bindings:
        rel=Path(b['path']);p=(root/rel).resolve()
        if rel.is_absolute() or '..' in rel.parts or not p.is_relative_to(root):raise ValueError('source path escape')
        if hashlib.sha256(p.read_bytes()).hexdigest()!=b['sha256']:raise ValueError('official source hash mismatch')

def apply_index_policy(raw,master,policy=POLICY,root=ROOT):
    config=json.loads(Path(policy).read_text(encoding='utf8'));out=raw.copy();applied=[]
    for ruling in config['index_event_rulings']:
        hit=out.Indexcd.astype(str).str.zfill(6).eq(ruling['index'])&out.Chgsmp01.eq(ruling['effective_date'])
        catch=out.Indexcd.astype(str).str.zfill(6).eq(ruling['index'])&out.Chgsmp01.eq(ruling['superseded_effective_date'])
        if not hit.any() and not catch.any():continue
        _verify(ruling['sources'],root)
        if not hit.any():raise ValueError('catch-up rows without complete original event batch')
        if event_signature(out.loc[hit])!=ruling['expected_provider_signature']:raise ValueError('provider event batch changed')
        if catch.any() and event_signature(out.loc[catch])!=ruling['expected_catchup_signature']:raise ValueError('provider catch-up batch changed')
        replacements=pd.DataFrame(ruling['official_rows'])
        if replacements.duplicated(KEYS).any():raise ValueError('duplicate official event')
        if not replacements.Indexcd.eq(ruling['index']).all() or not replacements.Chgsmp01.eq(ruling['effective_date']).all():raise ValueError('official event identity mismatch')
        if not replacements.Chgsmp06.eq(ruling['publication_date']).all():raise ValueError('official publication mismatch')
        # Validate configuration content against the actual original XLS, not only its hash.
        sheet_path=Path(root)/ruling['attachment_path'];pairs=set()
        for sheet,direction in [('调入','1'),('调出','2')]:
            tab=pd.read_excel(sheet_path,sheet_name=sheet,dtype=str)
            tab=tab[tab.iloc[:,0].str.zfill(6).eq(ruling['index'])]
            pairs.update((str(x).zfill(6),direction) for x in tab.iloc[:,2])
        if set(zip(replacements.Chgsmp02,replacements.Chgsmp04))!=pairs or len(replacements)!=len(pairs):raise ValueError('configured rows differ from official attachment')
        out=pd.concat([out.loc[~hit&~catch],replacements],ignore_index=True)
        applied.append({'ruling_id':ruling['ruling_id'],'official_event_rows':len(replacements),'superseded_catchup_rows':int(catch.sum())})
    out,counts,detail=exclude_out_of_scope(out,master,config['index_launch_dates'],
        exclude_prelisting_announcement=config.get('exclude_prelisting_announcement',config.get('schema')=='historical-acceptance/v2'))
    out.attrs['historical_acceptance_policy']={'policy_sha256':hashlib.sha256(Path(policy).read_bytes()).hexdigest(),
        'source_rulings':applied,'exclusions':counts,'initial_roster_certified':False}
    return out,detail
