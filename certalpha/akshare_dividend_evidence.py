"""AkShare/Eastmoney secondary evidence; never overwrite CSMAR silently."""
from decimal import Decimal,InvalidOperation
import re
import pandas as pd

PROGRESS={'董事会预案':1,'董事会决议通过':1,'预案':1,
          '股东大会决议通过':2,'股东大会通过':2,
          '实施分配':3,'已实施':3,'实施方案':3,
          '股东大会未通过':4,'股东大会否决':4,'未通过':4}
RATIOS={'Perspt':'送转股份-送股比例','Pertran':'送转股份-转股比例',
        'Btperdiv':'现金分红-现金分红比例','combined_share_ratio':'送转股份-送转总比例'}


def clean(v):
    return None if v is None or pd.isna(v) else str(v).strip() or None


def ratio(v):
    try:
        n=Decimal(clean(v) or 'NaN')
        return n/10 if n.is_finite() and n>=0 else None
    except InvalidOperation:return None


def day(v):
    v=clean(v)
    if v is None:return None
    try:return str(pd.Timestamp(v).date())
    except ValueError:return None


def normalize_detail(row,*,code,source_ref,source_sha256):
    out={'instrument':code,'source':'akshare/eastmoney','source_ref':source_ref,
        'source_sha256':source_sha256,'raw':{k:clean(v) for k,v in row.items()},
        'report_period':day(row.get('报告期')),'record_date':day(row.get('股权登记日')),
        'ex_date':day(row.get('除权除息日')),'raw_progress':clean(row.get('方案进度')),
        'progress_mapping_version':'eastmoney-progress-v1',
        'unit_contract':'cash CNY/10 original shares; share legs shares/10 original shares; divide only these four ratios by 10',
        'announcement_date_verified':False,'pay_date':None,'share_available_date':None,
        'primary_announcement_verified':False,'strict_settlement_ready':False,'issues':[]}
    out['fiscal_year']=out['report_period'][:4] if out['report_period'] else None
    out['Schedu']=PROGRESS.get(out['raw_progress'])
    if out['Schedu'] is None:out['issues'].append('unknown_progress')
    for dest,field in RATIOS.items():
        n=ratio(row.get(field));out[dest]=str(n) if n is not None else None
        out[dest+'_state']='missing_or_invalid' if n is None else ('explicit_zero' if n==0 else 'reported_positive')
    if out['Perspt'] is not None and out['Pertran'] is not None and out['combined_share_ratio'] is not None:
        if Decimal(out['Perspt'])+Decimal(out['Pertran'])!=Decimal(out['combined_share_ratio']):
            out['issues'].append('share_total_conflict')
    if out['combined_share_ratio'] is not None and (out['Perspt'] is None or out['Pertran'] is None):
        out['issues'].append('merged_share_ratio_not_split_without_announcement')
    text=clean(row.get('现金分红-现金分红比例描述')) or ''
    match=re.search(r'(?:每)?10(?:股)?[^;；]*?派(?:发现金股利|发现金红利|发)?\s*([\d.]+)\s*元',text)
    if match and out['Btperdiv'] is not None:
        try:
            if abs(Decimal(match.group(1))/10-Decimal(out['Btperdiv']))>Decimal('.00000001'):
                out['issues'].append('cash_description_unit_conflict')
        except InvalidOperation:out['issues'].append('invalid_cash_description')
    return out


def propose_repairs(target,records):
    """Require code, fiscal year, ex date and known record date to align.

    No first-match heuristic or year-only join across multiple distributions.
    Explicit secondary-source zeros are proposals, not primary certification.
    """
    f=target['source_fields'];candidates=[]
    for r in records:
        if r['instrument']!=f['Stkcd']:continue
        if r['fiscal_year']!=str(int(float(f['Finyear']))) and not (r['source']=='akshare/sina' and r['fiscal_year'] is None):continue
        if not f.get('Exdistdt') or r['ex_date']!=f['Exdistdt']:continue
        if f.get('Regdt') and r['record_date']!=f['Regdt']:continue
        candidates.append(r)
    result={'event_key':target['event_key'],'instrument':f['Stkcd'],
            'csmar_source_ref':target['source_ref'],'match_count':len(candidates),
            'status':'NO_UNIQUE_MATCH','proposed_fields':{},'conflicts':[],'strict_settlement_ready':False}
    if len(candidates)!=1:return result
    r=candidates[0];result.update(secondary_source_ref=r['source_ref'],secondary_source_sha256=r['source_sha256'])
    if r['issues'] or r['Schedu']!=3:
        result.update(status='QUARANTINED',issues=r['issues']+([] if r['Schedu']==3 else ['not_implemented']))
        return result
    for field in ('Perspt','Pertran','Btperdiv'):
        value=r[field]
        if value is None:continue
        previous=f.get(field)
        if previous is None:
            result['proposed_fields'][field]={'value':value,'state':r[field+'_state'],'source':r['source']}
        elif abs(Decimal(previous)-Decimal(value))>Decimal('.00000001'):
            result['conflicts'].append({'field':field,'csmar':previous,'secondary_value':value,'source':r['source']})
    result['status']='CONFLICT' if result['conflicts'] else ('SECONDARY_REPAIR_PROPOSAL' if result['proposed_fields'] else 'NO_NEW_FIELDS')
    return result


def normalize_sina(row,*,code,source_ref,source_sha256):
    """Sina has separate legs, but does not report fiscal period in this API."""
    bonus,transfer=ratio(row.get('送股')),ratio(row.get('转增'))
    mapped={'送转股份-送股比例':row.get('送股'),'送转股份-转股比例':row.get('转增'),
        '现金分红-现金分红比例':row.get('派息'),'股权登记日':row.get('股权登记日'),
        '除权除息日':row.get('除权除息日'),'方案进度':row.get('进度')}
    if bonus is not None and transfer is not None:mapped['送转股份-送转总比例']=(bonus+transfer)*10
    out=normalize_detail(mapped,code=code,source_ref=source_ref,source_sha256=source_sha256)
    out.update(source='akshare/sina',raw={k:clean(v) for k,v in row.items()},
        progress_mapping_version='sina-progress-v1',
        Schedu={'实施':3,'预案':1,'股东大会通过':2,'未通过':4}.get(clean(row.get('进度'))),
        share_available_date=day(row.get('红股上市日')),
        source_announcement_date=day(row.get('公告日期')),
        fiscal_year_matching='fiscal year supplied by target; source has only exact record/ex-date identity')
    out['issues']=[v for v in out['issues'] if v!='unknown_progress']
    if out['Schedu'] is None:out['issues'].append('unknown_progress')
    return out
