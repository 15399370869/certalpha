"""Archive implementation PDFs and classify source precision differences."""
import json,re
from pathlib import Path
from datetime import timedelta
from decimal import Decimal,ROUND_HALF_UP
import pandas as pd
import requests
import pymupdf
from certalpha.daily_sim_campaign import save_new,sha,verified
from certalpha.csmar_settlement import normalize_dividends,require_settlement_rows
from certalpha.evaluation_protocol import content_hash

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'certalpha_runs/csmar_dividend_refresh_20261030'
OUT=BASE/'precision_resolution_v2'

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    parent=verified(BASE/'announcement_closeout_v3/strict_package.json')
    src=BASE/'announcement_closeout_v3/merged_rows.json'
    rows=json.loads(src.read_text(encoding='utf8'))['rows']
    queue=verified(BASE/'announcement_closeout_v3/summary_precision_queue.json')
    bykey={}
    for x in queue['suspects']:bykey.setdefault(tuple(x['event_key']),[]).append(x)
    audit=[];files=dict(parent['source_files_sha256'])
    for key,items in bykey.items():
        code,year,stage,rank=key
        r=next(x for x in rows if str(x['Stkcd'])==code and str(x['Finyear'])==year and float(x['Disye'])==float(stage) and float(x['Rank'])==float(rank))
        tag=code+'_'+year+'_'+str(int(float(rank)));docdir=OUT/tag;docdir.mkdir()
        try:
            day=pd.Timestamp(r['Ddadt'])
            params={'sr':'-1','page_size':100,'page_index':1,'ann_type':'A','client_source':'web','stock_list':code,
                'begin_time':str((day-timedelta(days=1)).date()),'end_time':str((day+timedelta(days=1)).date())}
            response=requests.get('https://np-anotice-stock.eastmoney.com/api/security/ann',params=params,timeout=20)
            response.raise_for_status();(docdir/'query.json').write_bytes(response.content)
            found=[x for x in response.json()['data']['list'] if '实施' in x['title'] and any(w in x['title'] for w in ('权益分派','利润分配','分红派息'))]
            annual=[x for x in found if year in x['title'] and ('年度' in x['title'] or '年年度' in x['title'])]
            if len(annual)==1:found=annual
            if len(found)!=1:raise ValueError('implementation announcement not uniquely matched: '+str(len(found)))
            item=found[0];url='https://pdf.dfcfw.com/pdf/H2_'+item['art_code']+'_1.pdf'
            response=requests.get(url,timeout=20);response.raise_for_status()
            if not response.content.startswith(b'%PDF-'):raise ValueError('unexpected document')
            pdf=docdir/'implementation.pdf';pdf.write_bytes(response.content)
            text=''.join(p.get_text() for p in pymupdf.open(pdf));compact=re.sub(r'\s+','',text).replace(',','')
            (docdir/'extracted.txt').write_text(text,encoding='utf8')
            if code not in compact or '实施' not in compact:raise ValueError('document identity mismatch')
            fields=[]
            for x in items:
                exact=Decimal(x['summary_per_share']);ten=exact*10
                token=format(ten,'f').rstrip('0').rstrip('.') if '.' in format(ten,'f') else format(ten,'f')
                pattern=(r'派(?:发)?(?:现金(?:红利)?)?(?:[（(]含税[）)])?(?:人民币)?'+re.escape(token)+r'元' if x['field']=='Btperdiv'
                         else r'转增'+re.escape(token)+r'股')
                hit=re.search(pattern,compact)
                if not hit:raise ValueError('exact entitlement phrase not found: '+x['field']+' '+token)
                previous=Decimal(str(r[x['field']]))
                direction=('ROUND_TO_6_DECIMALS' if exact.quantize(Decimal('.000001'),rounding=ROUND_HALF_UP)==previous
                           else 'OTHER_DIFFERENCE_VERIFIED_BY_IMPLEMENTATION')
                r[x['field']]=str(exact)
                fields.append({**x,'classification':direction,'settlement_value':str(exact),'matched_phrase':hit.group()})
            evidence={'url':url,'path':str(pdf.resolve()),'sha256':sha(pdf),'title':item['title'],
                      'grade':'issuer_implementation_pdf_rehosted','official_original_archived':False}
            r['field_provenance']['precision_resolution']={'evidence':evidence,'fields':fields}
            files[str(pdf.resolve())]=sha(pdf);files[str((docdir/'query.json').resolve())]=sha(docdir/'query.json')
            audit.append({'event_key':list(key),'status':'RESOLVED_IMPLEMENTATION_PDF','fields':fields,'evidence':evidence})
        except Exception as exc:
            audit.append({'event_key':list(key),'status':'UNRESOLVED','error':str(exc),'fields':items})
        print(tag,audit[-1]['status'],flush=True)
    merged=OUT/'merged_rows.json';save_new(merged,{'rows':rows,'parent_sha256':sha(src)})
    files[str(merged.resolve())]=sha(merged)
    selected=[{**r,'source_ref':str(merged.resolve())+'#row='+str(i),'source_sha256':sha(merged)} for i,r in enumerate(rows)]
    package=normalize_dividends(selected,dictionary_path=parent['dictionary']['path'],cash_basis='supplier_reported_gross',source_files=files)
    package.update(scope=parent['scope'],all_event_announcement_precision_verified=False,
        fractional_share_actual_allocation_verified=False,formal_evaluation_authorized=False,
        parent_package_sha256=sha(BASE/'announcement_closeout_v3/strict_package.json'))
    package['sha256']=content_hash({k:v for k,v in package.items() if k!='sha256'})
    save_new(OUT/'audit.json',{'events':audit,'summary_only_values_never_applied':True,
        'unresolved_count':sum(x['status']=='UNRESOLVED' for x in audit),'all_710_events_officially_certified':False})
    with (OUT/'strict_package.json').open('x',encoding='utf8') as f:json.dump(package,f,ensure_ascii=False,indent=2)
    require_settlement_rows(package)

if __name__=='__main__':main()
